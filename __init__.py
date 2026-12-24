"""im-diff Dataset: five ComfyUI nodes (V3) that turn one character reference into a LoRA dataset.

Face Crop     -> finds the face in the photo and crops the head and shoulders, for any photo
Dataset Shot  -> picks shot number N from a shot list, writes the prompt and the caption
Face Match    -> scores how close the new face is to the reference (0 to 1)
Photo Finish  -> adds light film grain and a touch of softness
Save Dataset  -> saves the PNG and its caption, sorted into keep/ and review/
"""

import csv
import hashlib
import json
import logging
import os
import re
import urllib.request

import numpy as np
import torch
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from typing_extensions import override

import comfy.utils
import folder_paths
from comfy_api.latest import ComfyExtension, io, ui

HERE = os.path.dirname(os.path.abspath(__file__))
COLUMNS = ["framing", "angle", "expression", "pose", "outfit", "place", "light"]

# What each framing means: words for the model, image size.
# Close-ups stay at 1 megapixel: bigger ones made the model invent fake, raised-looking skin texture.
# Full-body images are 2 megapixels, because the face is small in them.
FRAMING = {
    "close": ("Close-up photo from the shoulders up", "close-up from the shoulders up", 896, 1120),
    "half": ("Half-body photo from the waist up", "half-body shot from the waist up", 896, 1152),
    "full": ("Full-body photo from head to toe, with her feet and shoes visible",
             "full-body shot from head to toe", 1088, 1824),
}


def safe_name(text, fallback):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_") or fallback


# Short angle names for your own lists. The long texts are the ones that worked in tests.
ANGLES = {
    "front": "front view",
    "three-quarter left": "three-quarter view turned to the left",
    "three-quarter right": "three-quarter view turned to the right",
    "back": "seen from behind with her back to the camera",
}
for _side in ("left", "right"):
    ANGLES[f"{_side} side"] = (f"side view with her whole body and head turned 90 degrees to the {_side} "
                               f"and her nose pointing to the {_side} edge of the picture")


def auto_boost(angle, expression):
    """How tightly to hold the photo. Smiles and turned heads need a looser hold, or they do not happen."""
    if re.search(r"side view|side profile|behind", angle, re.IGNORECASE):
        return 1.5
    if re.search(r"closed-lip", expression, re.IGNORECASE):
        return 1.8
    if re.search(r"smil|laugh|grin|teeth", expression, re.IGNORECASE):
        return 2.0
    return 2.5


def read_rows(text):
    """Reads a list pasted from a chat tool: columns split by | or tabs or commas, with or without a header."""
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line and not line.startswith("```") and not re.fullmatch(r"[\s|:-]+", line)]
    if any("|" in line for line in lines):
        rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    else:
        split = "\t" if any("\t" in line for line in lines) else ","
        rows = [[cell.strip() for cell in row] for row in csv.reader(lines, delimiter=split, skipinitialspace=True)]
    header = COLUMNS + ["ref_boost"]
    if rows and "framing" in [cell.lower() for cell in rows[0]]:
        header = [cell.lower() for cell in rows.pop(0)]
    out = []
    for row in rows:
        if header[0] == "framing" and len(row) > 1 and row[0].lower() not in FRAMING and row[1].lower() in FRAMING:
            row = row[1:]  # the tool numbered the rows
        out.append(dict(zip(header, row)) | ({None: row[len(header):]} if len(row) > len(header) else {}))
    return out


def load_shots(file_name, my_shots=""):
    if my_shots.strip():
        source, first, rows = "my_shots", 1, read_rows(my_shots)
        if not rows:
            raise ValueError("my_shots has no shots in it.")
    else:
        source, first = file_name, 2
        with open(os.path.join(HERE, os.path.basename(file_name)), newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    shots = []
    for line, row in enumerate(rows, start=first):
        where = f"{source}, {'shot' if source == 'my_shots' else 'line'} {line}"
        missing = [c for c in COLUMNS if not (row.get(c) or "").strip()]
        if missing:
            raise ValueError(f"{where}: nothing in {', '.join(missing)}. Each shot needs: {' | '.join(COLUMNS)}.")
        if None in row:
            raise ValueError(f"{where}: too many columns. Split the columns with | , "
                             "or put double quotes around a cell that contains a comma.")
        shot = {c: row[c].strip() for c in COLUMNS}
        shot["framing"] = shot["framing"].lower()
        if shot["framing"] not in FRAMING:
            raise ValueError(f"{where}: framing must be close, half or full.")
        shot["angle"] = ANGLES.get(shot["angle"].lower(), shot["angle"])
        if shot["framing"] == "close":
            shot["angle"] = re.sub(r"^side view with her whole body and head turned 90 degrees (.*)$",
                                   r"strict side profile turned 90 degrees \1 and only one eye visible", shot["angle"])
        try:
            shot["ref_boost"] = float((row.get("ref_boost") or "").strip()
                                      or auto_boost(shot["angle"], shot["expression"]))
        except ValueError:
            raise ValueError(f"{where}: ref_boost must be a number.") from None
        shots.append(shot)
    return shots


class DatasetShot(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        lists = sorted(f for f in os.listdir(HERE) if f.endswith(".csv")) or ["shots.csv"]
        return io.Schema(
            node_id="ImDiff_DatasetShot",
            display_name="Dataset Shot",
            category="im-diff/dataset",
            description="Picks one shot from the list and writes its prompt and caption.",
            inputs=[
                io.Image.Input("face_ref", tooltip="Clear face crop. Used for close-up and half-body shots."),
                io.Image.Input("body_ref", optional=True,
                               tooltip="Full-body photo. Used for full-body shots. Falls back to face_ref."),
                io.Combo.Input("shot_list", options=lists),
                io.Int.Input("shot_number", default=1, min=1, max=9999,
                             control_after_generate=io.ControlAfterGenerate.increment,
                             tooltip="Goes up by 1 after each run. Set the run count to the number of images."),
                io.Int.Input("base_seed", default=1000, min=0, max=2**48,
                             tooltip="Change this to get a different take of the same shot."),
                io.String.Input("trigger", default="mychar",
                                tooltip="The made-up word that will call this character in your LoRA."),
                io.String.Input("identity", multiline=True, default="",
                                tooltip="Her figure in a few words, plus freckles or moles if she has them. "
                                        "Do not describe her face or hair: the photo does that better."),
                io.String.Input("my_shots", multiline=True, default="", optional=True,
                                tooltip="Paste your own list here, one shot per line. It replaces shot_list. Columns: "
                                        + " | ".join(COLUMNS)),
            ],
            outputs=[
                io.Image.Output("reference", display_name="reference"),
                io.String.Output("prompt", display_name="prompt"),
                io.String.Output("caption", display_name="caption"),
                io.Int.Output("width", display_name="width"),
                io.Int.Output("height", display_name="height"),
                io.Int.Output("seed", display_name="seed"),
                io.String.Output("name", display_name="name"),
                io.Float.Output("ref_boost", display_name="ref_boost"),
                io.AnyType.Output("ref_position", display_name="ref_position"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, shot_list, **kwargs):
        # Rerun when shots.csv has been edited.
        path = os.path.join(HERE, os.path.basename(shot_list))
        return os.path.getmtime(path) if os.path.exists(path) else ""

    @classmethod
    def execute(cls, face_ref, shot_list, shot_number, base_seed, trigger, identity,
                body_ref=None, my_shots="") -> io.NodeOutput:
        shots = load_shots(shot_list, my_shots)
        if shot_number > len(shots):
            raise ValueError(f"The list has {len(shots)} shots, so shot {shot_number} does not exist. "
                             "Set shot_number back to 1, or add rows.")
        s = shots[shot_number - 1]
        long_text, short_text, width, height = FRAMING[s["framing"]]
        same = s["place"].lower() == "same"  # keep the photo's own backdrop and light
        # Freckles and moles are only named when they are in the identity text, so other characters do not get them.
        parts = [part.strip() for part in identity.strip().rstrip(".").split(",") if part.strip()]
        marks = ", ".join(part for part in parts if re.search(r"freckle|mole", part, re.IGNORECASE))
        figure = ", ".join(part for part in parts if not re.search(r"freckle|mole", part, re.IGNORECASE))
        figure = f" She has {figure}." if figure else ""
        marks = f", {marks}" if marks else ""

        if same:
            # Never name a colour or a kind of light here: "warm" or "cool" tints the whole image.
            prompt = (
                f"Keep this exact woman, unchanged. Her face, soft natural skin{marks}, "
                "hair, the light, the shadows, the backdrop and all colours "
                f"stay exactly as in the photo. She now wears {s['outfit']}. Only her pose and expression change: "
                f"{long_text}, {s['angle']}, {s['expression']}, {s['pose']}."
            )
        else:
            prompt = (
                f"Keep this exact woman, unchanged: her face, hair colour, skin tone{marks} stay "
                f"exactly as in the photo.{figure} A new photo, {s['place']}, {s['light']}. "
                f"{long_text}. {s['angle']}, {s['expression']}, {s['pose']}. She wears {s['outfit']}. "
                "She is completely alone: the place is empty, with no other people anywhere in the background. "
                "Natural unretouched photo, real skin texture with soft highlights on her skin and natural shadows."
            )
        # The caption names what changes. The face and hair are left out on purpose,
        # so the LoRA ties them to the trigger word.
        caption = (
            f"{trigger.strip()}, a woman, {short_text}, {s['angle']}, {s['expression']}, {s['pose']}, "
            f"wearing {s['outfit']}, "
            + ("plain backdrop, even studio light." if same else f"{s['place']}, {s['light']}.")
        )
        name = f"{safe_name(trigger, 'character')}_{shot_number:03d}_{s['framing']}"
        reference = body_ref if s["framing"] == "full" and body_ref is not None else face_ref
        return io.NodeOutput(reference, prompt, caption, width, height, base_seed + shot_number, name,
                             s["ref_boost"],
                             "beside (right of target)" if s["framing"] == "full" else "aligned (trained)")


# ---------- Dataset Context: one wire for everything a shot needs ----------

HER = ("the exact same woman from the reference photo, keeping her face, eye colour, hair colour "
       "and skin tone exactly as in the photo")
Context = io.Custom("IMDIFF_CONTEXT")


class DatasetContext(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="ImDiff_Context",
            display_name="Dataset Context",
            category="im-diff/dataset",
            description="Packs the models, the reference photos and the character's details into one wire. "
                        "Connect that wire to every shot.",
            inputs=[
                io.Model.Input("model", tooltip="After the last LoRA box."),
                io.Clip.Input("clip"),
                io.Vae.Input("vae"),
                io.Image.Input("face_ref", tooltip="Head-and-shoulders reference. Used for close and waist-up shots."),
                io.Image.Input("body_ref", optional=True,
                               tooltip="Full-body reference. Used for full-body shots. Falls back to face_ref."),
                io.Image.Input("score_ref", optional=True,
                               tooltip="The face every result is scored against. Falls back to face_ref."),
                io.String.Input("trigger", default="mychar",
                                tooltip="The made-up word that will call this character in your LoRA."),
                io.String.Input("character", multiline=True, default="",
                                tooltip="Optional. Things about her that must never change, for example: "
                                        "dark brown eyes, long wavy dark brown hair, light freckles."),
                io.String.Input("folder", default="dataset", tooltip="Folder inside ComfyUI's output folder."),
            ],
            outputs=[Context.Output(display_name="context")],
        )

    @classmethod
    def execute(cls, model, clip, vae, face_ref, trigger, character, folder,
                body_ref=None, score_ref=None) -> io.NodeOutput:
        return io.NodeOutput({
            "model": model, "clip": clip, "vae": vae, "face_ref": face_ref,
            "body_ref": face_ref if body_ref is None else body_ref,
            "score_ref": face_ref if score_ref is None else score_ref,
            "trigger": trigger.strip() or "mychar", "character": character.strip().rstrip("."),
            "folder": folder.strip() or "dataset",
        })


class DatasetContextOut(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="ImDiff_ContextOut",
            display_name="Dataset Context Out",
            category="im-diff/dataset",
            description="Unpacks the context wire inside a shot.",
            inputs=[Context.Input("context")],
            outputs=[
                io.Model.Output("model", display_name="model"),
                io.Clip.Output("clip", display_name="clip"),
                io.Vae.Output("vae", display_name="vae"),
                io.Image.Output("face_ref", display_name="face_ref"),
                io.Image.Output("body_ref", display_name="body_ref"),
                io.Image.Output("score_ref", display_name="score_ref"),
                io.String.Output("folder", display_name="folder"),
            ],
        )

    @classmethod
    def execute(cls, context) -> io.NodeOutput:
        c = context
        return io.NodeOutput(c["model"], c["clip"], c["vae"], c["face_ref"], c["body_ref"], c["score_ref"],
                             c["folder"])


class DatasetContextRefs(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="ImDiff_ContextRefs",
            display_name="Dataset Context: change references",
            category="im-diff/dataset",
            description="Passes the context on with different reference photos. Leave an input empty to keep "
                        "the one that is already there.",
            inputs=[
                Context.Input("context"),
                io.Image.Input("face_ref", optional=True, tooltip="New reference for close and waist-up shots."),
                io.Image.Input("body_ref", optional=True, tooltip="New reference for full-body shots."),
                io.Image.Input("score_ref", optional=True, tooltip="New face to score every result against."),
            ],
            outputs=[Context.Output(display_name="context")],
        )

    @classmethod
    def execute(cls, context, face_ref=None, body_ref=None, score_ref=None) -> io.NodeOutput:
        new = dict(context)
        for key, value in (("face_ref", face_ref), ("body_ref", body_ref), ("score_ref", score_ref)):
            if value is not None:
                new[key] = value
        return io.NodeOutput(new)


class ShotPrompt(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="ImDiff_ShotPrompt",
            display_name="Shot Prompt",
            category="im-diff/dataset",
            description="Turns one shot description into the prompt, the training caption and the file name. "
                        "Write {her} where the character goes.",
            inputs=[
                Context.Input("context"),
                io.String.Input("shot", multiline=True, default="Eye-level close-up selfie of {her}.",
                                tooltip="Describe the framing, her pose and expression, her clothes, the place, "
                                        "the light and the kind of photo. {her} becomes the character."),
                io.String.Input("name", default="01_close", tooltip="File name for this shot. The trigger word "
                                                                    "is added in front."),
            ],
            outputs=[
                io.String.Output("prompt", display_name="prompt"),
                io.String.Output("caption", display_name="caption"),
                io.String.Output("file_name", display_name="file_name"),
            ],
        )

    @classmethod
    def execute(cls, context, shot, name) -> io.NodeOutput:
        shot = " ".join(shot.split())
        if "{her}" not in shot:
            shot = "Photo of {her}. " + shot
        her = HER + (f", including her {context['character']}" if context["character"] else "")
        trigger = context["trigger"]
        # The caption names what changes. Her face and hair are left out, so the LoRA ties them to the trigger word.
        return io.NodeOutput(shot.replace("{her}", her), shot.replace("{her}", f"{trigger}, a woman"),
                             f"{safe_name(trigger, 'character')}_{safe_name(name, 'shot')}")


# ---------- Face Match ----------

FACE_DIR = os.path.join(folder_paths.models_dir, "face_match")
DETECTOR = "face_detection_yunet_2023mar.onnx"
RECOGNISER = "face_recognition_sface_2021dec.onnx"
OPENCV_ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
# Where each file comes from, and the fingerprint it must have.
SOURCES = {
    DETECTOR: ("face_detection_yunet/", "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    RECOGNISER: ("face_recognition_sface/", "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
}
_face_models = {}


def fetch_face_model(name):
    """Returns the path of a face model, downloading it the first time (39 MB in total)."""
    path = os.path.join(FACE_DIR, name)
    if os.path.isfile(path):
        return path
    folder, fingerprint = SOURCES[name]
    logging.info(f"[im-diff] Downloading {name}")
    try:
        with urllib.request.urlopen(OPENCV_ZOO + folder + name, timeout=120) as reply:
            data = reply.read()
    except OSError as e:
        raise RuntimeError(f"Could not download {name} ({e})..") from e
    if hashlib.sha256(data).hexdigest() != fingerprint:
        raise RuntimeError(f"{name} did not download correctly..")
    os.makedirs(FACE_DIR, exist_ok=True)
    with open(path + ".part", "wb") as f:
        f.write(data)
    os.replace(path + ".part", path)
    return path


def get_face_models():
    if not _face_models:
        try:
            import cv2
        except ImportError as e:
            raise RuntimeError("Face Match needs OpenCV: pip install opencv-python-headless") from e
        paths = [fetch_face_model(f) for f in (DETECTOR, RECOGNISER)]
        _face_models["detector"] = cv2.FaceDetectorYN.create(paths[0], "", (320, 320), 0.6)
        _face_models["recogniser"] = cv2.FaceRecognizerSF.create(paths[1], "")
    return _face_models["detector"], _face_models["recogniser"]


def largest_face(image):
    """The picture as BGR pixels, and its largest face (x, y, width, height, ...) or None."""
    import cv2
    detector, _ = get_face_models()
    rgb = (image[0, :, :, :3].cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    # A small face in a big photo and a face that fills the photo need different sizes.
    for longest in (1024, 640, 320, 1920):
        scale = min(1.0, longest / max(bgr.shape[:2]))
        small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else bgr
        detector.setInputSize((small.shape[1], small.shape[0]))
        _, faces = detector.detect(small)
        if faces is not None and len(faces):
            face = max(faces, key=lambda f: f[2] * f[3]).copy()
            face[:14] /= scale  # back to full-size coordinates
            return bgr, face
    return bgr, None


def face_vector(image):
    """The largest face in the picture as a list of numbers, or None if no face is found."""
    bgr, face = largest_face(image)
    if face is None:
        return None
    _, recogniser = get_face_models()
    return recogniser.feature(recogniser.alignCrop(bgr, face)).copy()


def head_box(image, face, space, width, height):
    """The part of the picture around a face: left, top, width, height in whole pixels."""
    full_h, full_w = image.shape[1:3]
    x, y, w, h = (float(v) for v in face[:4])
    crop_h = min(max(h, w) * space, full_h, full_w * height / width)
    crop_w = crop_h * width / height
    left = min(max(x + w / 2 - crop_w / 2, 0), full_w - crop_w)
    top = min(max(y + h * 0.55 - crop_h / 2, 0), full_h - crop_h)
    return tuple(int(round(v)) for v in (left, top, crop_w, crop_h))


class FaceCrop(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="ImDiff_FaceCrop",
            display_name="Face Crop",
            category="im-diff/dataset",
            description="Finds the largest face in any photo and crops the whole head, hair and shoulders. "
                        "The crop follows the size and place of the face. Width and height are only the output size.",
            inputs=[
                io.Image.Input("image"),
                io.Float.Input("space", default=2.0, min=1.2, max=4.0, step=0.1,
                               tooltip="How much to keep around the face. Hair cut off: go up. Face too small: go down."),
                io.Int.Input("width", default=1280, min=256, max=4096, step=16),
                io.Int.Input("height", default=1600, min=256, max=4096, step=16),
            ],
            outputs=[io.Image.Output("face", display_name="face")],
        )

    @classmethod
    def execute(cls, image, space, width, height) -> io.NodeOutput:
        _, face = largest_face(image)
        if face is None:
            raise ValueError("No face found in this photo. Use a sharp photo where she faces the camera.")
        h = float(face[3])
        # A tiny face enlarged this much is a blur, and every image made from it would copy the blur.
        if h < 90:
            raise ValueError(f"Her face is only {h:.0f} pixels tall in this photo, so the crop would be blurry. "
                             "Use a closer or larger photo: 200 pixels or more is good. For a far-away full-body "
                             "photo, connect a separate close-up of her face to this box.")
        if h < 180:
            logging.warning(f"[im-diff] Her face is {h:.0f} pixels tall. It works, but 200 or more gives better skin.")
        left, top, crop_w, crop_h = head_box(image, face, space, width, height)
        crop = image[:1, top:top + crop_h, left:left + crop_w, :3].movedim(-1, 1)
        crop = comfy.utils.common_upscale(crop, width, height, "lanczos", "disabled").movedim(1, -1)
        return io.NodeOutput(crop)


class FaceMatch(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="ImDiff_FaceMatch",
            display_name="Face Match",
            category="im-diff/dataset",
            description="Scores how close the largest face is to the reference face. -1 means no face was found.",
            inputs=[io.Image.Input("image"), io.Image.Input("face_ref")],
            outputs=[io.Image.Output("image_out", display_name="image"),
                     io.Float.Output("score", display_name="score")],
        )

    @classmethod
    def execute(cls, image, face_ref) -> io.NodeOutput:
        ref = face_vector(face_ref)
        if ref is None:
            raise ValueError("No face found in face_ref. Connect the Face Crop node here, or use a clear, front-facing photo.")
        new = face_vector(image)
        if new is None:
            return io.NodeOutput(image, -1.0)
        score = float((ref * new).sum() / (np.linalg.norm(ref) * np.linalg.norm(new)))
        return io.NodeOutput(image, round(score, 4))


# ---------- Photo Finish ----------

class PhotoFinish(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="ImDiff_PhotoFinish",
            display_name="Photo Finish",
            category="im-diff/dataset",
            description="Light film grain and a touch of softness. Set both to 0 for a clean image.",
            inputs=[
                io.Image.Input("image"),
                io.Float.Input("grain", default=0.4, min=0.0, max=2.0, step=0.05,
                               tooltip="0.4 is light. Your LoRA learns this grain, so keep it low."),
                io.Float.Input("softness", default=0.45, min=0.0, max=3.0, step=0.05),
                io.Int.Input("seed", default=0, min=0, max=2**48),
            ],
            outputs=[io.Image.Output("image_out", display_name="image")],
        )

    @classmethod
    def execute(cls, image, grain, softness, seed) -> io.NodeOutput:
        import cv2
        rng = np.random.default_rng(seed)
        out = []
        for picture in image[:, :, :, :3].cpu().numpy():
            if softness > 0:  # two parts soft, one part sharp, so eyes and hair stay clear
                picture = picture * 0.35 + cv2.GaussianBlur(picture, (0, 0), softness) * 0.65
            if grain > 0:
                noise = cv2.GaussianBlur(rng.standard_normal(picture.shape[:2], dtype=np.float32), (0, 0), 0.6)
                noise /= noise.std() + 1e-6
                light = picture @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
                amount = grain * 0.033 * (0.55 + 1.6 * light * (1 - light))  # most in the midtones, like film
                picture = picture + (noise * amount)[..., None]
            out.append(torch.from_numpy(np.clip(picture, 0, 1).astype(np.float32)))
        return io.NodeOutput(torch.stack(out))


# ---------- Face Detail ----------

class FaceDetail(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="ImDiff_FaceDetail",
            display_name="Face Detail",
            category="im-diff/dataset",
            description="Redraws a small face at full size from the reference photo, then puts it back. "
                        "Eyes, lips and freckles get sharper. Skips close-ups, side views and back views.",
            inputs=[
                io.Image.Input("image"),
                io.Image.Input("face_ref"),
                io.Model.Input("model", tooltip="From the last LoRA box, before Hold the identity."),
                io.Clip.Input("clip"),
                io.Vae.Input("vae"),
                io.String.Input("prompt", force_input=True),
                io.Float.Input("strength", default=0.35, min=0.0, max=0.7, step=0.05,
                               tooltip="0 is off. 0.35 sharpens. Higher follows the reference photo more."),
                io.Int.Input("seed", default=0, min=0, max=2**48, control_after_generate=io.ControlAfterGenerate.fixed),
            ],
            outputs=[io.Image.Output("image_out", display_name="image")],
        )

    @classmethod
    def execute(cls, image, face_ref, model, clip, vae, prompt, strength, seed) -> io.NodeOutput:
        # Seen from the side or behind, a front reference would turn her face to the camera.
        if strength <= 0 or TURNED_AWAY.search(prompt):
            return io.NodeOutput(image)
        _, face = largest_face(image)
        if face is None or face[3] < 50:
            return io.NodeOutput(image)
        _, _, width, height = FRAMING["close"]
        left, top, crop_w, crop_h = head_box(image, face, 2.0, width, height)
        if height / crop_h < 1.6:  # already drawn large enough
            return io.NodeOutput(image)
        area = image[:1, top:top + crop_h, left:left + crop_w, :3]
        large = comfy.utils.common_upscale(area.movedim(-1, 1), width, height, "lanczos", "disabled").movedim(1, -1)
        prompt = f"Close-up photo of {HER}. Natural skin texture."
        new = cls.redraw(large, face_ref, model, clip, vae, prompt, strength, seed)
        return io.NodeOutput(cls.put_back(image, new, face, left, top, crop_w, crop_h))

    @staticmethod
    def redraw(large, face_ref, model, clip, vae, prompt, strength, seed):
        import nodes
        missing = [n for n in ("Krea2EditModelPatch", "Krea2EditGroundedEncode") if n not in nodes.NODE_CLASS_MAPPINGS]
        if missing:
            raise RuntimeError("Face Detail needs the comfyui-krea2edit node pack.")
        latent = nodes.VAEEncode().encode(vae=vae, pixels=large)[0]
        source = nodes.VAEEncode().encode(vae=vae, pixels=face_ref[:1, :, :, :3])[0]
        held = nodes.NODE_CLASS_MAPPINGS["Krea2EditModelPatch"]().patch(
            model, source, ref_boost=2.5, vae=vae, source_image=face_ref, target_latent=latent)[0]
        positive = nodes.NODE_CLASS_MAPPINGS["Krea2EditGroundedEncode"]().encode(
            clip, prompt, image=face_ref, grounding_px=1024)[0]
        negative = nodes.ConditioningZeroOut().zero_out(positive)[0]
        steps = max(3, round(13 * strength))
        drawn = nodes.common_ksampler(held, seed, steps, 1.0, "euler", "simple", positive, negative, latent,
                                      denoise=strength)[0]
        return nodes.VAEDecode().decode(vae=vae, samples=drawn)[0]

    @staticmethod
    def put_back(image, new, face, left, top, crop_w, crop_h):
        import cv2
        old = image[0, top:top + crop_h, left:left + crop_w, :3].cpu().numpy().astype(np.float32)
        new = new[0, :, :, :3].float().cpu().numpy()
        new = cv2.resize(new, (crop_w, crop_h), interpolation=cv2.INTER_AREA)
        # A soft oval around the face, so there is no visible edge.
        x, y, w, h = (float(v) for v in face[:4])
        mask = np.zeros((crop_h, crop_w), np.float32)
        cv2.ellipse(mask, (int(x + w / 2 - left), int(y + h * 0.48 - top)), (int(w * 0.68), int(h * 0.68)), 0, 0, 360, 1, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, w * 0.09))[..., None]
        shift = ((old - new) * mask).sum((0, 1)) / mask.sum()  # keep the colour of the scene
        out = image[:1, :, :, :3].clone()
        mixed = old * (1 - mask) + np.clip(new + shift, 0, 1) * mask
        out[0, top:top + crop_h, left:left + crop_w] = torch.from_numpy(mixed.astype(np.float32)).to(out)
        return out


# ---------- Save Dataset ----------

# The face score means nothing when the face is turned away.
TURNED_AWAY = re.compile(r"side view|side profile|profile view|from behind|back to the camera", re.IGNORECASE)


class SaveDataset(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="ImDiff_SaveDataset",
            display_name="Save Dataset",
            category="im-diff/dataset",
            description="Saves the image and its caption. Low face scores go to the review folder, "
                        "except side and back views, where the score means nothing.",
            is_output_node=True,
            inputs=[
                io.Image.Input("image"),
                io.String.Input("caption", force_input=True),
                io.String.Input("name", force_input=True),
                io.Float.Input("score", optional=True, force_input=True),
                io.String.Input("folder", default="dataset"),
                io.Float.Input("min_score", default=0.5, min=-1.0, max=1.0, step=0.01,
                               tooltip="Below this goes to review. Set it after looking at your first 10 images."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
        )

    @classmethod
    def execute(cls, image, caption, name, folder, min_score, score=None) -> io.NodeOutput:
        sub = "keep" if score is None or score >= min_score or TURNED_AWAY.search(caption) else "review"
        root = os.path.join(folder_paths.get_output_directory(), safe_name(folder, "dataset"))
        target = os.path.join(root, sub)
        os.makedirs(target, exist_ok=True)

        # Never overwrite: a second take becomes _t2, _t3 and so on, in either folder.
        base = safe_name(name, "image")
        final, take = base, 1
        while any(os.path.exists(os.path.join(root, d, final + ".png")) for d in ("keep", "review")):
            take += 1
            final = f"{base}_t{take}"

        meta = PngInfo()  # keeps the workflow in the PNG, like Save Image does
        if cls.hidden is not None:
            if cls.hidden.prompt is not None:
                meta.add_text("prompt", json.dumps(cls.hidden.prompt))
            for key, value in (cls.hidden.extra_pnginfo or {}).items():
                meta.add_text(key, json.dumps(value))

        pixels = (image[0, :, :, :3].cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
        Image.fromarray(pixels).save(os.path.join(target, final + ".png"), pnginfo=meta, compress_level=4)
        with open(os.path.join(target, final + ".txt"), "w", encoding="utf-8") as f:
            f.write(caption)

        log = os.path.join(root, "log.csv")
        is_new = not os.path.exists(log)
        with open(log, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if is_new:
                writer.writerow(["file", "folder", "face_score", "caption"])
            writer.writerow([final + ".png", sub, "" if score is None else score, caption])

        result = ui.SavedResult(final + ".png", os.path.relpath(target, folder_paths.get_output_directory()),
                                io.FolderType.output)
        return io.NodeOutput(ui=ui.SavedImages([result]))


# ---------- "Run all shots" button (js/run_all.js) ----------

WEB_DIRECTORY = "./js"


def add_count_route():
    """Tells the button how many shots the list has, or what is wrong with it."""
    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.post("/im-diff/count")
    async def count(request):
        data = await request.json()
        try:
            return web.json_response({"count": len(load_shots(data["shot_list"], data.get("my_shots") or ""))})
        except (ValueError, OSError) as e:
            return web.json_response({"error": str(e)})


class ImDiffDataset(ComfyExtension):
    @override
    async def on_load(self) -> None:
        add_count_route()

    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [FaceCrop, DatasetShot, DatasetContext, DatasetContextRefs, DatasetContextOut, ShotPrompt,
                FaceDetail, FaceMatch, PhotoFinish, SaveDataset]


async def comfy_entrypoint() -> ImDiffDataset:
    return ImDiffDataset()
