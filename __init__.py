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


def load_shots(file_name):
    path = os.path.join(HERE, os.path.basename(file_name))
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for line, row in enumerate(rows, start=2):
        missing = [c for c in COLUMNS if not (row.get(c) or "").strip()]
        if missing:
            raise ValueError(f"{file_name}, line {line}: nothing in {', '.join(missing)}. "
                             "A cell that contains a comma needs double quotes around it.")
        if None in row:
            raise ValueError(f"{file_name}, line {line}: too many columns. "
                             "A cell that contains a comma needs double quotes around it.")
        if row["framing"].strip() not in FRAMING:
            raise ValueError(f"{file_name}, line {line}: framing must be close, half or full.")
    shots = []
    for line, row in enumerate(rows, start=2):
        shot = {c: row[c].strip() for c in COLUMNS}
        try:
            shot["ref_boost"] = float((row.get("ref_boost") or "").strip() or 2.5)
        except ValueError:
            raise ValueError(f"{file_name}, line {line}: ref_boost must be a number.") from None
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
                                tooltip="Her figure in a few words, for shots in new places. Do not describe her "
                                        "face or hair: the photo does that better."),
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
                body_ref=None) -> io.NodeOutput:
        shots = load_shots(shot_list)
        if shot_number > len(shots):
            raise ValueError(f"{shot_list} has {len(shots)} shots, so shot {shot_number} does not exist. "
                             "Set shot_number back to 1, or add rows.")
        s = shots[shot_number - 1]
        long_text, short_text, width, height = FRAMING[s["framing"]]
        same = s["place"].lower() == "same"  # keep the photo's own backdrop and light
        figure = f" She has {identity.strip().rstrip('.')}." if identity.strip() else ""

        if same:
            # Never name a colour or a kind of light here: "warm" or "cool" tints the whole image.
            prompt = (
                "Keep this exact woman, unchanged. Her face, soft natural skin, tiny flat freckles and small moles, "
                "hair, the light, the shadows, the backdrop and all colours "
                f"stay exactly as in the photo. She now wears {s['outfit']}. Only her pose and expression change: "
                f"{long_text}, {s['angle']}, {s['expression']}, {s['pose']}."
            )
        else:
            prompt = (
                "Keep this exact woman, unchanged: her face, hair colour, skin tone, freckles and small moles stay "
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


class FaceCrop(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="ImDiff_FaceCrop",
            display_name="Face Crop",
            category="im-diff/dataset",
            description="Finds the largest face and crops the whole head, hair and shoulders. No numbers to type.",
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
        full_h, full_w = image.shape[1:3]
        x, y, w, h = (float(v) for v in face[:4])
        crop_h = min(max(h, w) * space, full_h, full_w * height / width)
        crop_w = crop_h * width / height
        left = min(max(x + w / 2 - crop_w / 2, 0), full_w - crop_w)
        top = min(max(y + h * 0.55 - crop_h / 2, 0), full_h - crop_h)
        left, top, crop_w, crop_h = (int(round(v)) for v in (left, top, crop_w, crop_h))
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


# ---------- Save Dataset ----------

# The face score means nothing when the face is turned away.
TURNED_AWAY = re.compile(r"side view|side profile|from behind", re.IGNORECASE)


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


class ImDiffDataset(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [FaceCrop, DatasetShot, FaceMatch, PhotoFinish, SaveDataset]


async def comfy_entrypoint() -> ImDiffDataset:
    return ImDiffDataset()
