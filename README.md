# im-diff Dataset

ComfyUI custom nodes that turn one character photo into a captioned LoRA dataset.

## Nodes

| Node | What it does |
|---|---|
| Face Crop | Finds the face in any photo and crops the head and shoulders. No numbers to type. Stops with a message when the face is under 90 pixels tall |
| Dataset Context | Packs the models, the reference photos, the trigger word, the character's details and the save folder into one wire |
| Dataset Context: change references | Passes the context on with a different face, body or scoring photo. Empty inputs stay as they were |
| Dataset Context Out | Unpacks the context wire inside a shot |
| Shot Prompt | Turns one shot description into the prompt, the caption and the file name. Write `{her}` where the character goes |
| Face Detail | Redraws a small face at full size from the reference photo and puts it back. Skips close-ups, side and back views |
| Face Match | Scores how close the new face is to the reference, 0 to 1. -1 means no face was found. Downloads its two small models on first use |
| Photo Finish | Adds light film grain and a touch of softness |
| Save Dataset | Saves the image and its caption to `keep` or `review` by face score, and adds a line to `log.csv`. Never overwrites |
| Dataset Shot | Older way: picks one shot from a list and writes its prompt and caption. Paste your own list into **my_shots**. **Run all shots** queues every shot in one press |

Select one or more shot boxes (sub-workflows) and press the **play** button in the small toolbar above them to run only those boxes.

## One shot, one sub-workflow

Shared, once per workflow: photo → Face Crop → models and LoRAs → **Dataset Context**.

Inside each shot: Dataset Context Out → **Shot Prompt** → image size → Krea 2 identity nodes → sampler → **Face Detail** → **Face Match** → **Photo Finish** → **Save Dataset**.

- `{her}` in the image prompt becomes "the exact same woman from the reference photo, keeping her face, eye colour, hair colour and skin tone exactly as in the photo", plus whatever is in the `character` box.
- `{her}` in the caption becomes `<trigger>, a woman`. Her face and hair are left out of the caption, so the LoRA ties them to the trigger word.
- `face_ref` is used for close and waist-up shots, `body_ref` for full-body shots, `score_ref` for Face Detail and the face score. The last two fall back to `face_ref`.

Works for any character: set `trigger`, `character` and `folder` in Dataset Context. The prompts are written for a woman.

## Shot lists for the older Dataset Shot node

`shots_plain.csv` (40 shots, keeps the photo's own plain backdrop and light), `shots_looks.csv` (32 full-body shots: 8 outfits and places, each from the front, left, right and back) and `shots.csv` (60 mixed shots in different places).

Your own list: one shot per line, `framing | angle | expression | pose | outfit | place | light`. Framing is close, half or full. Angle is front, three-quarter left, three-quarter right, left side, right side or back.

## Install

Clone into `ComfyUI/custom_nodes`, run `pip install -r requirements.txt`, restart ComfyUI.

Also needed for the image step: the `comfyui-krea2edit` node pack, Krea 2 Turbo, its text encoder and VAE, and the Krea 2 Identity Edit LoRA.
