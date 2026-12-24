# im-diff Dataset

ComfyUI custom nodes that turn one character photo into a captioned LoRA dataset.

| Node | What it does |
|---|---|
| Face Crop | Finds the face in any photo and crops the head and shoulders. No numbers to type |
| Dataset Shot | Picks one shot from a list and writes its prompt and caption. Paste your own list into **my_shots**. **Run all shots** queues every shot in one press |
| Dataset Context | Packs the models, the reference photos, the trigger word and the save folder into one wire |
| Dataset Context: change references | Passes the context on with a different face, body or scoring photo |
| Dataset Context Out | Unpacks the context wire inside a shot |
| Shot Prompt | Turns one shot description into the prompt, the caption and the file name. Write `{her}` where the character goes |
| Face Detail | Redraws a small face at full size from the reference photo and puts it back. Skips close-ups, side and back views |
| Face Match | Scores how close the new face is to the reference. Downloads its two small models on first use |
| Photo Finish | Adds light film grain and a touch of softness |
| Save Dataset | Saves the image and caption to `keep` or `review` |

Select one or more shot boxes (sub-workflows) and press the **play** button in the small toolbar above them to run only those boxes.

Shot lists: `shots_plain.csv` (40 shots, keeps the photo's own plain backdrop and light, closest likeness), `shots_looks.csv` (32 full-body shots: 8 outfits and places, each from the front, left, right and back) and `shots.csv` (60 mixed shots in different places).

Your own list: one shot per line, `framing | angle | expression | pose | outfit | place | light`. Framing is close, half or full. Angle is front, three-quarter left, three-quarter right, left side, right side or back.

Works for any character: set `trigger`, `identity` and `folder` in the nodes. The prompts are written for a woman.

Install: clone into `ComfyUI/custom_nodes`, run `pip install -r requirements.txt`, restart ComfyUI.
