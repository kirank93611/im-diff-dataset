# im-diff Dataset

ComfyUI custom nodes that turn one character photo into a captioned LoRA dataset.

| Node | What it does |
|---|---|
| Face Crop | Finds the face in any photo and crops the head and shoulders. No numbers to type |
| Dataset Shot | Picks one shot from a list and writes its prompt and caption |
| Face Match | Scores how close the new face is to the reference. Downloads its two small models on first use |
| Photo Finish | Adds light film grain and a touch of softness |
| Save Dataset | Saves the image and caption to `keep` or `review` |

Shot lists: `shots_plain.csv` (40 shots, keeps the photo's own plain backdrop and light, closest likeness), `shots_looks.csv` (32 full-body shots: 8 outfits and places, each from the front, left, right and back) and `shots.csv` (60 mixed shots in different places).

Works for any character: set `trigger`, `identity` and `folder` in the nodes. The prompts are written for a woman.

Install: clone into `ComfyUI/custom_nodes`, run `pip install -r requirements.txt`, restart ComfyUI.
