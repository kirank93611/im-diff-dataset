# im-diff Dataset

ComfyUI custom nodes that turn one character photo into a captioned LoRA dataset.

| Node | What it does |
|---|---|
| Dataset Shot | Picks one shot from `shots.csv` and writes its prompt and caption |
| Face Match | Scores how close the new face is to the reference. Downloads its two small models on first use |
| Save Dataset | Saves the image and caption to `keep` or `review` |

Works for any character: set `trigger`, `identity` and `folder` in the nodes. The prompts are written for a woman.

Install: clone into `ComfyUI/custom_nodes`, run `pip install -r requirements.txt`, restart ComfyUI.
