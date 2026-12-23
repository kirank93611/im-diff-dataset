# im-diff Dataset

Turns one photo of your character into 40 to 60 captioned training images.
Built and checked on ComfyUI 0.50.0. The generation step needs a GPU; I expect 24 GB to be enough, but have not measured it.

## 1. Install the two node packs

Change the first line if your ComfyUI is somewhere else.

```bash
export COMFY=/root/ComfyUI
cd $COMFY/custom_nodes
unzip /path/to/im-diff-dataset.zip
git clone https://github.com/lbouaraba/comfyui-krea2edit
python -c "import cv2" || pip install -r im-diff-dataset/requirements.txt
```

Use the same Python that runs ComfyUI.

## 2. Download the models

```bash
# Face Match (YuNet is MIT, SFace is Apache 2.0)
mkdir -p $COMFY/models/face_match && cd $COMFY/models/face_match
B=https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models
curl -LO $B/face_detection_yunet/face_detection_yunet_2023mar.onnx
curl -LO $B/face_recognition_sface/face_recognition_sface_2021dec.onnx

# Identity Edit LoRA, version 1.2
pip install -U huggingface_hub
hf download conradlocke/krea2-identity-edit --include "*v1_2.safetensors" --local-dir $COMFY/models/loras

# Krea 2 Turbo, text encoder and VAE: skip any you already have
R=https://huggingface.co/Comfy-Org/Krea-2/resolve/main
curl -L --create-dirs -o $COMFY/models/diffusion_models/krea2_turbo_fp8_scaled.safetensors $R/diffusion_models/krea2_turbo_fp8_scaled.safetensors
curl -L --create-dirs -o $COMFY/models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors $R/text_encoders/qwen3vl_4b_fp8_scaled.safetensors
curl -L --create-dirs -o $COMFY/models/vae/qwen_image_vae.safetensors $R/vae/qwen_image_vae.safetensors
```

Restart ComfyUI. If a model has a different name on your pod, pick it in the loader node.

## 3. Run it

1. Drag `workflows/kxena_dataset.json` into ComfyUI.
2. Load your full-body photo.
3. Run once. Check the face preview shows the whole head and hair. If not, change x, y, width and height in **Crop the face**, set shot_number back to 1 and run again.
4. Set the run count beside **Run** to 9. You now have 10 images. Look at them before going on.
5. Set the run count to 40. That makes 50. Use 30 for a total of 40, or 50 for a total of 60.

Images and captions are saved in `output/kxena_dataset/keep` and `output/kxena_dataset/review`. `log.csv` lists every score.

## 4. Without the browser

```bash
python run_dataset.py --count 50
python run_dataset.py --shots 7,19,33 --seed 2000    # another take of three shots
```

The script uses `workflows/kxena_dataset_api.json`. If you change the workflow in the browser, export it again in API format over that file.

## 5. What to change when something is wrong

| Problem | Change |
|---|---|
| Face not close enough | ref_boost 4 to 5 or 6; grounding_px 768 to 1024 |
| Pose or outfit ignored | ref_boost 4 to 3; grounding_px 768 to 512; steps 10 to 8 |
| Reference clothes keep appearing | Describe the new outfit in more detail in `shots.csv` |
| Too many good images in review | Lower min_score |
| Wrong faces in keep | Raise min_score |

## 6. Your own shots or character

- Edit `shots.csv`, one row per image. Put double quotes around a cell that contains a comma.
- For another character, change the photo, trigger, identity and folder.
- In **identity**, write only what never changes. Leave out clothes and expressions.

## Licences

- Krea 2 and Identity Edit v1.2: Krea 2 Community License.
- Identity Edit V2 is free for personal use only; commercial use needs the author's permission.
