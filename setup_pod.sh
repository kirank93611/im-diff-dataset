#!/usr/bin/env bash
# Run on the GPU pod, from inside ComfyUI/custom_nodes/im-diff-dataset:   bash setup_pod.sh
# Installs what the dataset workflow needs, skips what is already there, then lists what is missing.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMFY="${COMFY:-$(cd "$HERE/../.." && pwd)}"
if [ ! -f "$COMFY/main.py" ] || [ ! -d "$COMFY/custom_nodes" ]; then
  echo "This folder is not inside ComfyUI/custom_nodes. Move it there, or run: COMFY=/path/to/ComfyUI bash setup_pod.sh"; exit 1
fi
echo "ComfyUI: $COMFY"

# Use the same Python that runs ComfyUI.
PY="${PY:-}"
if [ -z "$PY" ]; then
  PID="$(pgrep -f 'python.*main\.py' | head -1 || true)"
  if [ -n "$PID" ]; then
    CMD="$(tr '\0' '\n' < "/proc/$PID/cmdline" 2>/dev/null | head -1)"
    [ -n "$CMD" ] && PY="$(command -v "$CMD" || true)"
  fi
fi
for p in "$COMFY/venv/bin/python" "$COMFY/.venv/bin/python" python3 python; do
  [ -z "$PY" ] && PY="$(command -v "$p" || true)"
done
echo "Python:  $PY"

if [ ! -d "$COMFY/custom_nodes/comfyui-krea2edit" ]; then
  git clone --depth 1 https://github.com/lbouaraba/comfyui-krea2edit "$COMFY/custom_nodes/comfyui-krea2edit"
fi
"$PY" -c "import cv2" 2>/dev/null || "$PY" -m pip install opencv-python-headless

get() {  # url, destination
  [ -s "$2" ] && return 0
  mkdir -p "$(dirname "$2")"
  echo "Downloading $(basename "$2")"
  curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
}
M="$COMFY/models"
OCV=https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models
get $OCV/face_detection_yunet/face_detection_yunet_2023mar.onnx "$M/face_match/face_detection_yunet_2023mar.onnx"
get $OCV/face_recognition_sface/face_recognition_sface_2021dec.onnx "$M/face_match/face_recognition_sface_2021dec.onnx"

if [ "${1:-}" = "--models" ]; then
  K=https://huggingface.co/Comfy-Org/Krea-2/resolve/main
  get $K/diffusion_models/krea2_turbo_fp8_scaled.safetensors "$M/diffusion_models/krea2_turbo_fp8_scaled.safetensors"
  get $K/text_encoders/qwen3vl_4b_fp8_scaled.safetensors "$M/text_encoders/qwen3vl_4b_fp8_scaled.safetensors"
  get $K/vae/qwen_image_vae.safetensors "$M/vae/qwen_image_vae.safetensors"
  get https://huggingface.co/conradlocke/krea2-identity-edit/resolve/main/krea2_identity_edit_v1_2.safetensors "$M/loras/krea2_identity_edit_v1_2.safetensors"
fi

echo; echo "Check:"
have() { if [ -n "$(find -L "$M" -name "$1" -size +100k -print -quit 2>/dev/null)" ]; then echo "  OK       $1"; else echo "  MISSING  $1"; fi; }
for f in krea2_turbo_fp8_scaled.safetensors qwen3vl_4b_fp8_scaled.safetensors qwen_image_vae.safetensors \
         krea2_identity_edit_v1_2.safetensors face_detection_yunet_2023mar.onnx face_recognition_sface_2021dec.onnx; do have "$f"; done
[ -f "$COMFY/custom_nodes/comfyui-krea2edit/__init__.py" ] && echo "  OK       comfyui-krea2edit" || echo "  MISSING  comfyui-krea2edit"
"$PY" -c "import cv2" 2>/dev/null && echo "  OK       OpenCV" || echo "  MISSING  OpenCV"
echo; echo "Now restart ComfyUI and refresh the page. To download missing models: bash setup_pod.sh --models"
