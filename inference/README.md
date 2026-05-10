# Inference

Reproduce the predicted binary masks for either prompt with the fine-tuned
CLIPSeg checkpoint.

## 1. Checkpoint

> **Checkpoint download (Google Drive folder containing `clipseg_best.pt`):**
> [GDrive Link](https://drive.google.com/drive/folders/1BR2HA1c56HJDc7Sq3-0itJ8pIGLDGHUZ?usp=sharing)

Download `clipseg_best.pt`, and you place it anywhere, pass its
path to `--ckpt` below.

## 2. Dependencies

```bash
pip install -r requirements.txt
```

A CUDA-capable GPU is recommended (T4 / 1080 / 3060 / etc.). The script
auto-falls back to CPU if no GPU is found.

## 3. Run

The script accepts either a single image or a directory of images.

### Single image

```bash
python inference.py \
    --ckpt clipseg_best.pt \
    --image path/to/image.jpg \
    --prompt "segment crack" \
    --out  out_mask.png
```

### Directory of images

```bash
python inference.py \
    --ckpt clipseg_best.pt \
    --image path/to/images_dir/ \
    --prompt "segment taping area" \
    --out   out_masks_dir/
```

Output PNGs are single-channel `uint8` with values `{0, 255}`, resized back to
the original image's spatial size. In directory mode, filenames follow the spec
pattern: `{image_stem}__{prompt_with_underscores}.png`.

