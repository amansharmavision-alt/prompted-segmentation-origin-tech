import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import CLIPSegForImageSegmentation, CLIPTokenizerFast

MODEL_NAME = "CIDAS/clipseg-rd64-refined"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
DEFAULT_THRESHOLDS = {
    "segment crack": 0.50,
    "segment taping area": 0.45,
}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def slugify(s):
    return s.replace(" ", "_").replace("/", "-")


def load_model(ckpt_path, device):
    model = CLIPSegForImageSegmentation.from_pretrained(MODEL_NAME)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
    model.load_state_dict(sd, strict=True)
    return model.eval().to(device)


@torch.no_grad()
def predict_mask(model, tokenizer, image_path, prompt, img_size, threshold, device, mean, std):
    img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(image_path)
    H, W = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(resized).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
    x = (x - mean) / std
    enc = tokenizer([prompt], padding=True, return_tensors="pt")
    out = model(
        input_ids=enc["input_ids"].to(device),
        attention_mask=enc["attention_mask"].to(device),
        pixel_values=x,
        interpolate_pos_encoding=True,
    )
    logits = out.logits if out.logits.dim() == 3 else out.logits.unsqueeze(0)
    probs = torch.sigmoid(logits)[0].cpu().numpy()
    mask_low = (probs > threshold).astype(np.uint8) * 255
    return cv2.resize(mask_low, (W, H), interpolation=cv2.INTER_NEAREST)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="path to clipseg_best.pt")
    ap.add_argument("--image", required=True, help="path to an image file or a directory of images")
    ap.add_argument("--prompt", required=True, choices=list(DEFAULT_THRESHOLDS.keys()))
    ap.add_argument("--out", required=True, help="output PNG (single image) or output directory (directory input)")
    ap.add_argument("--img-size", type=int, default=384)
    ap.add_argument("--threshold", type=float, default=None)
    args = ap.parse_args()

    threshold = args.threshold if args.threshold is not None else DEFAULT_THRESHOLDS[args.prompt]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")
    print(f"[ckpt]   {args.ckpt}")
    print(f"[prompt] {args.prompt!r}  (threshold={threshold:.2f})")

    model = load_model(args.ckpt, device)
    tokenizer = CLIPTokenizerFast.from_pretrained(MODEL_NAME)
    mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)

    image_path = Path(args.image)
    out_path = Path(args.out)
    slug = slugify(args.prompt)

    if image_path.is_dir():
        out_path.mkdir(parents=True, exist_ok=True)
        files = sorted(p for p in image_path.iterdir() if p.suffix.lower() in IMG_EXTS)
        if not files:
            raise SystemExit(f"no images found in {image_path}")
        for p in files:
            mask = predict_mask(model, tokenizer, p, args.prompt, args.img_size, threshold, device, mean, std)
            out_file = out_path / f"{p.stem}__{slug}.png"
            cv2.imwrite(str(out_file), mask)
            print(f"  {p.name} -> {out_file}")
        print(f"[done] wrote {len(files)} masks to {out_path}")
    else:
        mask = predict_mask(model, tokenizer, image_path, args.prompt, args.img_size, threshold, device, mean, std)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), mask)
        print(f"[done] wrote {out_path}")


if __name__ == "__main__":
    main()
