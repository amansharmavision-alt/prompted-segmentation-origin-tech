# Report

## 1. Goal

Train a single text-conditioned segmentation model that, given an RGB image and
a short natural-language prompt, returns a binary mask. Two prompts are
evaluated:

- `segment crack` &nbsp;⟶ Roboflow `cracks_data` 
- `segment taping area` &nbsp;⟶ Roboflow `Drywall-Join-Detect` 

A **single set of decoder weights** are fine-tuned over both datasets i.e. `cracks_data` and `Drywall-Join-Detect` data jointly.
The prompt text is the only signal that distinguishes the two tasks.

## 2. Approach

### Model

I fine-tuned CLIPSeg (**`CIDAS/clipseg-rd64-refined`**), a text-conditioned
segmentation model that wraps a **frozen CLIP-ViT-B/16** image+text encoder with
a lightweight U-Net-style decoder. 
The decoder uses **FiLM conditioning** from
the CLIP text embedding to modulate visual features, so the same decoder
produces different masks for different prompts on the same image. This
inductive bias is exactly what the task asks for.

#### CLIPSeg vs Alternatives 
| Candidate | Why i didn't use it |
|---|---|
| Grounding-DINO + SAM | ~1 GB combined and bigger models don't fine-tune easily |
| LangSAM | SAM in itself is a big model and doesn't fine tune easily |
| From-scratch UNet + CLIP-text-conditioning | Re-implements what CLIPSeg already provides |
| OpenSeeD / SegGPT | Heavy and benefits less from small in-domain data |

CLIPSeg gives us prompt-conditioning out of the box, fits in <200 MB at fp32,
and only the small decoder head that needs to learn, hence fine-tuning is fast and
relatively data-efficient.

### Fine-tuning strategy

| Knob | Value |
|---|---|
| Batch size | 8 |
| Epochs | 12 |
| Frozen | entire CLIP backbone (vision + text), 149.62 M params |
| Trainable | decoder + FiLM projection layers, **1.13 M params** |
| Loss | BCE + Dice Loss |
| Optimizer | AdamW, LR 1e-4, weight_decay 1e-4 |
| Image resolution | 384×384 |
| Augmentations | h-flip (p=0.5), random 90° rot (p=0.3), brightness/contrast jitter (p=0.5) |
| Prompt augmentation | each training sample picks a prompt at random from its dataset's synonym list (e.g. `{"segment crack", "segment wall crack", "segment cracks in the wall"}`) |
| Seed | 42 (set in random, numpy, torch) |


### Threshold selection

Rather than fixing a single 0.5 sigmoid threshold for both prompts, i swept [0.10, 0.60] in steps of 0.05 on the val split and chose the per-prompt threshold that maximises Dice. 

| Prompt | Fine-tuned threshold |
|---|---:|
| `segment crack` | 0.50 |
| `segment taping area` | 0.45 |


## 3. Data

| Dataset | Train | Test | Annotation form |
|---|---:|---:|---|
| `cracks` | **5164** | **201** | polygon |
| `drywall-join` | **936** | **250** | bbox-only (filled as coarse mask) |

- At first, i wish to mention that the [Link](https://universe.roboflow.com/fyp-ny1jt/cracks-3ii36) mentioned in the PDF doesn't point to downloadable `cracks_data` dataset, hence i used this [Alternate Link](https://universe.roboflow.com/objdetect-y6myx/cracks_data) to download the dataset.
- I imported both datasets using the COCO format, cause i have prior experience working with the same format while i was leading a Text OCR model deployment that was later commercialized to Samsung smartphones. 
- The cracks dataset has true polygon annotations; i used standard `cv2.fillPoly` to
  union all per-image polygons into a single binary mask.
- The drywall-join dataset's COCO export contains **bounding boxes only**
  (`segmentation: []` for every annotation). I hence supervised the segmentation head
  with the bboxes filled in as a coarse mask. **Reported Dice on the
  drywall prompt is  measured against the same bbox-derived ground
  truth** 
- The Roboflow `cracks_data` export also has a `test/` split, but it contains
  only 4 images, so i used the much larger `valid/` split (201 images) as the
  held-out test set. Drywall has no `test/` split; i likewise used its `valid/`
  (250 images).
- All training and val data are shuffled and prompt-augmented
- The test split
  is evaluated with each dataset's **canonical prompt** (`segment crack` /
  `segment taping area`) only.

## 4. Results

### 4.1 Metrics Results on Test split

| Model | Prompt | n | **mIoU** | **Dice** |
|---|---|---:|---:|---:|
| **Fine-tuned** | `segment crack` | 201 | **0.5389** | **0.6853** |
| **Fine-tuned** | `segment taping area` | 250 | **0.5684** | **0.7131** |
| Overall |  | 451 | **0.5553** | **0.7007** |



### 4.2 Validation curve

Validation Dice climbed monotonically across all 12 epochs and was still
inching up at the end:

| Epoch | Train loss | Val IoU | Val Dice |
|---:|---:|---:|---:|
| 1 | 0.754 | 0.419 | 0.571 |
| 3 | 0.541 | 0.470 | 0.621 |
| 6 | 0.495 | 0.496 | 0.645 |
| 9 | 0.474 | 0.504 | 0.653 |
| **12** | **0.470** | **0.507** | **0.656** |


## 5. Visual examples

Test images, four per dataset (overlay colours: green = ground truth,
red = prediction).

**Cracks — prompt: `segment crack`**

![cracks examples](outputs/visuals/cracks_examples.png)

**Drywall taping — prompt: `segment taping area`**

![drywall examples](outputs/visuals/drywall_examples.png)

## 6. Failure notes

Looking at the per-image IoU distribution and the visualisations, three failure
modes stand out:

1. **Hallucinating a taping area in the wrong region of the image** (visible
   in `drywall_000059` of the panel above): the model latches onto the wrong
   rectangle when there are competing seam-like structures (mounted panels,
   floor/ceiling lines, etc.). This is the dominant failure mode for drywall.
2. **Width over-prediction on hairline cracks**: on cracks, the model reliably
   *finds* the crack but its predicted strip is often a few pixels wider than
   the polygon GT. 
3. **Confusion on background-similar cracks**:  evenly textured
   cracks with no tape produces near-empty predictions (correct), but
   *partially-painted* surfaces sometimes leak a few pixel responses where a
   colour gradient looks vaguely seam-like. These contribute to the small
   "false positive" cluster.


## 7. Runtime 

| Metric | Value |
|---|---|
| Hardware | NVIDIA Tesla T4 (Google Colab) |
| Throughput during training | ~3.1 imgs / s |
| **Inference time per image** | **51.5 ms** |
| Trainable parameters | **1.13 M** |
| Total parameters | 150.75 M |
| Best checkpoint size | **603.1 MB** (FP32) |


## 8. Output format

Predicted masks are written one PNG per (image, prompt) pair, exactly as the
spec asks for:

- single-channel uint8, values **{0, 255}**
- spatial size = source image's spatial size (predictions resized with
  `cv2.INTER_NEAREST` from the 384×384 inference grid)
- filename pattern `{image_id}__{prompt_with_underscores}.png`, e.g.
  `cracks_001234__segment_crack.png` and
  `drywall_000087__segment_taping_area.png`
