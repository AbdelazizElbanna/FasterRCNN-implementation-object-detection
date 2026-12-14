# Faster R-CNN on PASCAL VOC 2007

### Two torchvision backbones, trained and evaluated end to end

[![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0%2Bcu130-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![torchvision](https://img.shields.io/badge/torchvision-0.26.0%2Bcu130-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html)
[![Dataset](https://img.shields.io/badge/Dataset-PASCAL%20VOC%202007-orange)](http://host.robots.ox.ac.uk/pascal/VOC/voc2007/)
[![Test mAP@0.5](https://img.shields.io/badge/Test%20mAP%400.5-79.84%25-success)](#results)
[![Parameters](https://img.shields.io/badge/Parameters-41.50M%20%2F%2019.08M-blue)](#latency-and-compute-profile)
[![Space](https://img.shields.io/badge/Demo-Hugging%20Face%20Space-ffcc4d?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/AbdelazizElbanna/fasterrcnn-voc2007-demo)

A Faster R-CNN detector for the 20 PASCAL VOC 2007 classes, built on torchvision's `fasterrcnn_resnet50_fpn` and `fasterrcnn_mobilenet_v3_large_fpn`. The COCO classification head is replaced with a 21-class VOC head, both backbones are trained on the official VOC 2007 `train` split, and both checkpoints are published on the Hugging Face Hub next to the evaluation reports that back every number in this file.

ResNet50-FPN reaches **79.84% mAP@0.5** on the 4,952-image VOC 2007 test split and MobileNetV3-FPN reaches **75.79%**, scored with the VOC 2007 11-point average precision at IoU 0.5. The published ResNet-50 checkpoint holds **41,502,776** parameters and the MobileNetV3 checkpoint holds **19,076,404**, counted from the weight files themselves. One full test pass takes **604.79 s** for ResNet50-FPN and **99.08 s** for MobileNetV3-FPN on a Tesla T4.

---

<p align="center">
  <img src="docs/figures/architecture.png" alt="Faster R-CNN inference path: input transform, backbone body, FPN neck, RPN head, RoIAlign, box head, FastRCNNPredictor, detections" width="100%">
</p>
<p align="center">
  <em>Figure 1. The detector this repository trains, drawn from <a href="src/model.py"><code>src/model.py</code></a> and from the shapes stored in the two published checkpoints. Parameter counts per block are measured from <code>resnet50_best.pth</code> and <code>mobilenet_v3_best.pth</code>.</em>
</p>

<p align="center">
  <img src="docs/figures/model_pipeline.png" alt="One VOC 2007 image followed through the published checkpoint: resize and normalise, backbone stages C3 to C5, FPN levels P2 to P6, RPN proposals before and after NMS, RoIAlign on one proposal, the 21 class scores, and the final detections" width="100%">
</p>
<p align="center">
  <em>Figure 2. The forward pass that produces a detection, opened up: 000030.jpg enters as 500 x 375 px, is resized to 800 x 608 px and normalised, and leaves as 3 detections.</em><br>
  <em>Between those two ends the figure shows the real C3 to C5 and P2 to P6 feature maps, 121,515 proposals before NMS and 1,000 after it, one proposal resampled to 7 x 7, and its 21 class scores. Every count belongs to this one image and was read off this run.</em>
</p>

---

### Demonstration: the Gradio app on its Hugging Face Space

<p align="center">
  <img src="docs/figures/demo_space.gif" alt="Gradio app on the Hugging Face Space: empty app, one sample detected with ResNet50-FPN, then the same second sample through the compare tab with both backbones" width="82%">
</p>
<p align="center">
  <em>Screen capture of <a href="https://huggingface.co/spaces/AbdelazizElbanna/fasterrcnn-voc2007-demo">the Space</a>, which serves <a href="app/gradio_app.py"><code>app/gradio_app.py</code></a>. The recording shows the empty app, one VOC sample detected with ResNet50-FPN, and then a second sample through the compare tab, where the two backbones disagree on the same image: ResNet50-FPN keeps three detections around the cat and MobileNetV3-FPN labels part of the same object as a dog. The Space runs on CPU. The Streamlit app in <a href="app/app.py"><code>app/app.py</code></a> is a separate front end and is not what this recording shows.</em>
</p>

---

## Table of Contents

1. [What this project is](#what-this-project-is)
2. [Model architecture](#model-architecture)
3. [Dataset](#dataset)
4. [Training recipe and reproducibility](#training-recipe-and-reproducibility)
5. [Results](#results)
6. [Error analysis](#error-analysis)
7. [Latency and compute profile](#latency-and-compute-profile)
8. [Applications](#applications)
9. [Project structure](#project-structure)
10. [Install and run](#install-and-run)
11. [Limitations](#limitations)
12. [References](#references)

---

## What this project is

The repository trains and evaluates a Faster R-CNN detector on PASCAL VOC 2007, then serves it two ways. It is a complete, reproducible pipeline rather than a notebook experiment: the dataset reader builds the exact tensor and target contract torchvision detection models expect, the training loop checkpoints every epoch, the evaluator writes a JSON report that records the SHA-256 of the weights it scored, and the two front ends load those same weights from the Hub.

What is in the box:

- **Two trained backbones.** ResNet50-FPN at 79.84% test mAP@0.5 and MobileNetV3-FPN at 75.79%, both from torchvision's COCO-pretrained detection models with a fresh 21-class head.
- **A VOC 2007 data pipeline.** XML parsing with `difficult` and `truncated` flags preserved, official split files, bounding-box-safe horizontal flips, and a collate function that keeps images and targets as tuples because VOC images have mixed resolutions and object counts.
- **The official metric.** 11-point interpolated average precision per class at IoU 0.5, with matches to `difficult` objects ignored, implemented in `src/metrics.py` and used by both training and evaluation.
- **Published reports.** `reports/eval_test_resnet50.json` and `reports/eval_test_mobilenet_v3.json` hold the full test-split result, per-class AP, evaluation wall time, checkpoint epoch, environment, and the weight SHA-256. `reports/logs/` holds the per-epoch history of both runs.
- **An error analysis.** A 500-image failure breakdown of the ResNet-50 checkpoint with annotated examples, in `docs/error_analysis.md` and `reports/error_analysis/`.
- **Two front ends.** A Streamlit app with a WebRTC camera tab and a Gradio app that runs as the Hugging Face Space.

The weights live in the model repository [AbdelazizElbanna/fasterrcnn-voc2007](https://huggingface.co/AbdelazizElbanna/fasterrcnn-voc2007) as `resnet50/resnet50_best.pth` and `mobilenet_v3/mobilenet_v3_best.pth`, together with the two `history.json` files.

---

## Model architecture

`src/model.py` wraps the torchvision detector in a `VOCFasterRCNN` module. The only structural change to the pretrained model is the box predictor: the COCO 91-class head is replaced by `FastRCNNPredictor(in_features, 21)`, where 21 is 20 VOC classes plus background (`src/constants.py`). Everything else, including the FPN neck, the RPN, the RoIAlign pooling and the two-layer box head, is the torchvision implementation.

The input path is fixed by the constructor defaults in `VOCFasterRCNN`: `min_size=600` and `max_size=1000`, so the short side of every image is resized to 600 px and the long side is capped at 1000 px before the FPN sees it. Images enter as `float32` tensors in `[0, 1]`; normalisation happens inside torchvision's `GeneralizedRCNNTransform`, which is why `get_transforms(train=False)` returns `None` for evaluation.

| Component | ResNet50-FPN parameters | tensors | MobileNetV3-FPN parameters | tensors |
| :--- | ---: | :---: | ---: | :---: |
| Backbone body (ResNet-50 or MobileNetV3-Large) | 23,561,152 | 265 | 2,996,352 | 262 |
| FPN neck | 3,344,384 | 16 | 1,467,392 | 8 |
| RPN head | 593,935 | 6 | 609,355 | 6 |
| RoI box head (two FC layers) | 13,895,680 | 4 | 13,895,680 | 4 |
| FastRCNNPredictor (21 classes) | 107,625 | 4 | 107,625 | 4 |
| **Total** | **41,502,776** | **295** | **19,076,404** | **284** |

Two differences between the backbones show up directly in the checkpoint shapes:

| Property | ResNet50-FPN | MobileNetV3-FPN |
| :--- | :--- | :--- |
| FPN input channels | 256, 512, 1024, 2048 | 160, 960 |
| FPN output levels | 4 | 2 |
| RPN objectness logits per location | 3 | 15 |
| RPN box deltas per location | 12 | 60 |
| RoI pooled feature size | 256 x 7 x 7 = 12544 | 256 x 7 x 7 = 12544 |
| Box head output | 1024 | 1024 |
| Class scores and box outputs | 21 and 84 | 21 and 84 |

Both models share the same 13.9M-parameter box head, which is why the parameter gap between the backbones (41.50M against 19.08M) is smaller than the gap between the bodies alone (23.56M against 3.00M).

---

## Dataset

[PASCAL VOC 2007](http://host.robots.ox.ac.uk/pascal/VOC/voc2007/) has 20 object classes plus background. The official split files in `ImageSets/Main/` are used unchanged, and `src/constants.py` expects the standard `data/VOCdevkit/VOC2007/` layout.

| Split | Images | Objects | Non-difficult | Difficult | Truncated | Objects per image | Max objects in one image |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| train | 2,501 | 7,844 | 6,301 | 1,543 | 4,108 | 3.14 | 37 |
| val | 2,510 | 7,818 | 6,307 | 1,511 | 4,036 | 3.12 | 42 |

The test split carries 4,952 images, the number recorded in both evaluation reports. The repository does not include the dataset itself, so download the VOC 2007 trainval and test archives and point the evaluator at the directory you unpack them into; the evaluator reads the test annotations from there.

<p align="center">
  <img src="docs/figures/dataset_class_distribution.png" alt="Horizontal bar chart of non-difficult objects per class in the VOC 2007 train and val splits" width="82%">
</p>
<p align="center">
  <em>Figure 3. Non-difficult objects per class in the two splits the model is trained and selected on. <code>person</code> alone is 2,358 of the 6,301 non-difficult train objects and <code>bus</code> is 115, a spread of about 20x between the most and least frequent class. Counted from the official annotations.</em>
</p>

<p align="center">
  <img src="docs/figures/dataset_objects_per_image.png" alt="Histogram of the number of annotated objects per image for train and val" width="82%">
</p>
<p align="center">
  <em>Figure 4. Objects per image, difficult objects included. Both splits average about 3.1 objects per image and the longest tail reaches 37 objects in train and 42 in val. Mixed object counts are why <code>collate_fn</code> returns tuples instead of stacked tensors.</em>
</p>

<p align="center">
  <img src="docs/figures/dataset_object_size.png" alt="Left: share of objects in the small, medium and large size bins. Right: distribution of object area as a percentage of image area" width="100%">
</p>
<p align="center">
  <em>Figure 5. Object size, using the same bins as the error analysis. Left: share of annotated objects per bin. Right: object area as a percentage of image area on a log scale, with the median at 6.6% across the 15,662 annotated objects in train and val. 17.2% of the objects cover less than 1% of their image and 0.6% cover less than a tenth of a percent.</em>
</p>

| Size bin | train objects | share | val objects | share |
| :--- | :---: | :---: | :---: | :---: |
| small, area < 32x32 px | 789 | 10.1% | 853 | 10.9% |
| medium, 32x32 to 96x96 px | 2,716 | 34.6% | 2,736 | 35.0% |
| large, area > 96x96 px | 4,339 | 55.3% | 4,229 | 54.1% |

<p align="center">
  <img src="docs/figures/dataset_samples_gt.png" alt="Six VOC 2007 val images with ground-truth boxes drawn, difficult objects in orange" width="100%">
</p>
<p align="center">
  <em>Figure 6. Six val images with their ground-truth boxes. Orange boxes are objects flagged <code>difficult</code>, which the metric ignores. The scenes are the ones VOC is hard at: several people at different scales, a partially visible object behind a desk, a small monitor inside a dark vehicle interior.</em>
</p>

---

## Training recipe and reproducibility

Both runs use the same recipe, differing only in the backbone. Every value below comes from `src/train.py`.

| Setting | Value |
| :--- | :--- |
| Initialisation | torchvision COCO detection weights (`weights=DEFAULT`), then a new 21-class head |
| Train / val split | `train` (2,501 images) / `val` (2,510 images) |
| Epochs | 12 |
| Batch size | 4 |
| Optimizer | SGD, momentum 0.9, weight decay 5e-4 |
| Learning rate | 0.005, multiplied by 0.1 at epoch 9 |
| Scheduler | `StepLR(step_size=int(epochs * 0.7), gamma=0.1)` |
| Mixed precision | `torch.amp` autocast and `GradScaler`, CUDA only |
| Augmentation | `RandomHorizontalFlip(p=0.5)`, applied to image and boxes together |
| Resize | short side 600 px, long side at most 1000 px (inside the model) |
| Model selection | validation mAP@0.5 after every epoch, `best.pth` kept on improvement |
| Artifacts per epoch | `last.pth`, `best.pth` and `history.json` in `weights/<backbone>/` |

<p align="center">
  <img src="docs/figures/training_curves.png" alt="Left: mean training loss per epoch for both backbones. Right: validation mAP@0.5 per epoch for both backbones, with the learning rate step marked" width="100%">
</p>
<p align="center">
  <em>Figure 7. Training loss and validation mAP@0.5 per epoch, from <code>reports/logs/resnet50_history.json</code> and <code>reports/logs/mobilenet_v3_history.json</code>. The dashed line marks the learning-rate drop at epoch 9. ResNet50-FPN ends at 79.92% validation mAP in epoch 12, MobileNetV3-FPN at 74.79% in epoch 10. MobileNetV3-FPN converges less smoothly and its loss is still 0.4136 when the schedule ends, against 0.1299 for ResNet50-FPN.</em>
</p>

Reproduce either run from the repository root:

```bash
python -m src.train --backbone resnet50     --epochs 12 --batch-size 4
python -m src.train --backbone mobilenet_v3 --epochs 12 --batch-size 4
```

Both commands write into `weights/<backbone>/`. Resume an interrupted run with `--resume weights/resnet50/last.pth`, and limit a smoke test with `--max-samples 16`. The published reports were produced from these exact settings: `checkpoint_epoch` is 12 for ResNet50-FPN and 10 for MobileNetV3-FPN, which are the epochs their `best.pth` files were saved at.

---

## Results

Both checkpoints were scored on the full test split with `src/evaluate.py`, which loads the published weights (a local file when one exists, the Hub otherwise), records their SHA-256, runs the VOC 11-point mAP@0.5 evaluation, and writes the report JSON.

| Backbone | Initialisation | Test mAP@0.5 | Checkpoint epoch | Val mAP@0.5 at that epoch | Eval time on 4,952 images | Parameters |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: |
| ResNet50-FPN | torchvision COCO weights | **79.84%** | 12 | 79.92% | 604.79 s | 41,502,776 |
| MobileNetV3-FPN | torchvision COCO weights | **75.79%** | 10 | 74.79% | 99.08 s | 19,076,404 |

<p align="center">
  <img src="docs/figures/per_class_ap.png" alt="Per-class average precision at IoU 0.5 for both backbones on the VOC 2007 test split" width="82%">
</p>
<p align="center">
  <em>Figure 8. Per-class AP@0.5 on the test split, from the two report JSONs. ResNet50-FPN is ahead on 17 of 20 classes; MobileNetV3-FPN is ahead on <code>train</code> (0.8814 against 0.8595), <code>boat</code> (0.6824 against 0.6807) and <code>motorbike</code> (0.8524 against 0.8522).</em>
</p>

### Per-class average precision

| Class | ResNet50-FPN AP@0.5 | MobileNetV3-FPN AP@0.5 | Difference |
| :--- | ---: | ---: | ---: |
| car | 0.8911 | 0.8685 | -0.0226 |
| person | 0.8687 | 0.8281 | -0.0406 |
| horse | 0.8667 | 0.8617 | -0.0050 |
| bicycle | 0.8638 | 0.8438 | -0.0199 |
| bus | 0.8620 | 0.8402 | -0.0218 |
| cow | 0.8603 | 0.7970 | -0.0633 |
| train | 0.8595 | 0.8814 | +0.0220 |
| aeroplane | 0.8542 | 0.7521 | -0.1021 |
| cat | 0.8526 | 0.8426 | -0.0101 |
| motorbike | 0.8522 | 0.8524 | +0.0002 |
| dog | 0.8269 | 0.7998 | -0.0272 |
| sheep | 0.8242 | 0.7182 | -0.1060 |
| bird | 0.7780 | 0.7288 | -0.0492 |
| sofa | 0.7763 | 0.7593 | -0.0170 |
| tvmonitor | 0.7655 | 0.7358 | -0.0297 |
| diningtable | 0.7538 | 0.6921 | -0.0616 |
| bottle | 0.7432 | 0.5998 | -0.1434 |
| boat | 0.6807 | 0.6824 | +0.0017 |
| chair | 0.6506 | 0.5582 | -0.0925 |
| pottedplant | 0.5385 | 0.5147 | -0.0237 |
| **mAP@0.5** | **0.7984** | **0.7579** | **-0.0406** |

`pottedplant` (0.5385), `chair` (0.6506) and `boat` (0.6807) are the weakest classes for ResNet50-FPN. For MobileNetV3-FPN the same two are weakest (`pottedplant` 0.5147, `chair` 0.5582) and `bottle` (0.5998) takes the third place that `boat` holds for ResNet50-FPN. The error analysis below looks at where those losses come from.

### Prediction samples

These images come from `reports/demo_samples/`, written by `src/evaluate.py` with `--num-samples` and a fixed seed of 42, so the same test images appear for both backbones.

| Test image | ResNet50-FPN | MobileNetV3-FPN |
| :---: | :---: | :---: |
| 000402 | <img src="reports/demo_samples/resnet50/000402.png" width="300"> | <img src="reports/demo_samples/mobilenet_v3/000402.png" width="300"> |
| 001664 | <img src="reports/demo_samples/resnet50/001664.png" width="300"> | <img src="reports/demo_samples/mobilenet_v3/001664.png" width="300"> |
| 001811 | <img src="reports/demo_samples/resnet50/001811.png" width="300"> | <img src="reports/demo_samples/mobilenet_v3/001811.png" width="300"> |
| 002274 | <img src="reports/demo_samples/resnet50/002274.png" width="300"> | <img src="reports/demo_samples/mobilenet_v3/002274.png" width="300"> |

### How this compares with the published Faster R-CNN result

The original paper reports **73.2% mAP on PASCAL VOC 2007 test** for Faster R-CNN with a VGG-16 backbone, 300 proposals per image, trained on the union of VOC 2007 `trainval` and VOC 2012 `trainval`. That is a different backbone and a different training set from this repository, so the two numbers are not a like-for-like comparison:

| System | Backbone | Training data | Test mAP@0.5 on VOC 2007 |
| :--- | :--- | :--- | :---: |
| Faster R-CNN, Ren et al. 2015 (Table III) | VGG-16 | VOC 2007 trainval + VOC 2012 trainval | 73.2% |
| Faster R-CNN, Ren et al. 2015 (Table III) | VGG-16 | VOC 2007 trainval | 69.9% |
| This repository | ResNet-50-FPN | VOC 2007 train | 79.84% |
| This repository | MobileNetV3-Large-FPN | VOC 2007 train | 75.79% |

The relevant reference row for a single-dataset run is the second one at 69.9%, not the headline 73.2%. This project trains on 2,501 images, one dataset, and still lands above both paper rows, which is what a stronger backbone and a decade of framework improvements buy; it is not evidence that this implementation beats the paper on equal terms.

---

## Error analysis

The ResNet-50 checkpoint was analysed on a sample of the test split to find out where the remaining 20% of mAP goes. The full write-up, with per-class tables, is in [docs/error_analysis.md](docs/error_analysis.md); the machine-readable results are `reports/error_analysis/stats.json` and `stats.csv`, and the annotated images are in `reports/error_analysis/annotated_examples/`.

**How the buckets were computed.** Detections come from the project's own inference path, unchanged: `src/dataset.py` loads the image and `src/model.py` performs the internal resize and normalisation. Each detection is matched to ground truth with the PASCAL VOC devkit rule at **IoU 0.5**, greedily in descending confidence order, exactly as `src/metrics.py` does it. Objects flagged `difficult` are **excluded** from scoring: 301 such objects are ignored, and 111 detections are ignored because they matched one. The sample is the first **500** images of the official test split after shuffling with **seed 0**, with a score threshold of 0.5. It holds 1,292 non-difficult objects and 1,565 kept detections. Measured mAP@0.5 on the sample is 0.8023 against the 0.7984 published for the full split, and the checkpoint SHA-256 matches the report, so the analysis runs on the same weights.

| Bucket | Detections | share of 1,565 | Ground-truth objects | share of 1,292 | Meaning |
| :--- | ---: | ---: | ---: | ---: | :--- |
| correct | 1,122 | 71.7% | 1,189 | 92.0% | matched at IoU >= 0.5 with the right class |
| localization | 169 | 10.8% | 54 | 4.2% | right class, overlap of 0.1 or more that was never matched at 0.5 |
| background | 144 | 9.2% | 0 | 0.0% | kept detection whose best IoU with any object is below 0.1 |
| class_confusion | 58 | 3.7% | 4 | 0.3% | matched at IoU >= 0.5 under the wrong class |
| duplicate | 23 | 1.5% | 0 | 0.0% | extra detection on an object already detected correctly |
| missed | 0 | 0.0% | 42 | 3.3% | no detection with IoU >= 0.1 at any class |
| other | 49 | 3.1% | 3 | 0.2% | overlaps a wrong-class object at IoU 0.1 to 0.5 |

<p align="center">
  <img src="docs/figures/error_buckets.png" alt="Left: share of detections in each error bucket. Right: share of ground-truth objects in each error bucket" width="100%">
</p>
<p align="center">
  <em>Figure 9. The same buckets as a share of each side's total. The detection side and the object side are counted separately, so each panel sums to its own total.</em>
</p>

At a score threshold of 0.5 the detector reaches precision 0.7169 and recall 0.8684 on this sample. Most of the error mass is not lost objects: 92.0% of ground-truth objects are found with a correct box and 3.3% are missed outright. On the detection side the two largest buckets are imprecise boxes (10.8%) and confident detections on background (9.2%), which together are 20.0% of everything the model keeps. The weakness is box precision and RPN sensitivity to object-like texture, not a failure to see objects.

### Object size is the strongest single factor

| Size bin | Objects | Correct | Localization | Missed |
| :--- | ---: | ---: | ---: | ---: |
| small, area < 32x32 px | 76 | 59 (77.6%) | 6 (7.9%) | 10 (13.2%) |
| medium, 32x32 to 96x96 px | 416 | 359 (86.3%) | 29 (7.0%) | 23 (5.5%) |
| large, area > 96x96 px | 800 | 771 (96.4%) | 19 (2.4%) | 9 (1.1%) |

Objects under 32x32 px are missed 13.2% of the time against 1.1% for objects above 96x96 px. Truncation does not show the same effect on this sample: truncated objects are missed 1.8% of the time and whole objects 4.5%, so truncation cannot be offered as an explanation here.

### What the model confuses

<p align="center">
  <img src="docs/figures/error_confusions.png" alt="Heatmap of class confusions at IoU 0.5 or higher, ground-truth class against predicted class" width="68%">
</p>
<p align="center">
  <em>Figure 10. Class confusions at IoU >= 0.5, showing every pair that occurs at least twice in <code>stats.json</code>. The pairs are semantically adjacent: chair with sofa and diningtable, horse with cow, dog with cat.</em>
</p>

### Annotated examples

| Failure type | Image | What happened |
| :--- | :---: | :--- |
| Localization | <img src="reports/error_analysis/annotated_examples/localization_002118.png" width="330"> | A row of parked cars where the class is right and the box is not: a `car` detection at 1.00 whose overlap with the annotated car is 0.70. |
| Class confusion | <img src="reports/error_analysis/annotated_examples/class_confusion_008922.png" width="330"> | A `sofa` detection at 0.98 landing on an annotated `chair` at IoU 0.52. The geometry is right and the label is wrong. |
| Background | <img src="reports/error_analysis/annotated_examples/background_001769.png" width="330"> | A `person` detection at 1.00 with no annotated object underneath it at all (best IoU 0.00), beside correct horse detections. |
| Duplicate | <img src="reports/error_analysis/annotated_examples/duplicate_003598.png" width="330"> | A second `bird` detection at 0.98 on an object that a higher-scoring detection already covered correctly at IoU 0.52. |

The caption burned into each image is the analysis script's own one-line verdict for that detection, and the four files are taken unmodified from `reports/error_analysis/annotated_examples/`.

Two classes carry a different signature from the rest: `sofa` keeps 41 detections for 22 objects (precision 0.46) and `diningtable` keeps 45 for 22 (precision 0.42), so those are over-generation rather than under-detection. Class frequency limits how much weight the small classes can carry: `person` alone is 532 of the 1,292 objects in the sample, while `sheep` (20), `sofa` (22) and `diningtable` (22) are too rare here for their per-class numbers to be read as tight estimates. The size effect is the finding that survives the sample size.

---

## Latency and compute profile

Every number below is measured, not estimated. The timings are the `eval_time_sec` field of the two report JSONs, and the parameter counts are read from the published checkpoints.

| Measure | ResNet50-FPN | MobileNetV3-FPN |
| :--- | ---: | ---: |
| Test images | 4,952 | 4,952 |
| Total evaluation wall time | 604.79 s | 99.08 s |
| Time per image | 122.1 ms | 20.0 ms |
| Throughput | 8.19 images/s | 49.98 images/s |
| Parameters | 41,502,776 | 19,076,404 |
| Parameter tensors | 295 | 284 |
| Checkpoint size | 166,101,162 bytes (158.4 MiB) | 76,399,649 bytes (72.9 MiB) |

The two checkpoints on the Hub, and the SHA-256 each report JSON recorded for the weights it scored:

```
resnet50/resnet50_best.pth           2dcf3e59f59093c6f4e39f76cb5f9aa9a7f415f16ddbf4cbb6bdb6daaa3b2364
mobilenet_v3/mobilenet_v3_best.pth   e73adfd7758b462c56629f82adb06e3ca00a8cf4446921e2a1e52105d39df2b8
```

**How the timings were taken.** `src/evaluate.py` starts its timer before the evaluation loop and stops it after the last image has been scored, so `eval_time_sec` covers dataloading, the forward pass, and the matching plus average-precision computation over the whole split. It is an end-to-end evaluation cost, not a single-image latency benchmark: no per-image p50 or p95 was recorded, and no warmup iterations were excluded. The device and software stack are recorded in each report's `env` block: Tesla T4, CUDA, Python 3.13.16, torch 2.11.0+cu130, torchvision 0.26.0+cu130.

No CPU timing is stored in the repository: both apps display a per-request latency at run time but write nothing to disk, so the table above describes GPU evaluation only, and the Space serves the Gradio app on CPU.

**What the numbers say.** MobileNetV3-FPN is 6.10x faster end to end while giving up 4.06 mAP points, and it holds 54% fewer parameters. Both ran on a single Tesla T4, and the checkpoints are small enough to ship in a Hugging Face model repository: 158.4 MiB and 72.9 MiB.

<p align="center">
  <img src="docs/figures/parameter_breakdown.png" alt="Bar chart of parameter counts per component for both backbones" width="86%">
</p>
<p align="center">
  <em>Figure 11. Parameter counts per component, summed from the tensors in each checkpoint. The box head is identical in both models and is the second largest block in each.</em>
</p>

---

## Applications

Two separate front ends ship with the repository. They share the model and the drawing code in `src/inference.py`, but they are different apps with different dependencies and different launch commands.

| | Streamlit app | Gradio app |
| :--- | :--- | :--- |
| File | `app/app.py` | `app/gradio_app.py` |
| Framework | Streamlit plus `streamlit-webrtc` | Gradio |
| Launch | `streamlit run app/app.py` | `python app/gradio_app.py` |
| Requirements | `requirements.txt` | `app/requirements_spaces.txt` (Gradio is provided by the Space runtime) |
| Tabs | Live Camera Demo, Image Detection | Image Detection (Single Model), Compare Both Models, Live Camera Demo |
| Model switch | sidebar selectbox, both models cached | radio per tab, both models cached |
| Extras | download the annotated PNG, sidebar per-class AP expander, random VOC sample picker | example gallery from `app/examples/`, optional ZeroGPU button, streaming webcam |
| Runs on | your machine | [Hugging Face Space](https://huggingface.co/spaces/AbdelazizElbanna/fasterrcnn-voc2007-demo) |

The Space serves `app/gradio_app.py`, not the Streamlit app. Its requirements file is `app/requirements_spaces.txt`, and it loads the weights from the Hub through `src/inference.py`. The recorded demonstration at the top of this page is that Gradio app.

---

## Project structure

```text
FasterRCNN-implementation-object-detection/
├── app/
│   ├── app.py                     # Streamlit front end (image detection + WebRTC camera)
│   ├── gradio_app.py              # Gradio front end, the app served on the Hugging Face Space
│   ├── examples/                  # six VOC sample images used by the Gradio example gallery
│   ├── requirements_spaces.txt    # requirements for the Space
│   └── .gitkeep
├── configs/                       # reserved for run configuration
├── docs/
│   ├── error_analysis.md          # failure-mode write-up (pull request #6)
│   └── figures/                   # every figure used in this README
├── notebooks/
│   ├── 01_voc_eda_and_dataset.ipynb
│   └── 02_train_and_eval.ipynb
├── reports/
│   ├── demo_samples/              # prediction images written by src/evaluate.py
│   │   ├── mobilenet_v3/
│   │   └── resnet50/
│   ├── error_analysis/            # stats.json, stats.csv and 25 annotated failures (pull request #6)
│   ├── eval_test_mobilenet_v3.json
│   ├── eval_test_resnet50.json
│   └── logs/
│       ├── mobilenet_v3_history.json
│       └── resnet50_history.json
├── src/
│   ├── constants.py               # VOC paths, class taxonomy, Hugging Face repo id
│   ├── dataset.py                 # VOCDetectionDataset and collate_fn
│   ├── engine.py                  # one training epoch
│   ├── evaluate.py                # test-split evaluation and report export
│   ├── inference.py               # weight loading, prediction, drawing
│   ├── metrics.py                 # VOC 2007 11-point mAP@0.5
│   ├── model.py                   # VOCFasterRCNN wrapper
│   ├── train.py                   # training entry point
│   ├── transforms.py              # box-safe augmentation
│   └── voc_utils.py               # XML parsing and split loading
├── packages.txt                   # system packages for the Space (fonts for label drawing)
├── requirements.txt
└── README.md
```

---

## Install and run

### 1. Environment

```bash
git clone https://github.com/AbdelazizElbanna/FasterRCNN-implementation-object-detection.git
cd FasterRCNN-implementation-object-detection

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installs torch, torchvision, huggingface_hub, pillow, numpy, streamlit, streamlit-webrtc and av. The Gradio app needs Gradio as well, which `requirements.txt` does not include because the Space runtime supplies it: `pip install gradio`.

### 2. Dataset

Download the VOC 2007 train/val and test archives from the [official challenge page](http://host.robots.ox.ac.uk/pascal/VOC/voc2007/) and unpack them so the layout matches `src/constants.py`:

```text
data/VOCdevkit/VOC2007/
├── Annotations/          # one XML per image
├── ImageSets/Main/       # train.txt, val.txt, trainval.txt, test.txt
├── JPEGImages/           # one JPEG per image
└── SegmentationClass/    # not used
```

Pass a different root with `--voc-root` on any script if you keep the data elsewhere.

### 3. Train

```bash
python -m src.train --backbone resnet50     --epochs 12 --batch-size 4
python -m src.train --backbone mobilenet_v3 --epochs 12 --batch-size 4
```

Useful flags, all defined in `src/train.py`: `--lr`, `--train-split`, `--val-split`, `--num-workers`, `--save-dir`, `--resume`, `--max-samples`.

### 4. Evaluate

```bash
python -m src.evaluate --backbone resnet50     --split test
python -m src.evaluate --backbone mobilenet_v3 --split test
```

This writes `reports/eval_test_<backbone>.json`, copies the training history into `reports/logs/`, and saves prediction images into `reports/demo_samples/<backbone>/`. It uses a local checkpoint if `weights/<backbone>/<backbone>_best.pth` exists, and downloads from the Hub otherwise; `--force-hub` always downloads. Reproducing the published reports means scoring the published weights with `--force-hub`, and the JSON records the weight SHA-256 so you can confirm you did.

### 5. Inference from Python

`src/inference.py` has no command line entry point; the two functions below are what both apps call.

```python
from PIL import Image
from src.inference import load_trained_model, predict_image, draw_detections

model, meta = load_trained_model("resnet50")          # local weights, else the Hub
image = Image.open("app/examples/000001.jpg").convert("RGB")
detections, latency_ms = predict_image(model, image, device=meta["device"], score_thresh=0.5)

print(f"{len(detections)} objects in {latency_ms:.1f} ms on {meta['device']}")
for d in detections:
    print(d["label"], f"{d['score']:.3f}", d["box"])

draw_detections(image, detections).save("prediction.png")

```

### 6. Run the Streamlit app

```bash
streamlit run app/app.py
```

It opens on `http://localhost:8501` with a Live Camera tab (WebRTC, needs a browser that allows camera access) and an Image Detection tab that can compare both backbones side by side.

### 7. Run the Gradio app locally

```bash
python app/gradio_app.py
```

This is the same file the Space serves. Locally it picks CUDA when available and falls back to CPU; on the Space it runs on CPU by default.

### 8. Reproduce the error analysis

```bash
python -m scripts.error_analysis --limit 500 --seed 0
```

The script, the write-up and the annotated images live on the `feat/error-analysis` branch and arrive on `dev` with [pull request #6](https://github.com/AbdelazizElbanna/FasterRCNN-implementation-object-detection/pull/6). It needs the ResNet-50 checkpoint at `weights/resnet50/resnet50_best.pth` and VOC 2007 under `data/VOCdevkit/VOC2007/`, and it writes `stats.json`, `stats.csv` and the annotated examples into `reports/error_analysis/`. Add `--cache-dir <path>` to reuse per-image detections between runs.

---

## Limitations

1. **Trained on VOC 2007 `train` only.** 2,501 images, one dataset, 12 epochs. The paper rows that reach 73.2% use VOC 2007 `trainval` plus VOC 2012 `trainval`, several times the images used here. The 69.9% row is the fair reference, and no attempt was made to match the paper's multi-dataset setting.
2. **Both backbones start from COCO weights.** This is transfer learning, not training from scratch, and the comparison against the paper's VGG-16 from ImageNet is therefore not like for like either.
3. **One seed per backbone.** There is no multi-seed run, so the 4.06-point gap between the two backbones has no variance estimate attached, and no per-image detection records for the full split were kept, so no paired significance test was run.
4. **The error analysis covers 500 of the 4,952 test images.** It is a uniform sample with a fixed seed and it reproduces the published mAP closely (0.8023 against 0.7984), but per-class figures for the rare classes are noisy by construction, and the sample is not the full split.
5. **Evaluation is at a single operating point for precision and recall.** The precision and recall quoted in the error analysis are measured at a score threshold of 0.5. The mAP figures integrate over all thresholds and are unaffected, but the precision and recall are not threshold-free.
6. **No latency benchmark at the level a deployment would need.** The only timings recorded are whole-split evaluation times on a Tesla T4. There is no warmup, no per-image percentile, no CPU measurement and no batch-size sweep in the repository.
7. **Small objects dominate the remaining error.** Objects under 32x32 px are missed 13.2% of the time on the analysis sample. No multi-scale training, tiling or higher input resolution was tried.
8. **The apps are demos, not services.** Both load weights into memory per process, have no queueing, no authentication and no rate limiting, and the Streamlit camera tab depends on WebRTC support in the browser.

---

## References

1. Shaoqing Ren, Kaiming He, Ross Girshick, Jian Sun. *Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks.* [arXiv:1506.01497](https://arxiv.org/abs/1506.01497). The VOC 2007 test result quoted in this README (73.2% mAP with VGG-16 and 07+12 training data, 69.9% with 07 only) is from Table III and the results text of the paper.
2. Tsung-Yi Lin, Piotr Dollar, Ross Girshick, Kaiming He, Bharath Hariharan, Serge Belongie. *Feature Pyramid Networks for Object Detection.* [arXiv:1612.03144](https://arxiv.org/abs/1612.03144). The FPN neck used by both backbones.
3. M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn, A. Zisserman. *The PASCAL Visual Object Classes Challenge 2007 (VOC2007) Results.* [Challenge page](http://host.robots.ox.ac.uk/pascal/VOC/voc2007/). This is the citation the challenge page itself asks users of the data to include.
4. torchvision detection models: [`fasterrcnn_resnet50_fpn`](https://pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html) and [`fasterrcnn_mobilenet_v3_large_fpn`](https://pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn.html).
5. Published weights: [AbdelazizElbanna/fasterrcnn-voc2007](https://huggingface.co/AbdelazizElbanna/fasterrcnn-voc2007) on the Hugging Face Hub, where both checkpoints and their `history.json` files are published.
