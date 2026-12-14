# Error analysis: where the trained detector fails

Failure-mode analysis of the `resnet50` checkpoint (epoch 12) on the PASCAL VOC 2007 test split. All numbers below come from `reports/error_analysis/stats.json` in this folder.

## Reproduction check

Measured mAP@0.5 on the sample: **0.8023**. Published value in `reports/eval_test_resnet50.json`: **0.7984**. The checkpoint SHA-256 matches the `weights_sha256` field in that report, so the analysis runs on the same weights that produced the published number.

## Method

The project inference path is used unchanged: `src.dataset.VOCDetectionDataset` loads the image and `src.model.VOCFasterRCNN` performs the internal resize and normalisation (`min_size=600`, `max_size=1000`). Detections are matched to ground truth with the PASCAL VOC devkit rule at IoU 0.5; objects flagged `difficult` are excluded from scoring (301 objects ignored, 111 detections ignored because they matched a difficult object). Matching is greedy in descending confidence order, the same order `src.metrics` uses.

Every ground-truth object and every retained detection falls in exactly one bucket:

| Bucket | Meaning |
| --- | --- |
| correct | matched at IoU >= 0.5 with the right class |
| localization | right class, best IoU between 0.1 and 0.5 |
| class_confusion | matched at IoU >= 0.5 under the wrong class name |
| missed | no detection with IoU >= 0.1 at any class (ground truth only) |
| background | kept detection whose best IoU with any ground truth is below 0.1 |
| duplicate | extra detection on an object already detected correctly |
| other | detection overlapping a wrong-class object at IoU 0.1-0.5, so neither localization nor background |

## Sample

The official split holds 4952 images. The split list is shuffled with seed **0** and the first **500** images are used, so any prefix is still a uniform random subset. Every number in this document is computed on 500 images with seed 0; none of them is presented as a full-split figure. The sample holds 1292 non-difficult objects and 1565 detections above the confidence threshold of 0.5.

## Bucket counts

Detection side and object side are counted separately, so each column sums to its own total.

| Bucket | Detections | % of detections | Ground-truth objects | % of objects |
| --- | --- | --- | --- | --- |
| correct | 1122 | 71.7% | 1189 | 92.0% |
| localization | 169 | 10.8% | 54 | 4.2% |
| class_confusion | 58 | 3.7% | 4 | 0.3% |
| background | 144 | 9.2% | 0 | 0.0% |
| duplicate | 23 | 1.5% | 0 | 0.0% |
| missed | 0 | 0.0% | 42 | 3.3% |
| other | 49 | 3.1% | 3 | 0.2% |

Precision at the 0.5 threshold = 1122/1565 = **0.717**. Recall = 1122/1292 = **0.868**.

## Per class

| Class | Objects | Detections | Correct | Localization | Missed | AP | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pottedplant | 55 | 54 | 36 | 6 | 13 | 0.530 | 0.574 | 0.654 |
| boat | 30 | 27 | 23 | 6 | 1 | 0.548 | 0.667 | 0.767 |
| chair | 74 | 101 | 62 | 2 | 10 | 0.648 | 0.545 | 0.838 |
| aeroplane | 27 | 26 | 21 | 2 | 4 | 0.723 | 0.769 | 0.778 |
| sofa | 22 | 41 | 21 | 1 | 0 | 0.764 | 0.463 | 0.955 |
| bird | 51 | 48 | 42 | 6 | 2 | 0.771 | 0.833 | 0.824 |
| diningtable | 22 | 45 | 21 | 1 | 0 | 0.784 | 0.422 | 0.955 |
| bottle | 45 | 46 | 39 | 1 | 2 | 0.800 | 0.804 | 0.867 |
| tvmonitor | 29 | 39 | 27 | 0 | 1 | 0.828 | 0.667 | 0.931 |
| dog | 50 | 66 | 49 | 1 | 0 | 0.838 | 0.667 | 0.980 |
| train | 32 | 41 | 31 | 1 | 0 | 0.854 | 0.707 | 0.969 |
| bicycle | 25 | 25 | 24 | 1 | 0 | 0.854 | 0.880 | 0.960 |
| horse | 37 | 45 | 35 | 0 | 1 | 0.866 | 0.733 | 0.946 |
| bus | 27 | 26 | 26 | 0 | 0 | 0.870 | 0.885 | 0.963 |
| person | 532 | 654 | 504 | 20 | 8 | 0.879 | 0.746 | 0.947 |
| sheep | 20 | 22 | 19 | 1 | 0 | 0.885 | 0.818 | 0.950 |
| car | 123 | 144 | 120 | 3 | 0 | 0.888 | 0.806 | 0.976 |
| cow | 25 | 30 | 25 | 0 | 0 | 0.889 | 0.767 | 1.000 |
| motorbike | 38 | 48 | 36 | 2 | 0 | 0.895 | 0.729 | 0.947 |
| cat | 28 | 37 | 28 | 0 | 0 | 0.933 | 0.703 | 1.000 |

## Class confusion

| Truth class | Predicted class | Count |
| --- | --- | --- |
| chair | sofa | 8 |
| horse | cow | 4 |
| dog | cat | 4 |
| cat | dog | 4 |
| bus | car | 3 |
| chair | person | 2 |
| cow | dog | 2 |
| person | sofa | 2 |
| chair | diningtable | 2 |
| sofa | person | 2 |
| sofa | chair | 2 |
| bird | dog | 2 |

## Object size and truncation

| Size bin | Objects | Correct % | Missed % | Localization % |
| --- | --- | --- | --- | --- |
| large(>96^2) | 800 | 96.4% | 1.1% | 2.4% |
| small(<32^2) | 76 | 77.6% | 13.2% | 7.9% |
| medium(32^2-96^2) | 416 | 86.3% | 5.5% | 7.0% |

| Truncation | Objects | Correct % | Missed % | Localization % |
| --- | --- | --- | --- | --- |
| whole | 693 | 91.9% | 4.5% | 2.7% |
| truncated | 599 | 92.2% | 1.8% | 5.8% |

## Interpretation

Most of the error mass is not lost objects. Of 1292 objects, 92.0% are found with a correct box and 3.3% are missed outright. On the detection side the two largest error buckets are imprecise boxes (10.8%) and confident detections sitting on nothing (9.2%), which together account for 20.0% of all retained detections. The weakness is box precision and RPN sensitivity to object-like texture, not a failure to see objects.

Object size is the strongest single factor. Objects smaller than 32x32 px are missed at 13.2% (10 of 76) against 1.1% (9 of 800) for objects above 96x96 px. Truncation does not show the same effect on this sample: truncated objects are missed less often than whole ones, so truncation cannot be offered as an explanation here.

The weakest classes are pottedplant (AP 0.530), boat (AP 0.548), chair (AP 0.648). These are classes whose instances are small, low-contrast or heavily occluded in VOC: potted plants blend into foliage, boats sit on water at a distance, chairs appear as partial frames behind tables. Two classes show a different signature: sofa keeps 41 detections for 22 objects (precision 0.46) and diningtable keeps 45 for 22 (precision 0.42), so those are over-generation rather than under-detection. The confusion pairs are semantically adjacent (chair/sofa/diningtable, horse/cow, dog/cat), which is what a classifier limited by context and not by local appearance produces.

Class frequency shapes how much weight each row can carry. `person` alone is 532 of the 1292 objects; the rarest classes here (sheep 20, sofa 22, diningtable 22) have too few instances in a 500-image sample for their per-class numbers to be read as tight estimates. The size and truncation effects are the findings that survive the sample size; small gaps between individual classes do not.

## Reproducing this

From the repository root, with the checkpoint at `weights/resnet50/resnet50_best.pth` and VOC 2007 under `data/VOCdevkit/VOC2007/`:

```bash
python -m scripts.error_analysis --limit 500 --seed 0
```

This writes `stats.json`, `stats.csv` and the annotated examples into `reports/error_analysis/`. Add `--cache-dir <path>` to reuse per-image detections between runs.
