# FasterRCNN-implementation-object-detection
PyTorch implementation of Faster R-CNN on PASCAL VOC 2007, deployed as an interactive Streamlit web app for object detection.

## Error analysis

A failure-mode breakdown of the `resnet50` checkpoint on 500 test images (seed 0) shows that most error mass is not lost objects: 92.0% of the 1,292 ground-truth objects are found with a correct box and only 3.3% are missed outright.
The two largest error buckets on the detection side are imprecise boxes (10.8% of 1,565 detections) and confident detections on background (9.2%).
Object size is the strongest single factor: objects under 32x32 px are missed 13.2% of the time against 1.1% for objects above 96x96 px.

Details, per-class tables and annotated examples: [docs/error_analysis.md](docs/error_analysis.md) and [reports/error_analysis/](reports/error_analysis/).
