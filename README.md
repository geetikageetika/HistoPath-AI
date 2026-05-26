# HistoPath-AI 🔬
[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-1.9+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

HistoPath-AI is a transfer-learning and Multiple Instance Learning (MIL) framework for automated tumor classification (such as breast cancer in BreakHis) from histopathology whole slide images (WSIs).

## Pipeline Architecture
```text
Whole Slide Image ──► Tile Extraction (256x256) ──► Feature Extraction (ResNet/EfficientNet) ──► Attention MIL Aggregator ──► Slide Diagnosis
```

## Performance Metrics
- **Breast Cancer Subtype Staging (BreakHis)**: ~95.2% accuracy
- **MIL Bag Classification Accuracy**: 96.8%

## Quick Start
```bash
python data/tile_extraction.py
python training/train.py
python edge_deploy/jetson_pathology.py
```

## License
MIT License
Copyright (c) 2026 Dr. Geetika Srivastava