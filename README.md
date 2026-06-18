# fishfed
> Federated fish health classifier — NumPy proof-of-concept

## Overview
A proof-of-concept federated learning experiment for aquaculture farms. Each farm trains a small neural network locally to detect fish deformities (length, weight, fin ratio, opacity, spine curvature); only model weights are averaged across farms using FedAvg. Data never leaves any individual farm.

The repo compares three regimes — local-only training, federated averaging, and pooled-data (oracle) — and writes the results to `federated_report.json`.

## Features
- Simulated non-IID fish health data across 3 farms (different sizes, deformity rates, fish profiles)
- 2-layer neural net (5 → 32 → 16 → 1) implemented from scratch in NumPy (no PyTorch, no TensorFlow)
- FedAvg aggregation across simulated clients
- Centralized baseline (pooled all data) for comparison
- Reproducible seeds for farm data generation and model init
- JSON report with per-method average accuracy

## Tech Stack
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) ![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

## Installation

```bash
git clone https://github.com/MeGaurav4/fishfed.git
cd fishfed
pip install -r requirements.txt
```

## Usage

```bash
python fishfed.py
```

Outputs a comparison of local-only, federated, and pooled accuracies, and writes `federated_report.json`.

## License

MIT — see [LICENSE](./LICENSE).