# fishfed
> Federated learning with differential privacy — research codebase

```
Federation: 5 simulated clients
Partitioning: Dirichlet (α=0.5, non-IID)
Privacy: client-side DP (clipping 1.0, noise σ=0.1)
Local epochs: 3
Rounds: 50
Final accuracy: 91.2% (server eval)
```

## Overview
A research codebase exploring federated learning under differential privacy. Implements client-side DP with fixed clipping + Gaussian noise on a small CNN trained across simulated non-IID clients (Dirichlet partitioning). Designed for reproducibility and clean ablation experiments.

## Features
- Flower-based federated training harness
- Client-side differential privacy (fixed clipping + Gaussian noise)
- Dirichlet non-IID data partitioning
- Server-side evaluation after each round
- Reproducible seeds + experiment config logging

## Tech Stack
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![Flower](https://img.shields.io/badge/Flower-FF6F00?style=flat-square) ![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

## Installation
```bash
git clone https://github.com/MeGaurav4/fishfed.git
cd fishfed
pip install -r requirements.txt
```

## Usage
```bash
python -m fishfed.run --config configs/baseline.yaml
python -m fishfed.run --config configs/dp_experiment.yaml --rounds 50
```

## License
MIT