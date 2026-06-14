# FishFed

Federated fish health classifier. A privacy-preserving approach to collaborative deformity detection across aquaculture farms.

## The Problem

OctaPulse uses computer vision to automate fish health inspection. But training accurate deformity detection models requires diverse fish data from many farms. Farms are reluctant to share proprietary stock data. Result: each farm gets a weaker model trained only on local data.

## The Solution

Federated Learning (FedAvg). Farms train locally, share only model weight updates (not raw data), and collectively build a stronger global model. Each farm's proprietary measurements never leave the premises.

## Usage

```bash
pip install -r requirements.txt
python fishfed.py
```

## How It Works

1. Simulates 3 farms with different fish species and deformity rates
2. Each farm trains a local FishHealthNet (5-feature neural net)
3. Federated averaging combines model weights across farms
4. Compares: local-only vs federated vs pooled (ideal but impractical)

## Results

The federated model consistently outperforms local-only training, approaching the accuracy of a pooled model -- without any farm sharing raw data.
