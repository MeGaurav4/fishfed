#!/usr/bin/env python3
"""
FishFed: Federated Fish Health Classifier
A proof-of-concept showing how aquaculture farms can collaboratively train
deformity detection models without sharing proprietary fish data.

Dependencies: numpy only (no PyTorch, no Flower)
Usage:
    python3 fishfed.py
"""

import json
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# 1. Simulate fish health data across multiple farms
# ---------------------------------------------------------------------------

def generate_farm_data(
    n_samples: int,
    deformity_rate: float,
    base_length: float,
    base_weight: float,
    seed: int,
) -> tuple:
    rng = np.random.RandomState(seed)
    n_deformed = int(n_samples * deformity_rate)
    n_healthy = n_samples - n_deformed
    noise = 2.0

    def _fish(deformed, count):
        if deformed:
            length = base_length + rng.normal(0, noise, count) - rng.uniform(1.5, 4.0, count)
            weight = base_weight + rng.normal(0, noise * 2, count) - rng.uniform(3.0, 8.0, count)
            fin = rng.uniform(0.15, 0.45, count)
            opacity = rng.uniform(0.3, 0.7, count)
            spine = rng.uniform(0.1, 0.4, count)
        else:
            length = base_length + rng.normal(0, noise, count)
            weight = base_weight + rng.normal(0, noise, count)
            fin = rng.uniform(0.01, 0.12, count)
            opacity = rng.uniform(0.7, 1.0, count)
            spine = rng.uniform(0.0, 0.08, count)
        return np.column_stack([length, weight, fin, opacity, spine])

    X = np.vstack([_fish(True, n_deformed), _fish(False, n_healthy)])
    y = np.hstack([np.ones(n_deformed), np.zeros(n_healthy)])
    idx = rng.permutation(n_samples)
    return X[idx].astype(np.float64), y[idx].astype(np.float64)


FARMS = {
    "Riverbend Trout": dict(n_samples=800, deformity_rate=0.35, base_length=28.0, base_weight=320.0),
    "Coastal Salmon Co": dict(n_samples=600, deformity_rate=0.28, base_length=32.0, base_weight=410.0),
    "Inland Tilapia Farms": dict(n_samples=500, deformity_rate=0.20, base_length=18.0, base_weight=150.0),
}


# ---------------------------------------------------------------------------
# 2. Neural network from scratch (NumPy only)
# ---------------------------------------------------------------------------

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def binary_crossentropy(y_true, y_pred):
    eps = 1e-15
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


class FishHealthNet:
    """2-layer neural net: 5 -> 32 -> 16 -> 1"""

    def __init__(self, input_dim=5, seed=None):
        rng = np.random.RandomState(seed)
        self.W1 = rng.randn(input_dim, 32) * 0.1
        self.b1 = np.zeros(32)
        self.W2 = rng.randn(32, 16) * 0.1
        self.b2 = np.zeros(16)
        self.W3 = rng.randn(16, 1) * 0.1
        self.b3 = np.zeros(1)

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = np.maximum(self.z1, 0)  # ReLU
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = np.maximum(self.z2, 0)  # ReLU
        self.z3 = self.a2 @ self.W3 + self.b3
        self.out = sigmoid(self.z3).squeeze()
        return self.out

    def backward(self, X, y, lr=0.01):
        m = X.shape[0]
        dz3 = self.out - y
        dW3 = self.a2.T @ dz3.reshape(-1, 1) / m
        db3 = dz3.mean()
        dz2 = (dz3.reshape(-1, 1) @ self.W3.T) * (self.z2 > 0)
        dW2 = self.a1.T @ dz2 / m
        db2 = dz2.mean(axis=0)
        dz1 = dz2 @ self.W2.T * (self.z1 > 0)
        dW1 = X.T @ dz1 / m
        db1 = dz1.mean(axis=0)
        self.W3 -= lr * dW3
        self.b3 -= lr * db3
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1

    def train(self, X, y, epochs=5, lr=0.01, verbose=False):
        losses = []
        for epoch in range(epochs):
            self.forward(X)
            loss = binary_crossentropy(y, self.out)
            self.backward(X, y, lr)
            losses.append(loss)
            if verbose:
                print(f"    Epoch {epoch + 1}: loss = {loss:.4f}")
        return losses

    def predict(self, X):
        return (self.forward(X) >= 0.5).astype(float)

    def accuracy(self, X, y):
        return float((self.predict(X) == y).mean())

    def get_params(self):
        return {k: v.copy() for k, v in self.__dict__.items() if k.startswith(("W", "b"))}

    def set_params(self, params):
        for k, v in params.items():
            setattr(self, k, v.copy())


# ---------------------------------------------------------------------------
# 3. Federated Averaging (FedAvg)
# ---------------------------------------------------------------------------

def fed_avg(nets):
    weights = [net.get_params() for net in nets]
    avg = {}
    for key in weights[0]:
        avg[key] = np.mean([w[key] for w in weights], axis=0)
    return avg


# ---------------------------------------------------------------------------
# 4. Main experiment
# ---------------------------------------------------------------------------

def run_experiment(rounds=5, local_epochs=3):
    print(f"\n{'=' * 60}")
    print(f"  FishFed: Federated Fish Health Classifier")
    print(f"  NumPy-only federated learning proof-of-concept")
    print(f"{'=' * 60}")

    # -- generate data per farm --
    farm_data = {}
    for i, (name, cfg) in enumerate(FARMS.items()):
        X, y = generate_farm_data(
            n_samples=cfg["n_samples"],
            deformity_rate=cfg["deformity_rate"],
            base_length=cfg["base_length"],
            base_weight=cfg["base_weight"],
            seed=i + 42,
        )
        split = int(0.8 * len(X))
        farm_data[name] = {
            "X_train": X[:split],
            "y_train": y[:split],
            "X_test": X[split:],
            "y_test": y[split:],
        }
        print(f"\n  Farm: {name}")
        print(f"    Deformity rate: {cfg['deformity_rate']:.0%}")
        print(f"    Samples: {len(X)} ({split} train / {len(X) - split} test)")

    # -- centralized baseline (pooled data) --
    X_pool = np.vstack([d["X_train"] for d in farm_data.values()])
    y_pool = np.hstack([d["y_train"] for d in farm_data.values()])

    pool_net = FishHealthNet(seed=99)
    pool_net.train(X_pool, y_pool, epochs=20, lr=0.01)

    pool_scores = {}
    for name, data in farm_data.items():
        pool_scores[name] = pool_net.accuracy(data["X_test"], data["y_test"])
    pool_avg = float(np.mean(list(pool_scores.values())))

    print(f"\n  --- Centralized (pooled all data) ---")
    for name, acc in pool_scores.items():
        print(f"    Accuracy on {name}: {acc:.2%}")
    print(f"    Average: {pool_avg:.2%}")

    # -- local only baseline --
    local_nets = {}
    local_scores = {}
    for name, data in farm_data.items():
        net = FishHealthNet(seed=99)
        net.train(data["X_train"], data["y_train"], epochs=local_epochs, lr=0.01)
        acc = net.accuracy(data["X_test"], data["y_test"])
        local_nets[name] = net
        local_scores[name] = acc
    local_avg = float(np.mean(list(local_scores.values())))

    print(f"\n  --- Local only (no federation) ---")
    for name, acc in local_scores.items():
        print(f"    Accuracy on {name}: {acc:.2%}")
    print(f"    Average: {local_avg:.2%}")

    # -- federated learning --
    global_net = FishHealthNet(seed=99)
    fed_hist = []
    for rnd in range(1, rounds + 1):
        local_nets = []
        for name, data in farm_data.items():
            net = FishHealthNet(seed=None)
            net.set_params(global_net.get_params())
            net.train(data["X_train"], data["y_train"], epochs=local_epochs, lr=0.01)
            local_nets.append(net)

        avg_params = fed_avg(local_nets)
        global_net.set_params(avg_params)

        rnd_scores = {}
        for name, data in farm_data.items():
            rnd_scores[name] = global_net.accuracy(data["X_test"], data["y_test"])
        avg_acc = float(np.mean(list(rnd_scores.values())))
        fed_hist.append({"round": rnd, "scores": rnd_scores, "avg": avg_acc})
        print(f"\n  --- Federated Round {rnd} ---")
        for name, acc in rnd_scores.items():
            print(f"    Accuracy on {name}: {acc:.2%}")
        print(f"    Average: {avg_acc:.2%}")

    fed_avg_acc = fed_hist[-1]["avg"]

    # -- summary --
    print(f"\n{'=' * 60}")
    print(f"  RESULTS")
    print(f"{'=' * 60}")
    print(f"  {'Method':<22} {'Avg Accuracy':<16}")
    print(f"  {'-' * 22} {'-' * 14}")
    print(f"  {'Local only':<22} {local_avg:<14.2%}")
    print(f"  {'Federated (FedAvg)':<22} {fed_avg_acc:<14.2%}")
    print(f"  {'Pooled (ideal)':<22} {pool_avg:<14.2%}")
    print()
    print(f"  Improvement vs local: {fed_avg_acc - local_avg:+.2%}")
    print(f"  Gap to pooled ideal:  {pool_avg - fed_avg_acc:+.2%}")

    print(f"\n{'=' * 60}")
    print(f"  WHY THIS MATTERS FOR OCTAPULSE")
    print(f"{'=' * 60}")
    print(f"  OctaPulse's model accuracy depends on diverse fish data from")
    print(f"  multiple farms. But farms guard their proprietary stock data.")
    print(f"  Federated learning lets OctaPulse:")
    print(f"    1. Train across N farms without data leaving each site")
    print(f"    2. Improve model accuracy as more farms join the network")
    print(f"    3. Offer privacy as a competitive advantage vs. competitors")
    print(f"  Each farm keeps its measurements. Only model weights are shared.")

    result = {
        "farms": list(FARMS.keys()),
        "local_avg_accuracy": round(local_avg, 4),
        "federated_avg_accuracy": round(fed_avg_acc, 4),
        "pooled_avg_accuracy": round(pool_avg, 4),
        "improvement_vs_local": round(fed_avg_acc - local_avg, 4),
        "gap_to_pooled": round(pool_avg - fed_avg_acc, 4),
        "rounds": rounds,
    }
    report = Path("federated_report.json")
    report.write_text(json.dumps(result, indent=2))
    print(f"\n  Results saved to {report}")

    return result


if __name__ == "__main__":
    run_experiment()
