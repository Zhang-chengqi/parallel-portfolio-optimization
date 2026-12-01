#!/usr/bin/env python3
"""Generate realistic US stock returns using an FF5 factor model."""

import os

import numpy as np
import pandas as pd


def parse_ff(csv_path, skip=4):
    with open(csv_path) as f:
        lines = f.readlines()
    header = lines[skip].strip().split(",")
    rows = []
    for line in lines[skip + 1:]:
        line = line.strip()
        if not line or "Copyright" in line:
            break
        parts = line.split(",")
        try:
            date = int(parts[0])
            vals = [float(x) for x in parts[1:]]
            rows.append([date] + vals)
        except ValueError:
            continue
    return header, np.array(rows)


def generate_ff1000_returns(
    dates,
    factors,
    *,
    n_assets=1000,
    seed=42,
):
    """Generate returns with a local RNG so benchmark state is isolated."""
    rng = np.random.RandomState(seed)
    n_months = len(factors)
    factor_cov = np.cov(factors.T)
    factor_std = np.sqrt(np.diag(factor_cov))
    market_vol = factor_std[0]

    betas = np.zeros((n_assets, 5))
    betas[:, 0] = np.abs(rng.randn(n_assets) * 0.4 + 1.0)
    betas[:, 1] = rng.randn(n_assets) * 0.3
    betas[:, 2] = rng.randn(n_assets) * 0.3
    betas[:, 3] = rng.randn(n_assets) * 0.2
    betas[:, 4] = rng.randn(n_assets) * 0.2

    idio_vol = np.maximum(
        0.01, market_vol * (0.5 + 1.5 * rng.rand(n_assets)))
    alphas = rng.randn(n_assets) * 0.002
    returns = np.zeros((n_months, n_assets))
    for i in range(n_assets):
        systematic = factors.dot(betas[i])
        noise = rng.randn(n_months) * idio_vol[i]
        returns[:, i] = alphas[i] + systematic + noise
    return returns, betas, idio_vol, alphas


def main():
    data_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "data"))
    _, ff5 = parse_ff(os.path.join(data_dir, "FF5_Monthly.csv"))
    ff5 = ff5[-240:, :]
    dates = ff5[:, 0].astype(int)
    factors = ff5[:, 1:6] / 100.0
    n_months = len(factors)
    n_assets = 1000
    returns, betas, _, _ = generate_ff1000_returns(
        dates,
        factors,
        n_assets=n_assets,
        seed=42,
    )

    cols = ["date"] + [f"A{i + 1:04d}" for i in range(n_assets)]
    data = np.column_stack([dates, returns * 100.0])
    df = pd.DataFrame(data, columns=cols)
    out = os.path.join(data_dir, "ff1000_returns.csv")
    tmp = out + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, out)
    print(f"Saved {n_assets} assets x {n_months} months -> {out}")
    print(f"Returns: mean={100*returns.mean():.4f}%, std={100*returns.std():.4f}%")
    print(
        f"Betas: market mean={betas[:, 0].mean():.2f}, "
        f"max={betas[:, 0].max():.2f}"
    )


if __name__ == "__main__":
    main()
