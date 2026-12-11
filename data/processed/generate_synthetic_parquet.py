"""
Genera una base sintética de indicadores con bloques plantados y la guarda en parquet.

Columnas del parquet:
    indicator   : identificador del indicador
    true_block  : bloque (dominio) verdadero
    series      : serie temporal (lista de floats, ya estacionaria)
    embedding   : embedding del "nombre" (lista de floats, norma unitaria)

Uso:
    python generate_synthetic_parquet.py
    python generate_synthetic_parquet.py --n_nodes 1336 --emb_dim 1024 --sigma_t 1.0 --sigma_s 0.6

Dependencias: numpy, pandas, pyarrow
"""
import argparse

import numpy as np
import pandas as pd

# Proporciones de los bloques (Tabla 4 del artículo)
BLOCK_SIZES = np.array([237, 199, 175, 162, 162, 156, 103, 88, 10], float)


def generate(n_nodes=400, n_years=22, emb_dim=64, sigma_t=0.5, sigma_s=0.4,
             global_factor=0.3, frac_negative=0.15, w_common=1.3, w_block=1.0,
             sem_mismatch=0.0, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # --- bloques plantados ---
    sizes = np.maximum(3, np.round(BLOCK_SIZES / BLOCK_SIZES.sum() * n_nodes).astype(int))
    sizes[np.argmax(sizes)] += n_nodes - sizes.sum()
    labels = np.repeat(np.arange(len(sizes)), sizes)
    rng.shuffle(labels)
    K = len(sizes)

    # --- series: factor latente por bloque + factor global + ruido ---
    block_f = rng.standard_normal((K, n_years))
    global_f = rng.standard_normal(n_years)
    loadings = rng.uniform(0.7, 1.3, n_nodes)
    signs = np.where(rng.random(n_nodes) < frac_negative, -1.0, 1.0)
    X = (signs * loadings)[:, None] * block_f[labels]
    X += global_factor * global_f
    X += sigma_t * rng.standard_normal((n_nodes, n_years))
    X = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)

    # --- embeddings: componente común + bloque + ruido ---
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    m = unit(rng.standard_normal(emb_dim))
    mu = unit(rng.standard_normal((K, emb_dim)))
    sem_labels = labels.copy()
    if sem_mismatch > 0:  # nombres que sugieren otro dominio
        flip = rng.random(n_nodes) < sem_mismatch
        sem_labels[flip] = rng.integers(0, K, flip.sum())
    eps = rng.standard_normal((n_nodes, emb_dim)) / np.sqrt(emb_dim)
    E = unit(w_common * m + w_block * mu[sem_labels] + sigma_s * eps)

    return pd.DataFrame({
        "indicator": [f"ind_{i:04d}" for i in range(n_nodes)],
        "true_block": labels,
        "series": list(X),
        "embedding": list(E),
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_nodes", type=int, default=400)
    ap.add_argument("--n_years", type=int, default=22)
    ap.add_argument("--emb_dim", type=int, default=64)
    ap.add_argument("--sigma_t", type=float, default=0.5)
    ap.add_argument("--sigma_s", type=float, default=0.4)
    ap.add_argument("--sem_mismatch", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="synthetic_indicators.parquet")
    a = ap.parse_args()

    df = generate(a.n_nodes, a.n_years, a.emb_dim, a.sigma_t, a.sigma_s,
                  sem_mismatch=a.sem_mismatch, seed=a.seed)
    df.to_parquet(a.out, index=False)
    print(f"Guardado {a.out}: {len(df)} indicadores, "
          f"{a.n_years} años, embeddings de dim {a.emb_dim}")
