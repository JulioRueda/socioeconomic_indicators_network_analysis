import hashlib
import json
import logging
import os
from pathlib import Path
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

log = logging.getLogger(__name__)

EMBEDDING_VERSION = "1"

def _to_bytes(x) -> bytes:
    if isinstance(x, np.ndarray):
        if x.dtype == object:
            return repr((x.shape, [_to_bytes(v) for v in x.ravel()])).encode()
        return f"{x.dtype}{x.shape}".encode() + x.tobytes()
    return repr(x).encode()


def _hash_df(h, df: pd.DataFrame) -> None:
    for value in df.index:
        h.update(repr(value).encode())
    for i in range(df.shape[1]):
        for value in df.iloc[:, i]:
            b = _to_bytes(value)
            h.update(len(b).to_bytes(8, "little"))
            h.update(b)
def _cache_key(df: pd.DataFrame, cfg_emb: DictConfig) -> str:
    meta = {
        "config": OmegaConf.to_container(cfg_emb, resolve=True),
        "columns": [str(c) for c in df.columns],
        "dtypes": [str(t) for t in df.dtypes],
        "version": EMBEDDING_VERSION,
    }
    h = hashlib.sha256()
    h.update(json.dumps(meta, sort_keys=True).encode())
    _hash_df(h, df)
    return h.hexdigest()[:16]


def cached_embedding(df, cfg_emb, make_embedding, cache_dir: Path) -> pd.DataFrame:
    path = cache_dir / f"emb_{_cache_key(df, cfg_emb)}.pkl"

    if path.exists():
        log.info("Embeddings cargados de caché: %s", path)
        return pd.read_pickle(path)

    log.info("Calculando embeddings...")
    df_emb = make_embedding(**cfg_emb)(df)

    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    df_emb.to_pickle(tmp)
    tmp.replace(path)  # evita dejar un caché a medias si se interrumpe
    return df_emb
