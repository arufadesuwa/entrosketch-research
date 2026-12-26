"""
Portable dataset loader & cache helper for EntroSketch benchmarks.

Downloads public datasets on demand via scikit-learn (`fetch_20newsgroups`,
`fetch_openml`) and caches them under `./data` (or `ENTROSKETCH_DATA_DIR` if set).
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import fetch_20newsgroups, fetch_openml
from sklearn.model_selection import train_test_split

DEFAULT_DATA_DIR = Path(
    os.environ.get("ENTROSKETCH_DATA_DIR", str(Path(__file__).resolve().parent.parent / "data"))
)

NEWSGROUPS_6CLS = [
    "comp.graphics",
    "rec.sport.baseball",
    "sci.med",
    "sci.space",
    "soc.religion.christian",
    "talk.politics.guns",
]


def _ensure_dir(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def load_dataset(name: str, data_dir: Path = DEFAULT_DATA_DIR) -> Any:
    """Load a benchmark dataset by name, fetching and caching it locally if absent."""
    cache_dir = _ensure_dir(Path(data_dir))
    pkl_path = cache_dir / f"{name}.pkl"
    if pkl_path.exists():
        with open(pkl_path, "rb") as f:
            return pickle.load(f)

    if name == "magic_telescope":
        ds = fetch_openml("MagicTelescope", version=1, as_frame=False, data_home=str(cache_dir))
        X = np.asarray(ds.data, dtype=np.float64)
        y = (np.asarray(ds.target) == "g").astype(int)
        obj: Any = (X, y)
    elif name == "spambase":
        ds = fetch_openml("spambase", version=1, as_frame=False, data_home=str(cache_dir))
        X = np.asarray(ds.data, dtype=np.float64)
        y = np.asarray(ds.target, dtype=int)
        obj = (X, y)
    elif name == "adult_15k":
        ds = fetch_openml("adult", version=2, as_frame=True, data_home=str(cache_dir))
        df_full = ds.data.copy()
        y_full = (ds.target.astype(str).str.strip().isin([">50K", ">50K."])).astype(int).to_numpy()
        idx_sub, _ = train_test_split(
            np.arange(len(y_full)), train_size=15000, random_state=42, stratify=y_full
        )
        df = df_full.iloc[idx_sub].reset_index(drop=True)
        y = y_full[idx_sub]
        records = [
            {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in row.items()}
            for row in df.to_dict(orient="records")
        ]
        obj = (df, records, y)
    elif name == "newsgroups_6cls":
        ds = fetch_20newsgroups(
            subset="all",
            categories=NEWSGROUPS_6CLS,
            remove=("headers", "footers", "quotes"),
            data_home=str(cache_dir),
        )
        obj = (list(ds.data), np.asarray(ds.target, dtype=int), list(ds.target_names))
    else:
        raise ValueError(f"Unknown benchmark dataset: {name!r}")

    with open(pkl_path, "wb") as f:
        pickle.dump(obj, f)
    return obj
