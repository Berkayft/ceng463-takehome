"""Loading, label-agnostic cleaning and the fixed train/validation/test split.

Nothing in this module learns from the data: every cleaning rule is a fixed,
row-level rule, so applying it before splitting cannot leak information.
Imputation, scaling and encoding are learned later, inside model pipelines,
on training data only.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C

RAW_COLUMNS = None  # filled on first load


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(verify: bool = True) -> pd.DataFrame:
    """Read the raw CSV. The literal string 'NULL' marks missing agent/company/country."""
    global RAW_COLUMNS
    if verify:
        digest = sha256(C.DATA_RAW)
        if digest != C.DATA_SHA256:
            raise RuntimeError(f"Checksum mismatch for {C.DATA_RAW}: {digest}")
    df = pd.read_csv(C.DATA_RAW, keep_default_na=False, na_values=["", "NA", "NULL"])
    RAW_COLUMNS = list(df.columns)
    return df


def duplicate_key(df: pd.DataFrame, columns) -> pd.Series:
    """64-bit hash of the listed columns; identical rows get identical keys."""
    return pd.util.hash_pandas_object(df[columns], index=False).astype("uint64")


def clean(df: pd.DataFrame, drop_duplicates: bool = True):
    """Apply the fixed cleaning rules. Returns (clean_df, log) where log lists
    every rule with the number of rows it touched."""
    raw_cols = list(df.columns)
    df = df.copy()
    df["row_id"] = np.arange(len(df))                 # position in the raw file
    df["dup_key"] = duplicate_key(df, raw_cols)       # identical raw rows share a key
    log = []

    if drop_duplicates:
        mask = df.duplicated(subset=raw_cols, keep="first")
        log.append(("Drop exact duplicate rows (all 32 raw columns; keep first)", int(mask.sum()), "dropped"))
        df = df.loc[~mask]

    guests = df["adults"] + df["children"].fillna(0) + df["babies"]
    mask = guests == 0
    log.append(("Drop bookings with zero guests (adults+children+babies = 0)", int(mask.sum()), "dropped"))
    df = df.loc[~mask]

    mask = (df["adr"] < 0) | (df["adr"] > 1000)
    log.append(("Drop impossible average daily rate (adr < 0 or adr > 1000)", int(mask.sum()), "dropped"))
    df = df.loc[~mask]

    mask = df["meal"] == "Undefined"
    log.append(("meal 'Undefined' -> 'SC' (same meaning per data descriptor)", int(mask.sum()), "recoded"))
    df.loc[mask, "meal"] = "SC"

    for col in ["market_segment", "distribution_channel"]:
        mask = df[col] == "Undefined"
        log.append((f"{col} 'Undefined' -> missing", int(mask.sum()), "recoded"))
        df.loc[mask, col] = np.nan

    # agent/company are identifiers, not quantities: store as category labels.
    for col in ["agent", "company"]:
        df[col] = df[col].map(lambda v: np.nan if pd.isna(v) else str(int(v)))

    # sklearn encoders are most predictable with plain object columns.
    for col in C.CATEGORICAL_FEATURES + ["reservation_status", "assigned_room_type"]:
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)

    month_num = df["arrival_date_month"].map({m: i + 1 for i, m in enumerate(C.MONTHS)})
    df["arrival_date"] = pd.to_datetime(
        dict(year=df["arrival_date_year"], month=month_num, day=df["arrival_date_day_of_month"])
    )
    df = df.reset_index(drop=True)
    return df, pd.DataFrame(log, columns=["rule", "rows", "action"])


def split_indices(y: np.ndarray, seed: int, stratify: bool = True):
    """Two-stage 60/20/20 split -> (train_idx, val_idx, test_idx)."""
    idx = np.arange(len(y))
    dev_idx, test_idx = train_test_split(
        idx, test_size=C.TEST_FRAC, stratify=y if stratify else None, random_state=seed
    )
    val_share_of_dev = C.VAL_FRAC / (1 - C.TEST_FRAC)
    train_idx, val_idx = train_test_split(
        dev_idx, test_size=val_share_of_dev,
        stratify=y[dev_idx] if stratify else None, random_state=seed,
    )
    return train_idx, val_idx, test_idx


def make_split(df: pd.DataFrame, seed: int = C.SEED) -> pd.Series:
    """Stratified 60/20/20 split on the target. Returns a label per row."""
    train_idx, val_idx, test_idx = split_indices(df[C.TARGET].to_numpy(), seed, stratify=True)
    part = np.empty(len(df), dtype=object)
    part[train_idx], part[val_idx], part[test_idx] = "train", "val", "test"
    return pd.Series(part, index=df.index, name="partition")


def get_split(df: pd.DataFrame) -> pd.Series:
    """Create the split once and persist it (keyed by raw row_id); afterwards
    always reload the saved file so every question uses identical partitions."""
    if C.SPLIT_FILE.exists():
        saved = pd.read_csv(C.SPLIT_FILE)
        mapping = dict(zip(saved["row_id"], saved["partition"]))
        part = df["row_id"].map(mapping)
        if part.isna().any() or len(saved) != len(df):
            raise RuntimeError("Saved split does not match the cleaned data; delete it and rerun Q1.")
        return part.rename("partition")
    part = make_split(df)
    C.SPLITS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"row_id": df["row_id"], "partition": part}).to_csv(C.SPLIT_FILE, index=False)
    return part


def load_dataset():
    """Convenience loader used by Q2/Q4/Q5: cleaned data + fixed partition column."""
    df, _ = clean(load_raw())
    df["partition"] = get_split(df)
    return df


def xy(df: pd.DataFrame, partition: str | None = None, features=None):
    features = features or C.FEATURES
    if partition is not None:
        df = df[df["partition"] == partition]
    return df[features], df[C.TARGET].to_numpy()
