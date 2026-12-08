"""Config loading and small shared helpers."""
import argparse
import zlib
from pathlib import Path

import numpy as np
import yaml

GENERIC_FORM = "_generic"   # form_id used for the generic-control prompt


def load_config(path="config.yaml"):
    path = Path(path).resolve()
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = path.parent
    for key, value in cfg["paths"].items():
        p = Path(value)
        cfg["paths"][key] = p if p.is_absolute() else root / p
    out = cfg["paths"]["outputs"]
    cfg["paths"]["features"] = out / "features"
    cfg["paths"]["results"] = out / "results"
    cfg["paths"]["figures"] = out / "figures"
    return cfg


def ensure(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def forms_by_id(cfg):
    return {f["id"]: f for f in cfg["forms"]}


def stable_seed(base, *parts):
    """Deterministic per-item seed (same on every machine, unlike Python's hash())."""
    key = "|".join(str(p) for p in parts).encode()
    return (int(base) + zlib.crc32(key)) % (2 ** 31 - 1)


def rng(cfg, *parts):
    return np.random.default_rng(stable_seed(cfg["seed"], *parts))


def cli(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="config.yaml")
    return parser
