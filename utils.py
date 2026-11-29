import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger("mathmodel")


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def extract_boxed(text: str) -> str | None:
    """Extract the last balanced \\boxed{...}; supports nested braces."""
    if not isinstance(text, str):
        return None

    token = r"\boxed{"
    hits = []
    pos = 0
    while True:
        start = text.find(token, pos)
        if start < 0:
            break
        i = start + len(token)
        depth = 1
        out = []
        while i < len(text) and depth:
            char = text[i]
            if char == "{":
                depth += 1
                if depth > 1:
                    out.append(char)
            elif char == "}":
                depth -= 1
                if depth > 0:
                    out.append(char)
            else:
                out.append(char)
            i += 1
        if depth == 0:
            hits.append("".join(out).strip())
        pos = i
    return hits[-1] if hits else None


def normalize_text(value: Any) -> str:
    """Convert scalar values to trimmed strings; map null-like values to empty."""
    if value is None:
        return ""
    try:
        if bool(pd.isna(value)):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def pick_columns(df):
    cols = {str(column).lower(): column for column in df.columns}
    problem = next(
        (cols[name] for name in ("problem", "prompt", "question", "statement", "task") if name in cols),
        None,
    )
    solution = next(
        (cols[name] for name in ("solution", "completion", "answer", "proof", "response") if name in cols),
        None,
    )
    if problem is None or solution is None:
        raise ValueError(
            f"Could not infer problem/solution columns. Found: {list(df.columns)}"
        )
    return problem, solution


def is_finite_number(value):
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False
