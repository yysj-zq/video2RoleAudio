from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch

DeviceLiteral = Literal["cpu", "cuda"]


def resolve_device(preference: str = "auto") -> DeviceLiteral:
    """根据配置字符串选择 PyTorch 设备。"""
    pref = (preference or "auto").lower()
    if pref == "cpu":
        return "cpu"
    if pref == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    # auto
    return "cuda" if torch.cuda.is_available() else "cpu"


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

