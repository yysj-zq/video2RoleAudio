from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from .config import Config
from .utils import ensure_dir

_INITIALIZED = False


def _default_log_dir() -> Path:
    """
    当未提供 Config 时，使用项目根目录下的 logs 目录。
    """
    project_root = Path(__file__).resolve().parent.parent
    return ensure_dir(project_root / "logs")


def setup_logging(cfg: Optional[Config] = None) -> None:
    """
    初始化全局日志配置。

    - 日志同时输出到控制台和文件（默认 logs/app.log）。
    - 使用简单的轮转日志，单文件最大约 10MB，最多保留 5 个历史文件。
    - 多次调用是幂等的，不会重复添加 handler。
    """
    global _INITIALIZED
    if _INITIALIZED:
        return

    if cfg is not None:
        # 允许通过 config.yaml 中的 paths.log_dir 自定义日志目录
        rel = cfg.get("paths", "log_dir", default="./logs")
        log_dir = ensure_dir((cfg.root / rel).resolve())
    else:
        log_dir = _default_log_dir()

    log_file = log_dir / "app.log"

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    # 避免在外部已经配置过 logging 时重复添加 handler
    if root_logger.handlers:
        _INITIALIZED = True
        return

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] [%(name)s] %(message)s (%(pathname)s:%(lineno)d)",
    )

    file_handler = RotatingFileHandler(
        filename=str(log_file),
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(fmt)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(fmt)

    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    _INITIALIZED = True

