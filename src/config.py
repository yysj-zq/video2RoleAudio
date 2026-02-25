from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


class Config:
    """简单的 YAML 配置封装。"""

    def __init__(self, raw: Dict[str, Any], root: Path) -> None:
        self._raw = raw
        self.root = root

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "Config":
        cfg_path = Path(path).resolve()
        if not cfg_path.exists():
            raise FileNotFoundError(f"Config file not found: {cfg_path}")
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        project_root = cfg_path.parent
        return cls(raw=raw, root=project_root)

    def get(self, *keys: str, default: Any = None) -> Any:
        node: Any = self._raw
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    # 便捷属性
    @property
    def work_dir(self) -> Path:
        rel = self.get("paths", "work_dir", default="./workdir")
        return (self.root / rel).resolve()

    @property
    def output_dir(self) -> Path:
        rel = self.get("paths", "output_dir", default="./outputs")
        return (self.root / rel).resolve()

    @property
    def models_dir(self) -> Path:
        rel = self.get("paths", "models_dir", default="./models")
        return (self.root / rel).resolve()

    @property
    def target_sample_rate(self) -> int:
        return int(self.get("audio", "target_sample_rate", default=16000))

    @property
    def mono(self) -> bool:
        return bool(self.get("audio", "mono", default=True))

    @property
    def separation_backend(self) -> str:
        return str(self.get("separation", "backend", default="demucs"))

    @property
    def separation_enabled(self) -> bool:
        return bool(self.get("separation", "enabled", default=True))

    @property
    def separation_model_name(self) -> str:
        return str(self.get("separation", "model_name", default="htdemucs"))

    @property
    def separation_device(self) -> str:
        return str(self.get("separation", "device", default="auto"))

    @property
    def diarization_backend(self) -> str:
        return str(self.get("diarization", "backend", default="pyannote"))

    @property
    def diarization_env_var(self) -> str:
        return str(self.get("diarization", "env_var_name", default="PYANNOTE_TOKEN"))

    @property
    def diarization_model(self) -> str:
        return str(
            self.get(
                "diarization",
                "pretrained_model",
                default="pyannote/speaker-diarization-3.1",
            )
        )

    @property
    def diarization_device(self) -> str:
        return str(self.get("diarization", "device", default="auto"))

    @property
    def diarization_num_speakers(self) -> Optional[int]:
        value = self.get("diarization", "num_speakers", default=None)
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @property
    def diarization_min_speakers(self) -> int:
        return int(self.get("diarization", "min_speakers", default=1))

    @property
    def diarization_max_speakers(self) -> int:
        return int(self.get("diarization", "max_speakers", default=8))

    @property
    def assembly_mode(self) -> str:
        return str(self.get("assembly", "mode", default="concatenate"))

    @property
    def assembly_concat_silence(self) -> float:
        return float(self.get("assembly", "concat_silence", default=0.2))

    @property
    def api_host(self) -> str:
        return str(self.get("frontend", "host", default="0.0.0.0"))

    @property
    def api_port(self) -> int:
        return int(self.get("frontend", "port", default=8000))

