from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Literal, TypedDict

import json
import os

from demucs.pretrained import get_model
from pyannote.audio import Pipeline

from .config import Config


ModelKind = Literal["separation", "diarization"]


class ModelStatus(TypedDict):
    current_backend: str
    current_model: str
    available_models: List[Dict[str, str]]
    downloaded: List[str]


class ModelsInfo(TypedDict):
    separation: ModelStatus
    diarization: ModelStatus


@dataclass
class _Manifest:
    separation_downloaded: List[str]
    diarization_downloaded: List[str]

    @classmethod
    def load(cls, path: Path) -> "_Manifest":
        if not path.exists():
            return cls(separation_downloaded=[], diarization_downloaded=[])
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return cls(separation_downloaded=[], diarization_downloaded=[])
        return cls(
            separation_downloaded=list(data.get("separation_downloaded") or []),
            diarization_downloaded=list(data.get("diarization_downloaded") or []),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")


# 这里维护一些常见可选模型，方便前端渲染下拉选项。
_DEMUCS_MODELS: List[Dict[str, str]] = [
    {"name": "htdemucs", "label": "htdemucs（默认，Hybrid Transformer）"},
    {"name": "htdemucs_ft", "label": "htdemucs_ft（微调版）"},
    {"name": "mdx_extra_q", "label": "mdx_extra_q（更高质量，较慢）"},
]

_PYANNOTE_MODELS: List[Dict[str, str]] = [
    {
        "name": "pyannote/speaker-diarization-community-1",
        "label": "speaker-diarization-community-1（社区模型，资源占用较低）",
    },
    {
        "name": "pyannote/speaker-diarization-3.1",
        "label": "speaker-diarization-3.1（官方模型，效果更好，需付费 Token）",
    },
]


def _manifest_path(cfg: Config) -> Path:
    return cfg.models_dir / "model_manifest.json"


def load_models_info(cfg: Config) -> ModelsInfo:
    """
    返回当前模型配置 + 已通过本模块预下载过的模型列表。
    注意：是否“已下载”仅依据本 manifest 文件记录，
    不会去扫描第三方库的缓存目录。
    """
    manifest = _Manifest.load(_manifest_path(cfg))

    separation_status: ModelStatus = {
        "current_backend": cfg.separation_backend,
        "current_model": cfg.separation_model_name,
        "available_models": _DEMUCS_MODELS,
        "downloaded": list(manifest.separation_downloaded),
    }

    diarization_status: ModelStatus = {
        "current_backend": cfg.diarization_backend,
        "current_model": cfg.diarization_model,
        "available_models": _PYANNOTE_MODELS,
        "downloaded": list(manifest.diarization_downloaded),
    }

    return {"separation": separation_status, "diarization": diarization_status}


class ModelManagerError(RuntimeError):
    pass


def _ensure_valid_choice(kind: ModelKind, name: str) -> None:
    if kind == "separation":
        candidates = {m["name"] for m in _DEMUCS_MODELS}
    else:
        candidates = {m["name"] for m in _PYANNOTE_MODELS}
    if name not in candidates:
        raise ModelManagerError(f"不支持的模型名称: {name}")


def preload_model(cfg: Config, kind: ModelKind, name: str) -> None:
    """
    预下载指定模型权重到本地缓存目录。
    - Demucs 会使用其默认的缓存路径（通常在用户 home 目录下）；
      这里仅负责触发一次加载，后续调用将直接复用缓存。
    - pyannote.audio 同理，依赖 Hugging Face 缓存目录。
    """
    _ensure_valid_choice(kind, name)

    manifest_path = _manifest_path(cfg)
    manifest = _Manifest.load(manifest_path)

    if kind == "separation":
        # 只需确保 get_model 成功调用一次，即表示已完成下载。
        get_model(name=name)
        if name not in manifest.separation_downloaded:
            manifest.separation_downloaded.append(name)
    else:
        token_env = cfg.diarization_env_var
        token = os.environ.get(token_env)
        if not token:
            raise ModelManagerError(
                f"未找到 Hugging Face Token（环境变量 {token_env}），无法预下载 pyannote 模型。"
            )
        # 同样只需触发一次 from_pretrained，后续会走缓存。
        Pipeline.from_pretrained(name, token=token)
        if name not in manifest.diarization_downloaded:
            manifest.diarization_downloaded.append(name)

    manifest.save(manifest_path)


def select_model(cfg: Config, kind: ModelKind, name: str) -> ModelsInfo:
    """
    更新内存中的 Config，从而影响后续任务使用的模型。
    为了简单起见，这里不回写 config.yaml，而是运行时生效。
    """
    _ensure_valid_choice(kind, name)

    # 直接修改底层 raw 配置字典，避免破坏 Config 接口。
    if kind == "separation":
        node: Dict[str, Any] = cfg._raw.setdefault("separation", {})  # type: ignore[attr-defined]
        node["model_name"] = name
    else:
        node = cfg._raw.setdefault("diarization", {})  # type: ignore[attr-defined]
        node["pretrained_model"] = name

    # 返回最新状态，方便 API 直接返回给前端。
    return load_models_info(cfg)

