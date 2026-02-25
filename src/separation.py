from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torchaudio
from demucs.apply import apply_model
from demucs.pretrained import get_model

from .config import Config
from .utils import resolve_device


class SeparationError(RuntimeError):
    pass


def _load_demucs_model(model_name: str, device_str: str) -> torch.nn.Module:
    device_type = resolve_device(device_str)
    model = get_model(name=model_name)
    model.to(torch.device(device_type))
    model.eval()
    return model


def separate_vocals_with_demucs(
    audio_path: str | Path,
    cfg: Config,
    model: Optional[torch.nn.Module] = None,
) -> Path:
    """
    使用 Demucs (Hybrid Transformer htdemucs) 分离人声。

    返回保存的人声音频路径。
    """
    audio_path = Path(audio_path).resolve()
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    device_type = resolve_device(cfg.separation_device)
    device = torch.device(device_type)

    if model is None:
        model = _load_demucs_model(cfg.separation_model_name, cfg.separation_device)

    # Demucs 期望形状为 [channels, time]
    waveform, sample_rate = torchaudio.load(str(audio_path))
    waveform = waveform.to(device)

    with torch.no_grad():
        # sources: [batch, sources, channels, time]
        sources = apply_model(model, waveform[None], device=device, progress=False)[0]

    source_names = getattr(model, "sources", None) or []
    try:
        vocal_index = source_names.index("vocals")
    except ValueError as exc:
        raise SeparationError(
            f"Demucs model '{cfg.separation_model_name}' does not provide 'vocals' stem."
        ) from exc

    vocals = sources[vocal_index].to("cpu")
    vocals_path = audio_path.with_suffix(".vocals.wav")
    torchaudio.save(str(vocals_path), vocals, sample_rate)
    return vocals_path

