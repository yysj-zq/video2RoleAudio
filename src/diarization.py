from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import torch

from pyannote.audio import Pipeline
from pyannote.audio.pipelines.utils.hook import ProgressHook

from .config import Config
from .utils import resolve_device


@dataclass
class SpeakerSegment:
    speaker: str
    start: float
    end: float


@dataclass
class DiarizationResult:
    audio_path: Path
    segments_by_speaker: Dict[str, List[SpeakerSegment]]


class DiarizationError(RuntimeError):
    pass


_PIPELINE_CACHE: Optional[Pipeline] = None
_PIPELINE_MODEL_NAME: Optional[str] = None


def _load_pyannote_pipeline(cfg: Config) -> Pipeline:
    global _PIPELINE_CACHE, _PIPELINE_MODEL_NAME

    if _PIPELINE_CACHE is not None and _PIPELINE_MODEL_NAME == cfg.diarization_model:
        return _PIPELINE_CACHE

    token_env = cfg.diarization_env_var
    token = os.environ.get(token_env)
    if not token:
        raise DiarizationError(
            f"Hugging Face access token not found in environment variable '{token_env}'. "
            "Please create a token on Hugging Face and export it before running."
        )

    pipeline = Pipeline.from_pretrained(
        cfg.diarization_model,
        token=token,
    )
    assert pipeline is not None, "Pipeline should be initialized"

    device_type = resolve_device(cfg.diarization_device)
    pipeline.to(torch.device(device_type))

    _PIPELINE_CACHE = pipeline
    _PIPELINE_MODEL_NAME = cfg.diarization_model

    return pipeline


def run_diarization(
    audio_path: str | Path,
    cfg: Config,
    use_progress_hook: bool = False,
) -> DiarizationResult:
    """
    使用 pyannote.audio 对音频进行说话人分离。
    """
    audio_path = Path(audio_path).resolve()
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found for diarization: {audio_path}")

    pipeline = _load_pyannote_pipeline(cfg)

    if use_progress_hook:
        # 使用 pyannote 自带的 ProgressHook 在控制台输出更细粒度的进度条
        with ProgressHook() as hook:
            diarization = pipeline(
                str(audio_path),
                num_speakers=cfg.diarization_num_speakers,
                min_speakers=cfg.diarization_min_speakers,
                max_speakers=cfg.diarization_max_speakers,
                hook=hook,
            )
    else:
        diarization = pipeline(
            str(audio_path),
            num_speakers=cfg.diarization_num_speakers,
            min_speakers=cfg.diarization_min_speakers,
            max_speakers=cfg.diarization_max_speakers,
        )

    segments_by_speaker: Dict[str, List[SpeakerSegment]] = {}

    # diarization 是 pyannote.core.Annotation
    for turn, speaker in diarization.speaker_diarization:
        seg = SpeakerSegment(
            speaker=str(speaker),
            start=float(turn.start),
            end=float(turn.end),
        )
        segments_by_speaker.setdefault(seg.speaker, []).append(seg)

    # 按时间排序每个说话人的片段
    for spk_segments in segments_by_speaker.values():
        spk_segments.sort(key=lambda s: s.start)

    return DiarizationResult(audio_path=audio_path, segments_by_speaker=segments_by_speaker)

