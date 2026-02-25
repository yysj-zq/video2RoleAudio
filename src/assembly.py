from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import librosa
import numpy as np
import soundfile as sf

from .config import Config
from .diarization import DiarizationResult, SpeakerSegment


def _load_audio_mono(path: Path, target_sr: int) -> Tuple[np.ndarray, int]:
    y, sr = librosa.load(str(path), sr=target_sr, mono=True)
    return y, sr


def _write_wav(path: Path, data: np.ndarray, sample_rate: int) -> None:
    sf.write(str(path), data, sample_rate)


def assemble_speakers(
    diarization_result: DiarizationResult,
    cfg: Config,
    output_dir: Path,
    mode: Optional[str] = None,
    concat_silence: Optional[float] = None,
) -> Dict[str, Any]:
    """
    根据说话人分离结果，为每位说话人生成独立音频文件。

    返回 JSON 可序列化的描述信息。
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    y, sr = _load_audio_mono(diarization_result.audio_path, cfg.target_sample_rate)
    duration = len(y) / sr if len(y) > 0 else 0.0

    effective_mode = (mode or cfg.assembly_mode).lower()
    effective_concat_silence = (
        max(0.0, float(concat_silence))
        if concat_silence is not None
        else max(0.0, float(cfg.assembly_concat_silence))
    )

    speakers_sorted = sorted(diarization_result.segments_by_speaker.keys())

    speaker_files: Dict[str, str] = {}
    speaker_indices: Dict[str, int] = {}
    segments_dict: Dict[str, List[Dict]] = {}

    base_stem = diarization_result.audio_path.stem

    for idx, spk in enumerate(speakers_sorted, start=1):
        spk_segments = diarization_result.segments_by_speaker[spk]
        speaker_indices[spk] = idx
        segments_dict[spk] = [asdict(seg) for seg in spk_segments]

        if not spk_segments:
            continue

        if effective_mode == "timeline":
            # 保持与原始音频相同的时间线，只填充该说话人的片段
            speaker_wave = np.zeros_like(y)
            for seg in spk_segments:
                start_sample = int(seg.start * sr)
                end_sample = int(seg.end * sr)
                start_sample = max(0, min(start_sample, len(y)))
                end_sample = max(start_sample, min(end_sample, len(y)))
                speaker_wave[start_sample:end_sample] += y[start_sample:end_sample]
            # 简单裁剪到 [-1, 1] 以避免溢出
            speaker_wave = np.clip(speaker_wave, -1.0, 1.0)
        else:
            # 默认：将该说话人的所有片段拼接在一起，中间插入短静音
            parts: List[np.ndarray] = []
            silence = (
                np.zeros(int(effective_concat_silence * sr), dtype=y.dtype)
                if effective_concat_silence > 0
                else None
            )
            for i, seg in enumerate(spk_segments):
                start_sample = int(seg.start * sr)
                end_sample = int(seg.end * sr)
                start_sample = max(0, min(start_sample, len(y)))
                end_sample = max(start_sample, min(end_sample, len(y)))
                parts.append(y[start_sample:end_sample])
                if silence is not None and i < len(spk_segments) - 1:
                    parts.append(silence)
            speaker_wave = np.concatenate(parts, axis=0) if parts else np.zeros(0, dtype=y.dtype)

        out_path = output_dir / f"{base_stem}_speaker_{idx}.wav"
        _write_wav(out_path, speaker_wave, sr)
        speaker_files[spk] = str(out_path)

    return {
        "audio_path": str(diarization_result.audio_path),
        "sample_rate": sr,
        "duration": duration,
        "mode": effective_mode,
        "concat_silence": effective_concat_silence,
        "speaker_indices": speaker_indices,
        "speaker_files": speaker_files,
        "segments": segments_dict,
    }

