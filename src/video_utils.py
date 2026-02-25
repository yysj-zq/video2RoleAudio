from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional


class VideoProcessingError(RuntimeError):
    pass


def extract_audio_with_ffmpeg(
    video_path: str | Path,
    output_wav: str | Path,
    sample_rate: int = 16000,
    mono: bool = True,
) -> Path:
    """
    使用 ffmpeg 从视频中提取音频为 WAV。

    依赖系统已安装 ffmpeg 可执行程序。
    """
    video_path = Path(video_path).resolve()
    output_wav = Path(output_wav).resolve()

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1" if mono else "2",
        str(output_wav),
    ]

    try:
        completed = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except FileNotFoundError as exc:
        raise VideoProcessingError(
            "ffmpeg executable not found. Please install ffmpeg and ensure it is in PATH."
        ) from exc

    if completed.returncode != 0:
        raise VideoProcessingError(
            f"ffmpeg failed with code {completed.returncode}: {completed.stderr.decode(errors='ignore')}"
        )

    if not output_wav.exists():
        raise VideoProcessingError("Audio extraction failed: output file not created.")

    return output_wav

