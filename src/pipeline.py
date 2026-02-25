from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .assembly import assemble_speakers
from .config import Config
from .diarization import run_diarization
from .separation import separate_vocals_with_demucs
from .utils import ensure_dir
from .video_utils import extract_audio_with_ffmpeg


class PipelineError(RuntimeError):
    pass


class VideoToSpeakerAudioPipeline:
    """
    从视频到按说话人分离音频文件的完整处理管线。
    """

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        ensure_dir(self.cfg.work_dir)
        ensure_dir(self.cfg.output_dir)
        ensure_dir(self.cfg.models_dir)

    def process(
        self,
        video_path: str | Path,
        job_id: str | None = None,
        progress_callback: Optional[Callable[[str, float, Optional[Dict[str, Any]]], None]] = None,
    ) -> Dict[str, Any]:
        """
        执行完整处理：
        1. 从视频中提取音频
        2. 去除背景音 / 保留人声
        3. 说话人分离
        4. 为每个说话人生成独立音频文件
        5. 输出 JSON 标注文件
        """
        video_path = Path(video_path).resolve()
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        def _report(stage: str, percent: float, payload: Optional[Dict[str, Any]] = None) -> None:
            if progress_callback is None:
                return
            clamped = max(0.0, min(1.0, float(percent)))
            progress_callback(stage, clamped, payload or None)

        # 为本次任务创建独立工作目录
        job_id = job_id or uuid.uuid4().hex[:8]
        job_work_dir = ensure_dir(self.cfg.work_dir / f"job_{job_id}")
        job_output_dir = ensure_dir(self.cfg.output_dir / f"job_{job_id}")

        _report(
            stage="init",
            percent=0.0,
            payload={
                "job_id": job_id,
                "video_path": str(video_path),
            },
        )

        # 1. 提取音频（用较高采样率便于分离，后面再重采样）
        extracted_wav = job_work_dir / f"{video_path.stem}_extracted.wav"
        # Demucs 默认在 44.1kHz 上训练
        extract_sample_rate = 44100
        extract_audio_with_ffmpeg(
            video_path=video_path,
            output_wav=extracted_wav,
            sample_rate=extract_sample_rate,
            mono=False,
        )

        _report(
            stage="extract_audio",
            percent=0.25,
            payload={
                "extracted_audio": str(extracted_wav),
                "sample_rate": extract_sample_rate,
            },
        )

        # 2. 背景音去除 / 人声分离
        if self.cfg.separation_enabled and self.cfg.separation_backend.lower() == "demucs":
            vocal_wav = separate_vocals_with_demucs(
                audio_path=extracted_wav,
                cfg=self.cfg,
            )
        else:
            # 如果未启用分离，则直接使用提取的音频
            vocal_wav = extracted_wav

        _report(
            stage="separation" if self.cfg.separation_enabled else "no_separation",
            percent=0.5,
            payload={
                "vocal_audio": str(vocal_wav),
                "separation_enabled": bool(self.cfg.separation_enabled),
                "backend": self.cfg.separation_backend,
            },
        )

        # 3. 说话人分离（直接在 vocal_wav 上运行，pyannote 会自动处理采样率）
        diarization_result = run_diarization(
            audio_path=vocal_wav,
            cfg=self.cfg,
            use_progress_hook=True,
        )

        _report(
            stage="diarization",
            percent=0.75,
            payload={
                "speakers_detected": len(diarization_result.segments_by_speaker),
            },
        )

        # 4. 生成每个说话人的音频文件
        assembly_info = assemble_speakers(
            diarization_result=diarization_result,
            cfg=self.cfg,
            output_dir=job_output_dir,
        )

        _report(
            stage="assembly",
            percent=0.9,
            payload={
                "speakers_count": len(assembly_info.get("speaker_indices", {})),
            },
        )

        # 5. 保存 JSON 标注文件
        json_path = job_output_dir / f"{video_path.stem}_diarization.json"
        output_payload: Dict[str, Any] = {
            "job_id": job_id,
            "video_path": str(video_path),
            "extracted_audio": str(extracted_wav),
            "vocal_audio": str(vocal_wav),
            "assembly": assembly_info,
        }
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(output_payload, f, ensure_ascii=False, indent=2)

        output_payload["json_path"] = str(json_path)

        _report(
            stage="finished",
            percent=1.0,
            payload={
                "json_path": str(json_path),
            },
        )
        return output_payload

