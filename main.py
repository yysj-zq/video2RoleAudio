from __future__ import annotations

import argparse
from pathlib import Path

from src.config import Config
from src.pipeline import VideoToSpeakerAudioPipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="从视频中提取人声、进行说话人分离并导出每个说话人的独立音频文件。",
    )
    parser.add_argument("video", type=str, help="输入视频路径（如 MP4/MOV/AVI/MKV 等）")
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default="config.yaml",
        help="配置文件路径（默认：config.yaml）",
    )
    args = parser.parse_args()

    cfg = Config.load(args.config)
    pipeline = VideoToSpeakerAudioPipeline(cfg)

    result = pipeline.process(Path(args.video))

    print("处理完成。关键信息如下：")
    print(f"- 作业 ID: {result.get('job_id')}")
    print(f"- 原始视频: {result.get('video_path')}")
    print(f"- 提取音频: {result.get('extracted_audio')}")
    print(f"- 人声音频: {result.get('vocal_audio')}")
    print(f"- 结果 JSON: {result.get('json_path')}")
    assembly = result.get("assembly") or {}
    speaker_indices = assembly.get("speaker_indices") or {}
    speaker_files = assembly.get("speaker_files") or {}
    print(f"- 识别出说话人数量: {len(speaker_indices)}")
    for spk_id, idx in sorted(speaker_indices.items(), key=lambda kv: kv[1]):
        path = speaker_files.get(spk_id, "?")
        print(f"  · 说话人 #{idx} ({spk_id}): {path}")


if __name__ == "__main__":
    main()

