from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import json

from .config import Config


HistoryItem = Dict[str, Any]


@dataclass
class _RawHistoryEntry:
    job_id: str
    json_path: Path
    payload: Dict[str, Any]


def _iter_raw_entries(cfg: Config) -> List[_RawHistoryEntry]:
    """
    扫描 outputs 目录下的 job_* 子目录，
    通过其中的 *_diarization.json 文件构建原始历史条目。
    """
    entries: List[_RawHistoryEntry] = []

    root = cfg.output_dir
    if not root.exists():
        return entries

    for job_dir in sorted(root.iterdir()):
        if not job_dir.is_dir() or not job_dir.name.startswith("job_"):
            continue

        # 优先使用编辑后的标注文件 *_diarization_edited.json，
        # 若不存在则回退到原始的 *_diarization.json。
        edited_files = sorted(job_dir.glob("*_diarization_edited.json"))
        if edited_files:
            json_path = edited_files[0]
        else:
            json_files = sorted(job_dir.glob("*_diarization.json"))
            if not json_files:
                continue
            json_path = json_files[0]

        try:
            data = json.loads(json_path.read_text(encoding="utf-8")) or {}
        except Exception:  # noqa: BLE001
            continue

        job_id = str(data.get("job_id") or job_dir.name.removeprefix("job_"))
        entries.append(_RawHistoryEntry(job_id=job_id, json_path=json_path, payload=data))

    return entries


def list_history(cfg: Config, limit: Optional[int] = None) -> List[HistoryItem]:
    """
    返回按时间倒序排列的历史任务列表。

    仅依赖 outputs/job_*/ 下现有的 *_diarization.json 文件，
    不额外引入数据库或单独索引文件。
    """
    raw_entries = _iter_raw_entries(cfg)

    items: List[HistoryItem] = []
    for entry in raw_entries:
        stat = entry.json_path.stat()
        created_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)

        payload = entry.payload
        assembly = payload.get("assembly") or {}
        speaker_indices = assembly.get("speaker_indices") or {}

        item: HistoryItem = {
            "job_id": entry.job_id,
            "video_path": payload.get("video_path"),
            "extracted_audio": payload.get("extracted_audio"),
            "vocal_audio": payload.get("vocal_audio"),
            "json_path": str(entry.json_path),
            "created_at": created_at.isoformat(),
            "speakers_count": len(speaker_indices),
            "result": payload,
        }
        items.append(item)

    # 按创建时间倒序
    items.sort(key=lambda it: it.get("created_at") or "", reverse=True)

    if limit is not None and limit > 0:
        return items[:limit]
    return items


def load_history_item(cfg: Config, job_id: str) -> Optional[HistoryItem]:
    """
    根据 job_id 加载单条历史记录。
    """
    for entry in _iter_raw_entries(cfg):
        if entry.job_id == job_id:
            # 复用 list_history 中的结构，避免重复逻辑
            assembly = entry.payload.get("assembly") or {}
            speaker_indices = assembly.get("speaker_indices") or {}
            stat = entry.json_path.stat()
            created_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
            return {
                "job_id": entry.job_id,
                "video_path": entry.payload.get("video_path"),
                "extracted_audio": entry.payload.get("extracted_audio"),
                "vocal_audio": entry.payload.get("vocal_audio"),
                "json_path": str(entry.json_path),
                "created_at": created_at.isoformat(),
                "speakers_count": len(speaker_indices),
                "result": entry.payload,
            }
    return None

