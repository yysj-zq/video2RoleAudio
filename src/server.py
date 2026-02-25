from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .assembly import assemble_speakers
from .config import Config
from .diarization import DiarizationResult, SpeakerSegment
from .history import list_history, load_history_item
from .logging_utils import setup_logging
from .model_manager import ModelManagerError, load_models_info, preload_model, select_model
from .pipeline import VideoToSpeakerAudioPipeline
from .utils import ensure_dir

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    cfg = Config.load("config.yaml")
    setup_logging(cfg)

    app = FastAPI(
        title="Video Speaker Separation Service",
        description="从视频中提取人声、进行说话人分离并导出每个说话人的独立音频。",
        version="0.1.0",
    )

    uploads_dir = ensure_dir(cfg.work_dir / "uploads")
    pipeline = VideoToSpeakerAudioPipeline(cfg)

    # 持久化在内存中的简单任务状态管理
    jobs: Dict[str, Dict[str, Any]] = {}

    def _update_progress(
        job_id: str,
        stage: str,
        percent: float,
        payload: Dict[str, Any] | None = None,
    ) -> None:
        job = jobs.get(job_id)
        if not job:
            return
        job["progress"] = {
            "stage": stage,
            "percent": max(0.0, min(1.0, float(percent))),
            "payload": payload or {},
        }

    app.mount(
        "/static",
        StaticFiles(directory=str((Path(__file__).resolve().parent.parent / "static")), html=True),
        name="static",
    )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        index_path = Path(__file__).resolve().parent.parent / "templates" / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=500, detail="index.html not found.")
        content = index_path.read_text(encoding="utf-8")
        return HTMLResponse(content)

    def _run_job(job_id: str, file_path: Path) -> None:
        try:
            jobs[job_id]["status"] = "processing"
            jobs[job_id]["progress"] = {
                "stage": "init",
                "percent": 0.0,
                "payload": {"job_id": job_id, "input_file": str(file_path)},
            }

            def _progress_cb(stage: str, percent: float, payload: Dict[str, Any] | None = None) -> None:
                _update_progress(job_id, stage, percent, payload)

            logger.info("开始处理任务 job_id=%s, file=%s", job_id, file_path)
            result = pipeline.process(file_path, job_id=job_id, progress_callback=_progress_cb)
            jobs[job_id]["status"] = "finished"
            jobs[job_id]["result"] = result
            logger.info("任务完成 job_id=%s", job_id)
        except Exception as exc:  # noqa: BLE001
            jobs[job_id]["status"] = "error"
            jobs[job_id]["error"] = str(exc)
            logger.exception("任务失败 job_id=%s, file=%s, error=%s", job_id, file_path, exc)

    @app.get("/api/models")
    async def get_models() -> JSONResponse:
        """
        查询当前模型配置与已预下载模型列表。
        """
        info = load_models_info(cfg)
        return JSONResponse(info)

    @app.post("/api/models/preload")
    async def api_preload_model(payload: Dict[str, Any]) -> JSONResponse:
        """
        预下载指定模型的权重。
        请求体示例：
        {
          "kind": "separation" | "diarization",
          "name": "<模型名称>"
        }
        """
        kind = payload.get("kind")
        name = payload.get("name")
        if kind not in {"separation", "diarization"} or not isinstance(name, str):
            raise HTTPException(status_code=400, detail="无效的请求参数。")

        try:
            logger.info("请求预下载模型 kind=%s, name=%s", kind, name)
            preload_model(cfg, kind, name)  # type: ignore[arg-type]
        except ModelManagerError as exc:
            logger.warning("预下载模型失败（参数错误） kind=%s, name=%s, error=%s", kind, name, exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            logger.exception("预下载模型失败 kind=%s, name=%s, error=%s", kind, name, exc)
            raise HTTPException(status_code=500, detail=f"预下载模型失败: {exc}") from exc

        info = load_models_info(cfg)
        return JSONResponse({"ok": True, "models": info})

    @app.post("/api/models/select")
    async def api_select_model(payload: Dict[str, Any]) -> JSONResponse:
        """
        选择后续任务使用的模型（仅运行时生效，不修改 config.yaml）。
        请求体示例：
        {
          "kind": "separation" | "diarization",
          "name": "<模型名称>"
        }
        """
        kind = payload.get("kind")
        name = payload.get("name")
        if kind not in {"separation", "diarization"} or not isinstance(name, str):
            raise HTTPException(status_code=400, detail="无效的请求参数。")

        try:
            logger.info("请求切换模型 kind=%s, name=%s", kind, name)
            info = select_model(cfg, kind, name)  # type: ignore[arg-type]
        except ModelManagerError as exc:
            logger.warning("切换模型失败（参数错误） kind=%s, name=%s, error=%s", kind, name, exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            logger.exception("更新模型配置失败 kind=%s, name=%s, error=%s", kind, name, exc)
            raise HTTPException(status_code=500, detail=f"更新模型配置失败: {exc}") from exc

        return JSONResponse({"ok": True, "models": info})

    @app.post("/api/process")
    async def process_video(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
    ) -> JSONResponse:
        if not file.filename:
            raise HTTPException(status_code=400, detail="No file uploaded.")

        # 简单的扩展名检查
        suffix = Path(file.filename).suffix.lower()
        if suffix not in {".mp4", ".mov", ".avi", ".mkv", ".wav"}:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type. Please upload common video formats like MP4/MOV/AVI/MKV.",
            )

        job_id = uuid.uuid4().hex[:8]
        save_path = uploads_dir / f"{job_id}_{file.filename}"

        with save_path.open("wb") as f:
            content = await file.read()
            f.write(content)

        jobs[job_id] = {
            "status": "pending",
            "error": None,
            "result": None,
            "input_file": str(save_path),
        }

        background_tasks.add_task(_run_job, job_id, save_path)

        return JSONResponse({"job_id": job_id, "status": "pending"})

    @app.get("/api/history")
    async def api_list_history(limit: int = 20) -> JSONResponse:
        """
        返回任务列表：
        - 已完成的任务来自 outputs/job_*/ 下的 *_diarization.json
        - 正在运行 / 排队中的任务来自内存中的 jobs 字典
        """
        try:
            history_items = list_history(cfg, limit=None)
        except Exception as exc:  # noqa: BLE001
            logger.exception("加载历史记录失败 error=%s", exc)
            raise HTTPException(status_code=500, detail=f"加载历史记录失败: {exc}") from exc

        items_by_id: Dict[str, Dict[str, Any]] = {it["job_id"]: it for it in history_items}

        # 先为已有历史记录补全运行时状态
        results: list[Dict[str, Any]] = []
        for it in history_items:
            jid = it.get("job_id")
            job = jobs.get(str(jid)) if jid is not None else None
            status = (job or {}).get("status") or "finished"
            progress = (job or {}).get("progress")
            if not progress and status == "finished":
                progress = {
                    "stage": "finished",
                    "percent": 1.0,
                    "payload": {},
                }
            it["status"] = status
            it["progress"] = progress
            results.append(it)

        # 再把还没有落盘结果的运行中任务也加入列表
        for jid, job in jobs.items():
            if jid in items_by_id:
                continue
            status = job.get("status", "unknown")
            if status in {"pending", "processing", "error"}:
                results.append(
                    {
                        "job_id": jid,
                        "status": status,
                        "progress": job.get("progress"),
                        "video_path": job.get("input_file"),
                        "created_at": None,
                        "speakers_count": 0,
                        "result": None,
                    }
                )

        # 简单按状态 + 时间排序：运行中优先，其次最近完成的
        def _status_weight(s: str) -> int:
            if s == "processing":
                return 3
            if s == "pending":
                return 2
            if s == "error":
                return 1
            return 0  # finished / 其他

        results.sort(
            key=lambda it: (
                -_status_weight(str(it.get("status") or "")),
                str(it.get("created_at") or ""),
            ),
            reverse=False,
        )

        if limit is not None and limit > 0:
            results = results[:limit]

        return JSONResponse({"items": results})

    @app.get("/api/history/{job_id}")
    async def api_history_detail(job_id: str) -> JSONResponse:
        """
        根据 job_id 返回单条任务信息：
        - 如已完成，返回完整历史记录（包含 result）
        - 如仍在运行，返回当前内存中的状态与进度
        """
        item = load_history_item(cfg, job_id)
        if item is not None:
            return JSONResponse(item)

        job = jobs.get(job_id)
        if job:
            return JSONResponse(
                {
                    "job_id": job_id,
                    "status": job.get("status"),
                    "progress": job.get("progress"),
                    "result": job.get("result"),
                    "error": job.get("error"),
                    "input_file": job.get("input_file"),
                }
            )

        raise HTTPException(status_code=404, detail="History item not found.")

    @app.get("/api/status/{job_id}")
    async def get_status(job_id: str) -> JSONResponse:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        return JSONResponse({"job_id": job_id, **job})

    @app.get("/api/audio/{job_id}")
    async def get_reference_audio(job_id: str) -> FileResponse:
        """
        返回用于前端预览 / 微调的参考音频。
        优先使用 assembly.audio_path，其次 vocal_audio，最后 extracted_audio。
        """
        history_item = load_history_item(cfg, job_id)
        base_result: Dict[str, Any] | None = None
        if history_item and history_item.get("result"):
            base_result = history_item["result"]  # type: ignore[assignment]

        job = jobs.get(job_id)
        if base_result is None and job and job.get("result"):
            base_result = job["result"]  # type: ignore[assignment]

        if base_result is None:
            raise HTTPException(status_code=404, detail="Job not found or result not ready.")

        assembly = base_result.get("assembly") or {}
        path_str = (
            assembly.get("audio_path")
            or base_result.get("vocal_audio")
            or base_result.get("extracted_audio")
        )
        if not path_str:
            raise HTTPException(status_code=404, detail="No reference audio available for this job.")

        audio_path = Path(path_str)
        if not audio_path.exists():
            raise HTTPException(status_code=404, detail="Reference audio file missing on disk.")

        return FileResponse(
            path=str(audio_path),
            media_type="audio/wav",
            filename=audio_path.name,
        )

    @app.get("/api/download/{job_id}/{speaker_index}")
    async def download_speaker(job_id: str, speaker_index: int) -> FileResponse:
        """
        下载指定任务中某个说话人的音频文件。

        优先从内存中的 jobs 字典读取（适用于当前会话内刚完成的任务），
        若不存在则回退到历史记录文件（支持服务重启后从 outputs 目录下载）。
        """
        base_result: Dict[str, Any] | None = None

        job = jobs.get(job_id)
        if job and job.get("status") == "finished" and job.get("result"):
            base_result = job["result"]  # type: ignore[assignment]

        if base_result is None:
            history_item = load_history_item(cfg, job_id)
            if history_item and history_item.get("result"):
                base_result = history_item["result"]  # type: ignore[assignment]

        if base_result is None:
            raise HTTPException(status_code=404, detail="Job not finished or not found.")

        assembly = base_result.get("assembly") or {}
        speaker_indices = assembly.get("speaker_indices") or {}
        speaker_files = assembly.get("speaker_files") or {}

        # 根据 index 查找内部说话人 ID
        target_speaker_id = None
        for spk_id, idx in speaker_indices.items():
            if int(idx) == int(speaker_index):
                target_speaker_id = spk_id
                break

        if not target_speaker_id:
            raise HTTPException(status_code=404, detail="Speaker not found.")

        path_str = speaker_files.get(target_speaker_id)
        if not path_str:
            raise HTTPException(status_code=404, detail="Speaker audio file not found.")

        audio_path = Path(path_str)
        if not audio_path.exists():
            raise HTTPException(status_code=404, detail="Speaker audio file missing on disk.")

        return FileResponse(
            path=str(audio_path),
            media_type="audio/wav",
            filename=audio_path.name,
        )

    @app.post("/api/assembly/{job_id}/edit")
    async def api_edit_assembly(job_id: str, payload: Dict[str, Any]) -> JSONResponse:
        """
        根据前端传入的片段信息重新生成每个说话人的音频文件。

        请求体示例：
        {
          "segments": {
            "SPEAKER_00": [
              {"start": 0.5, "end": 1.2},
              ...
            ],
            "SPEAKER_01": [...]
          },
          "mode": "concatenate" | "timeline",
          "concat_silence": 0.2
        }
        """
        history_item = load_history_item(cfg, job_id)
        if not history_item or not history_item.get("result"):
            raise HTTPException(status_code=404, detail="历史任务不存在或尚未完成，无法编辑。")

        base_result = history_item["result"]
        assembly = base_result.get("assembly") or {}

        audio_path_str = (
            assembly.get("audio_path")
            or base_result.get("vocal_audio")
            or base_result.get("extracted_audio")
        )
        if not audio_path_str:
            raise HTTPException(status_code=404, detail="未找到可用于重新组装的音频路径。")

        audio_path = Path(audio_path_str)
        if not audio_path.exists():
            raise HTTPException(status_code=404, detail="基础音频文件不存在，无法重新组装。")

        segments_payload = payload.get("segments")
        if not isinstance(segments_payload, dict):
            raise HTTPException(status_code=400, detail="无效的片段数据（segments）。")

        segments_by_speaker: Dict[str, List[SpeakerSegment]] = {}
        for spk_id, seg_list in segments_payload.items():
            if not isinstance(seg_list, list):
                continue
            norm_list: List[SpeakerSegment] = []
            for seg in seg_list:
                if not isinstance(seg, dict):
                    continue
                try:
                    start = float(seg.get("start"))
                    end = float(seg.get("end"))
                except (TypeError, ValueError):
                    continue
                if end <= start:
                    continue
                norm_list.append(
                    SpeakerSegment(
                        speaker=str(seg.get("speaker") or spk_id),
                        start=start,
                        end=end,
                    )
                )
            if norm_list:
                segments_by_speaker[str(spk_id)] = norm_list

        if not segments_by_speaker:
            raise HTTPException(status_code=400, detail="未提供任何有效的片段。")

        mode = payload.get("mode")
        concat_silence = payload.get("concat_silence")

        diarization_result = DiarizationResult(
            audio_path=audio_path,
            segments_by_speaker=segments_by_speaker,
        )

        job_dir = ensure_dir(cfg.output_dir / f"job_{job_id}")
        edited_dir = ensure_dir(job_dir / "edited")

        assembly_info = assemble_speakers(
            diarization_result=diarization_result,
            cfg=cfg,
            output_dir=edited_dir,
            mode=mode,
            concat_silence=concat_silence,
        )

        # 将编辑后的结果也写入一个独立的标注文件，便于后续复用
        edited_json_path = job_dir / f"{audio_path.stem}_diarization_edited.json"
        edited_payload: Dict[str, Any] = {
            "job_id": job_id,
            "video_path": base_result.get("video_path"),
            "extracted_audio": base_result.get("extracted_audio"),
            "vocal_audio": base_result.get("vocal_audio"),
            "assembly": assembly_info,
        }
        edited_json_path.write_text(
            json.dumps(edited_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # 同步更新内存中的 jobs 结构，方便后续 /api/download 直接返回编辑后的音频
        jobs[job_id] = {
            "status": "finished",
            "error": None,
            "result": edited_payload,
            "input_file": (jobs.get(job_id) or {}).get("input_file") or base_result.get("video_path"),
            "progress": {
                "stage": "finished",
                "percent": 1.0,
                "payload": {},
            },
        }

        return JSONResponse(
            {
                "job_id": job_id,
                "assembly": assembly_info,
                "json_path": str(edited_json_path),
            }
        )

    return app

