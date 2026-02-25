## 视频说话人分离（Video to Role Audio）

从视频中提取音频 → 去除背景音保留人声 → 说话人分离 → 为每个角色生成独立音频文件，并输出时间戳标注（JSON），可用于后续剪辑或语音生成等场景。

### 功能概览

- **输入**：常见视频格式（MP4、AVI、MOV、MKV 等）以及 WAV 音频
- **核心流程**：
  - 提取音频（ffmpeg）
  - 人声/伴奏分离（Demucs）
  - 说话人分离 / 说话人日志（pyannote.audio）
  - 按说话人导出 WAV + JSON 标注
- **输出**：
  - `outputs/job_<id>/speaker_1.wav`、`speaker_2.wav` 等每个说话人的音频
  - `outputs/job_<id>/*_diarization.json` 时间轴标注（说话人、起止时间、文件路径等）

---

## 安装与配置

### 1. 安装依赖

```bash
cd video2RoleAudio
uv sync                  # 根据 pyproject.toml / uv.lock 创建虚拟环境并安装依赖
```

### 2. 配置 Hugging Face Token（用于 pyannote）

在使用 pyannote 说话人分离前，需要：

1. 在 Hugging Face 创建 Access Token：  
   `https://huggingface.co/settings/tokens`
2. 在对应模型页接受条款（至少包含项目中配置的模型，如 `pyannote/speaker-diarization-community-1` 或你在 `config.yaml` 中指定的模型）。
3. 设置环境变量（与 `config.yaml` 中 `diarization.env_var_name` 一致，默认为 `PYANNOTE_TOKEN`）：

```bash
export PYANNOTE_TOKEN="your_hf_token_here"
```

之后可以使用：

```bash
uv run python main.py ...
uv run python app.py ...
```
---

## 配置说明（config.yaml）

主配置文件为项目根目录下的 `config.yaml`，常用字段：

- `paths.work_dir`：中间工作文件目录（提取后的音频等）
- `paths.output_dir`：最终输出目录（每个 job 一个子目录）
- `paths.models_dir`：本地模型缓存目录（可选）
- `audio.target_sample_rate`：目标采样率（默认 16000）
- `separation.enabled`：是否做人声分离（Demucs）
- `separation.backend` / `model_name` / `device`：分离后端、模型名、运行设备
- `diarization.backend` / `pretrained_model` / `device`：说话人分离后端与模型配置
- `diarization.num_speakers`：固定人数或 `null` 自动估计；`min_speakers` / `max_speakers`：估计范围
- `assembly.mode`：`concatenate`（将同一说话人片段首尾拼接）或 `timeline`（只输出标注，不重排时间线）
- `assembly.concat_silence`：拼接模式下，片段之间插入的静音秒数
- `frontend.host` / `frontend.port`：Web 服务监听地址与端口（供 FastAPI / uvicorn 使用）

---

## 使用方式

### 1. 命令行批处理

在项目根目录（包含 `main.py` 的目录）执行：

```bash
uv run python main.py /path/to/your/video.mp4
```

如需指定自定义配置文件：

```bash
uv run python main.py -c config.yaml /path/to/video.mp4
```

处理完成后，结果会写入 `config.yaml` 中配置的 `output_dir` 下的 `job_<id>` 子目录，包括：

- 提取的原始音频：`*_extracted.wav`
- 经过人声分离的音频：`*_vocal.wav`（或直接复用提取音频）
- 每个说话人的音频文件：`speaker_1.wav`、`speaker_2.wav` …
- 标注文件：`*_diarization.json`

### 2. Web 界面（FastAPI + 前端页面）

#### 启动服务

```bash
uv run python app.py
```

服务默认读取 `config.yaml` 中的：

- `frontend.host`（默认为 `0.0.0.0`）
- `frontend.port`（默认为 `8088`）

#### 访问 Web 界面

浏览器访问：

- `http://<host>:<port>/`（默认：`http://0.0.0.0:8088/` 或 `http://localhost:8088/`）

你可以在页面中：

- 上传视频或音频文件
- 查看任务进度（前端轮询 `/api/status/{job_id}`）
- 下载每个说话人的音频文件
- 查看历史记录并基于已有结果做编辑（前端通过 `/api/history`、`/api/assembly/{job_id}/edit` 等接口）

---

## API 简要说明

- `POST /api/models` / `/api/models/preload` / `/api/models/select`：管理及预下载分离和分段模型
- `POST /api/process`：上传文件开始处理，返回 `{ "job_id", "status" }`
- `GET /api/status/{job_id}`：查询任务状态与进度
- `GET /api/history` / `/api/history/{job_id}`：查询历史任务与详情
- `GET /api/audio/{job_id}`：获取预览/参考音频
- `GET /api/download/{job_id}/{speaker_index}`：下载指定说话人的音频（如 `speaker_index=1` 对应第一个说话人）
- `POST /api/assembly/{job_id}/edit`：根据前端提交的片段重新组装并导出新的说话人音频

---