# 语音数据采集、质检、转写、分割脚本包

这个文件夹是一个可搬迁的独立工具包，用来完成四段式流程：

1. `collect.py`：采集/下载长音频候选池。
2. `quality_check.py`：对长音频做语言和质量检查，输出 accepted/rejected manifest。
3. `transcribe.py`：只读取 accepted manifest，调用 ASR 生成 `raw_transcript.json` 和 `transcription_manifest`。
4. `split.py`：只读取转写结果，把长音频切成音频文本对，生成 `dataset_manifest`。

`segment.py` 仍然保留，作为“转写 + 分割”的兼容一体化入口。新流程建议优先使用 `transcribe.py` 和 `split.py`，这样转写失败、续跑、重分割会更清晰。

## 1. 环境准备

建议使用 Python 3.11。

```powershell
cd "<本文件夹路径>"
python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

同时需要保证 `ffmpeg` 和 `yt-dlp` 可用。它们可以在系统 `PATH` 中，也可以在 `.env` 里指定：

```env
FFMPEG_PATH=ffmpeg
YT_DLP_PATH=yt-dlp
```

`.env` 支持行尾注释：

```env
DOUBAO_AUTH_MODE=legacy # 使用 DOUBAO_APP_ID + DOUBAO_ACCESS_TOKEN
```

认证方式说明：

- `DOUBAO_AUTH_MODE=legacy`：使用 `DOUBAO_APP_ID` 和 `DOUBAO_ACCESS_TOKEN`。
- `DOUBAO_AUTH_MODE=api_key`：使用 `DOUBAO_API_KEY`。
- `DEEPSEEK_API_KEY`：用于质检阶段的语言判断。
- `TOS_ACCESS_KEY`、`TOS_SECRET_KEY`、`TOS_BUCKET` 等：用于 `transcribe.py` 的 `standard_tos` 转写阶段。

不要把真实 `.env` 打包发给别人。

## 2. 采集阶段

初始化一个 run：

```powershell
python .\collect.py init-run --root .\runs\pilot_20260518
```

把人工整理好的 shortlist 转成标准 source manifest：

```powershell
python .\collect.py import-shortlist `
  --input .\shortlists\sources.csv `
  --output .\runs\pilot_20260518\sources\manifest.json
```

下载一批候选长音频：

```powershell
python .\collect.py download-manifest `
  --root .\runs\pilot_20260518\download_batch_01 `
  --manifest .\runs\pilot_20260518\sources\manifest.json `
  --jobs 2
```

合并多个下载批次：

```powershell
python .\collect.py consolidate-downloads --root .\runs\pilot_20260518
```

采集阶段重点看这些输出：

- `runs/<run>/audio/*.wav`
- `runs/<run>/reports/download_inventory_merged.jsonl`
- `runs/<run>/reports/download_bucket_summary.json`
- `runs/<run>/sources/consolidated_download_manifest.json`

## 3. 质检阶段

先 dry-run。dry-run 只生成抽样计划和报告，不调用云端 API：

```powershell
python .\quality_check.py `
  --audio-dir .\runs\pilot_20260518\audio `
  --output-dir .\runs\pilot_20260518\reports\quality_full `
  --language id-ID
```

真实质检：

```powershell
python .\quality_check.py `
  --audio-dir .\runs\pilot_20260518\audio `
  --output-dir .\runs\pilot_20260518\reports\quality_full `
  --language id-ID `
  --run
```

如果已经有 `quality_report.json/csv`，可以只导入已有质检结果，不重跑质检：

```powershell
python .\quality_check.py import-results `
  --run-root .\runs\pilot_20260518 `
  --quality-dir .\runs\pilot_20260518\reports\quality_full `
  --export-handoff
```

也可以在真实质检后直接导入并导出 handoff：

```powershell
python .\quality_check.py `
  --audio-dir .\runs\pilot_20260518\audio `
  --output-dir .\runs\pilot_20260518\reports\quality_full `
  --language id-ID `
  --run `
  --run-root .\runs\pilot_20260518 `
  --import-to-run `
  --export-handoff
```

质检阶段重点看这些输出：

- `reports/quality_full/quality_report.html`
- `reports/quality_full/accepted_manifest.jsonl`
- `reports/quality_curated/accepted.jsonl`
- `handoff/accepted_manifest.jsonl`

## 4. 转写阶段

只对 handoff 中的 accepted manifest 做转写：

```powershell
python .\transcribe.py `
  --manifest-path .\runs\pilot_20260518\handoff\accepted_manifest.jsonl `
  --output-dir .\runs\pilot_20260518\transcripts `
  --asr-backend standard_tos `
  --bitrate 64k
```

转写阶段重点看这些输出：

- `transcripts/transcription_manifest.csv`
- `transcripts/transcription_manifest.jsonl`
- `transcripts/<language>/<domain>/<source_key>/raw_transcript.json`
- `transcripts/<language>/<domain>/<source_key>/standard_windows.json`
- `transcripts/<language>/<domain>/<source_key>/tos_object.json`

`transcription_manifest.jsonl` 是下一步 `split.py` 的输入索引。

## 5. 分割阶段

读取 `transcribe.py` 的输出进行分割。默认会读取 `<transcript-dir>/transcription_manifest.jsonl`：

```powershell
python .\split.py `
  --transcript-dir .\runs\pilot_20260518\transcripts `
  --output-dir .\runs\pilot_20260518\segments
```

如果只想验证 manifest，不导出 wav 分段，可以加 `--no-export`：

```powershell
python .\split.py `
  --transcript-dir .\runs\pilot_20260518\transcripts `
  --output-dir .\runs\pilot_20260518\segments_check `
  --no-export
```

分割阶段重点看这些输出：

- `segments/dataset_manifest.csv`
- `segments/dataset_manifest.jsonl`
- `segments/sources_manifest.csv`
- `segments/sources_manifest.jsonl`
- `segments/<language>/<domain>/<source_key>/segments/*.wav`

`dataset_manifest.csv/jsonl` 是最终音频文本对总表。

## 6. 兼容一体化入口

旧入口 `segment.py` 仍然可用，它会从 accepted manifest 直接完成转写和分割：

```powershell
python .\segment.py `
  --manifest-path .\runs\pilot_20260518\handoff\accepted_manifest.jsonl `
  --output-dir .\runs\pilot_20260518\segments `
  --asr-backend standard_tos `
  --bitrate 64k
```

需要清晰流水线时，推荐改用 `transcribe.py` + `split.py`。

## 7. 阶段交接契约

`transcribe.py` 期望每一行 accepted manifest 至少包含：

- `audio_path`
- `language`
- `domain`
- `source_id`
- `quality_status=accepted`

`split.py` 期望 `transcription_manifest` 至少包含：

- `audio_path`
- `language`
- `domain`
- `source_id`
- `source_key`
- `output_dir`
- `raw_transcript_path`

如果存在这些字段，转写和分割结果会继续保留追溯信息：

- `source_url`
- `platform`
- `video_id_or_bvid`
- `source_audio_sha256`
- `quality_report`
- `collection_run_root`

最终追溯链路是：

```text
segment_uid
-> segment_audio_path
-> source_audio_path + start_ms + end_ms
-> raw_transcript_path / asr_task_id / tos_object_key
-> source_url / video_id_or_bvid
-> source_audio_sha256
```

## 8. 小样本验证结果

当前已经做过两类真实小样本测试。

### 8.1 采集测试

已用 `collect.py` 从 Bilibili 单源下载并合并：

- source URL: `https://www.bilibili.com/video/BV1DF411e7Zv?p=9`
- 输出目录：`runs/collect_smoke_fixed/`
- 下载合并结果：`selected_count=1`
- 标准化长音频：`runs/collect_smoke_fixed/audio/zh_logistics_smoke_BV1DF411e7Zv_p9_smoke.wav`
- 音频规格：16 kHz、mono WAV
- 音频时长：约 `2520.363` 秒
- 下载总表：`runs/collect_smoke_fixed/reports/download_inventory_merged.jsonl`
- bucket 汇总：`runs/collect_smoke_fixed/reports/download_bucket_summary.json`

### 8.2 质检 + handoff + 转写 + 分割测试

已用 `runs/smoke_test/audio/en_light_manufacturing_smoke.wav` 做过一次真实小样本测试：

- 质检：通过，`accepted_count=1`
- handoff：已生成 `runs/smoke_test/handoff/accepted_manifest.jsonl`
- 转写：已生成 `raw_transcript.json`
- 分割：通过，`segment_count=1`
- 最终总表：`runs/smoke_test/segments/dataset_manifest.csv`

识别出的文本示例：

```text
But since both are in the nature of borrowings, both appear as liabilities.
```

## 9. 打包搬迁

要搬到其他机器或目录，保留这些内容即可：

- `collect.py`
- `quality_check.py`
- `transcribe.py`
- `split.py`
- `segment.py`
- `src/`
- `requirements.txt`
- `.env.example`
- `README.md`
- `README_CN.md`

运行数据如 `runs/`、`outputs/`、真实 `.env` 不属于源码包。需要复现实验结果时可以保留对应 run 目录。

## 10. 验证命令

```powershell
python -m pytest -q
python .\collect.py --help
python .\quality_check.py --help
python .\quality_check.py import-results --help
python .\transcribe.py --help
python .\split.py --help
python .\segment.py --help
```
