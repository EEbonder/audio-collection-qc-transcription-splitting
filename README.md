# Audio Collection, Quality Check, Transcription, and Splitting

This folder is a portable workflow bundle. It contains the scripts and local source packages needed for:

1. `collect.py` - collect/download long audio candidates.
2. `quality_check.py` - quality check long audio and write accepted/rejected manifests.
3. `transcribe.py` - read the accepted manifest and write ASR transcript artifacts.
4. `split.py` - read transcript artifacts and split long audio into audio-text pairs.

`segment.py` remains as a compatibility all-in-one entry point for transcription plus splitting. Prefer `transcribe.py` + `split.py` for a clearer workflow and easier reruns.

## Environment

Use Python 3.11.

```powershell
cd "<path-to-this-folder>"
python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Also make sure `ffmpeg` and `yt-dlp` are available on `PATH`, or set `FFMPEG_PATH` and `YT_DLP_PATH` in `.env`.

## 1. Collection

Initialize a run:

```powershell
python .\collect.py init-run --root .\runs\pilot_20260518
```

Prepare a source manifest from a shortlist:

```powershell
python .\collect.py import-shortlist `
  --input .\shortlists\sources.csv `
  --output .\runs\pilot_20260518\sources\manifest.json
```

Download one batch:

```powershell
python .\collect.py download-manifest `
  --root .\runs\pilot_20260518\download_batch_01 `
  --manifest .\runs\pilot_20260518\sources\manifest.json `
  --jobs 2
```

Consolidate batches into the active run:

```powershell
python .\collect.py consolidate-downloads --root .\runs\pilot_20260518
```

Useful collection outputs:

- `runs/<run>/audio/*.wav`
- `runs/<run>/reports/download_inventory_merged.jsonl`
- `runs/<run>/reports/download_bucket_summary.json`
- `runs/<run>/sources/consolidated_download_manifest.json`

## 2. Quality Check

Dry-run first. This plans samples and writes manifests without calling paid APIs:

```powershell
python .\quality_check.py `
  --audio-dir .\runs\pilot_20260518\audio `
  --output-dir .\runs\pilot_20260518\reports\quality_full `
  --language id-ID
```

Real quality check:

```powershell
python .\quality_check.py `
  --audio-dir .\runs\pilot_20260518\audio `
  --output-dir .\runs\pilot_20260518\reports\quality_full `
  --language id-ID `
  --run
```

Import QC results back into the collection run and export a downstream handoff:

```powershell
python .\quality_check.py `
  --audio-dir .\runs\pilot_20260518\audio `
  --output-dir .\runs\pilot_20260518\reports\quality_full `
  --language id-ID `
  --run-root .\runs\pilot_20260518 `
  --import-to-run `
  --export-handoff
```

Useful quality outputs:

- `reports/quality_full/quality_report.html`
- `reports/quality_full/accepted_manifest.jsonl`
- `reports/quality_curated/accepted.jsonl` after `--import-to-run`
- `handoff/accepted_manifest.jsonl` after `--export-handoff`

## 3. Transcription

Transcribe accepted audio only:

```powershell
python .\transcribe.py `
  --manifest-path .\runs\pilot_20260518\handoff\accepted_manifest.jsonl `
  --output-dir .\runs\pilot_20260518\transcripts `
  --asr-backend standard_tos `
  --bitrate 64k
```

Useful transcription outputs:

- `transcripts/transcription_manifest.csv`
- `transcripts/transcription_manifest.jsonl`
- `transcripts/<language>/<domain>/<source_key>/raw_transcript.json`
- `transcripts/<language>/<domain>/<source_key>/standard_windows.json`
- `transcripts/<language>/<domain>/<source_key>/tos_object.json`

## 4. Splitting

Split from transcription outputs:

```powershell
python .\split.py `
  --transcript-dir .\runs\pilot_20260518\transcripts `
  --output-dir .\runs\pilot_20260518\segments
```

Use `--no-export` when you only want manifests and do not want to export wav segments:

```powershell
python .\split.py `
  --transcript-dir .\runs\pilot_20260518\transcripts `
  --output-dir .\runs\pilot_20260518\segments_check `
  --no-export
```

Useful split outputs:

- `segments/dataset_manifest.csv`
- `segments/dataset_manifest.jsonl`
- `segments/sources_manifest.csv`
- `segments/sources_manifest.jsonl`
- `segments/<language>/<domain>/<source_key>/segments/*.wav`

## 5. Compatibility Entry Point

`segment.py` still works as the old all-in-one transcription plus splitting path:

```powershell
python .\segment.py `
  --manifest-path .\runs\pilot_20260518\handoff\accepted_manifest.jsonl `
  --output-dir .\runs\pilot_20260518\segments `
  --asr-backend standard_tos `
  --bitrate 64k
```

## Handoff Contract

`transcribe.py` expects each accepted row to include:

- `audio_path`
- `language`
- `domain`
- `source_id`
- `quality_status=accepted`

`split.py` expects a transcription manifest with:

- `audio_path`
- `language`
- `domain`
- `source_id`
- `source_key`
- `output_dir`
- `raw_transcript_path`

Traceability fields such as `source_url`, `platform`, `video_id_or_bvid`, `source_audio_sha256`, `quality_report`, and `collection_run_root` are preserved when present.

## Packaging

This folder is intended to be copied or zipped as a unit. Do not include real `.env` secrets in shared archives. The bundle should move with:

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

Historical outputs, downloaded audio, and real `.env` files are run data, not required source code.

## Verification

```powershell
python -m pytest -q
python .\collect.py --help
python .\quality_check.py --help
python .\transcribe.py --help
python .\split.py --help
python .\segment.py --help
```
