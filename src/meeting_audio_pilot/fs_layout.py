from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class RunLayout:
    root: Path
    sources: Path
    raw: Path
    audio: Path
    reports: Path
    tmp: Path


def ensure_run_layout(root: Path) -> RunLayout:
    layout = RunLayout(
        root=root,
        sources=root / "sources",
        raw=root / "raw",
        audio=root / "audio",
        reports=root / "reports",
        tmp=root / "tmp",
    )
    for path in (layout.root, layout.sources, layout.raw, layout.audio, layout.reports, layout.tmp):
        path.mkdir(parents=True, exist_ok=True)
    return layout

