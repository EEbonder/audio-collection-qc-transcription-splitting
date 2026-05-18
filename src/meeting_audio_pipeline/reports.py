from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any


def write_report_bundle(output_dir: str | Path, rows: list[dict[str, Any]], stem: str) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{stem}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = sorted({key for row in rows for key in row.keys()})
    with (output / f"{stem}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    table_rows = "\n".join(
        "<tr>" + "".join(f"<td>{html.escape(str(row.get(field, '')))}</td>" for field in fields) + "</tr>"
        for row in rows
    )
    (output / f"{stem}.html").write_text(
        "<!doctype html><meta charset='utf-8'>"
        f"<title>{html.escape(stem)}</title>"
        "<style>body{font-family:Segoe UI,Arial,sans-serif;margin:24px}"
        "table{border-collapse:collapse;width:100%;font-size:13px}"
        "td,th{border:1px solid #ddd;padding:6px;vertical-align:top}"
        "th{background:#f4f4f4;text-align:left}</style>"
        f"<h1>{html.escape(stem)}</h1><table><thead><tr>"
        + "".join(f"<th>{html.escape(field)}</th>" for field in fields)
        + f"</tr></thead><tbody>{table_rows}</tbody></table>",
        encoding="utf-8",
    )

