#!/usr/bin/env python3
"""Build a Cloudflare Pages manual-upload bundle for the rent591 viewer.

Read-only against the repo: reads viewer/{listings.json,index.html,app.js,styles.css}
and the .webp files they reference; writes ONLY under OUT_ROOT (data/pages-stage/, gitignored).

Bundle layout (upload root = stage dir, so `/data/images/...` and the relative
asset refs in index.html/app.js resolve as-is):

    stage-YYYYMMDD/
      index.html  app.js  styles.css  listings.json   <- active listings only, no db_path
      data/images/<listing_id>/NN.webp               <- only files referenced by those records

Usage:  .venv/bin/python scripts/build_pages_bundle.py [YYYYMMDD]   (date defaults to today UTC)
Daily flow: re-run scripts/export_viewer.py in the repo first, then this script.
"""

from __future__ import annotations

import json
import shutil
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT_ROOT = REPO / "data" / "pages-stage"
ASSETS = ("index.html", "app.js", "styles.css")
CF_MAX_FILE = 25 * 2**20  # Cloudflare Pages per-file cap
CF_FILE_BUDGET = 20_000  # per-deployment file limit (target <= 19,500 incl. slack)


def main() -> int:
    stamp = sys.argv[1] if len(sys.argv) > 1 else datetime.now(UTC).date().strftime("%Y%m%d")
    stage = OUT_ROOT / f"stage-{stamp}"
    zip_path = OUT_ROOT / f"rent591-viewer-{stamp}.zip"

    # 1. Load export, filter to active listings, strip local db_path.
    src_json = REPO / "viewer" / "listings.json"
    try:
        payload = json.loads(src_json.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"ERROR: cannot read {src_json}: {exc} — run scripts/export_viewer.py first")
        return 1
    payload.pop("db_path", None)
    total_before = len(payload["listings"])
    records = [r for r in payload["listings"] if r.get("active")]
    payload["listings"] = records
    payload["count"] = len(records)
    n_dup = sum(1 for r in records if r.get("duplicate"))
    print(
        f"source listings.json: {total_before} records -> kept active={len(records)}"
        f" (duplicates kept={n_dup}), db_path stripped"
    )

    # 2. Fresh staging dir + assets at upload root.
    if stage.exists():
        try:
            shutil.rmtree(stage)
        except OSError as exc:
            print(f"ERROR: cannot clear {stage}: {exc}")
            return 1
    stage.mkdir(parents=True)
    for name in ASSETS:
        shutil.copy2(REPO / "viewer" / name, stage / name)
    (stage / "listings.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    # 3. Copy only the .webp files referenced by the filtered records.
    srcs = sorted({im["src"].lstrip("/") for r in records for im in (r.get("images") or []) if im.get("src")})
    missing = [s for s in srcs if not (REPO / s).is_file()]
    if missing:
        print(f"WARNING: {len(missing)} referenced srcs missing on disk (first: {missing[0]})")
    copied = 0
    for rel in srcs:
        src = REPO / rel
        if not src.is_file():
            continue
        dst = stage / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1
    print(f"images copied: {copied}/{len(srcs)} referenced")

    # 4. Verify: every src in the WRITTEN json exists under the stage.
    try:
        written = json.loads((stage / "listings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"ERROR: cannot re-read staged listings.json: {exc}")
        return 1
    broken = 0
    for r in written["listings"]:
        for im in r.get("images") or []:
            if not (stage / im["src"].lstrip("/")).is_file():
                broken += 1
    no_img = sum(1 for r in written["listings"] if not (r.get("images") or []))

    # 5. Zip (contents at zip root, so unzip/extract yields the site root).
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(stage).as_posix())

    # 6. Stats + limit checks.
    files = [p for p in stage.rglob("*") if p.is_file()]
    sizes = [p.stat().st_size for p in files]
    biggest = max(files, key=lambda p: p.stat().st_size)
    total = sum(sizes)
    zip_size = zip_path.stat().st_size
    ok_files = len(files) <= CF_FILE_BUDGET
    ok_size = max(sizes) < CF_MAX_FILE
    print()
    print(f"stage      : {stage}")
    print(f"zip        : {zip_path} ({zip_size / 2**20:.1f} MiB)")
    print(f"files      : {len(files)}  (budget {CF_FILE_BUDGET}: {'OK' if ok_files else 'OVER'})")
    print(f"total size : {total / 2**20:.1f} MiB")
    print(
        f"max file   : {biggest.stat().st_size / 2**20:.2f} MiB  {biggest.relative_to(stage)}"
        f"  (<25 MiB: {'OK' if ok_size else 'OVER'})"
    )
    print(f"listings   : {written['count']} active (dups kept={n_dup}), no-image={no_img}")
    print(f"broken refs: {broken}  (must be 0)")
    print(f"json size  : {(stage / 'listings.json').stat().st_size / 2**20:.2f} MiB")
    return 0 if (broken == 0 and ok_files and ok_size and not missing) else 1


if __name__ == "__main__":
    raise SystemExit(main())
