#!/usr/bin/env python3
"""Backfill DINOv3 embeddings for listings whose embed pass failed (CUDA OOM).

Ad-hoc helper (uncommitted). For each listing passed on the command line:
re-embed its stored WebP photos from disk (data/images/<lid>/), write the
per-image listing_images.dino_embedding blobs, fill listings.dino_embedding
(aggregate) only when it is NULL, and re-run the dedup match against the
active-listing baseline exactly like main.finalize_listing (auto-marking
is_duplicate=1 on a >=0.95 group similarity). Safe to re-run: rows that
already have an embedding are left untouched.

--all-missing selects every listing with at least one unembedded on-disk
photo (instead of explicit ids); --no-dedup skips the dedup re-match and
only fills embeddings (baseline-coverage backfill, no status changes).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

from src import database, deduplication

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("backfill_embeddings")

DEDUP_THRESHOLD = float(os.environ.get("DEDUP_THRESHOLD", "0.95"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("listing_ids", nargs="*", help="explicit listing ids (omit with --all-missing)")
    ap.add_argument("--all-missing", action="store_true", help="select all listings with unembedded photos")
    ap.add_argument("--no-dedup", action="store_true", help="embed only; skip the dedup re-match")
    args = ap.parse_args()
    if bool(args.listing_ids) == args.all_missing:
        ap.error("pass either listing ids or --all-missing, not both/neither")

    conn = database.connect()
    try:
        if args.all_missing:
            ids = [
                r["listing_id"]
                for r in conn.execute(
                    "SELECT DISTINCT listing_id FROM listing_images "
                    "WHERE image_path IS NOT NULL AND dino_embedding IS NULL"
                ).fetchall()
            ]
        else:
            ids = args.listing_ids
        logger.info("backfill target: %d listings", len(ids))
        updated: dict[str, dict] = {}
        total_imgs = 0
        for n_done, lid in enumerate(ids, 1):
            rows = [
                r
                for r in conn.execute(
                    "SELECT ordinal, image_url, image_path FROM listing_images "
                    "WHERE listing_id=? AND image_path IS NOT NULL AND dino_embedding IS NULL "
                    "ORDER BY ordinal",
                    (lid,),
                ).fetchall()
                if r["image_path"] and Path(r["image_path"]).is_file()
            ]
            if not rows:
                logger.warning("%s: no embeddable rows (files missing or already embedded), skipped", lid)
                continue
            vecs = deduplication.embed_paths_batch([r["image_path"] for r in rows])
            ok = 0
            for r, v in zip(rows, vecs):
                if v is None:
                    continue
                conn.execute(
                    "UPDATE listing_images SET dino_embedding=? WHERE listing_id=? AND ordinal=?",
                    (np.asarray(v, dtype=np.float32).tobytes(), lid, r["ordinal"]),
                )
                ok += 1
            if ok == 0:
                logger.error("%s: all embeds failed", lid)
                continue
            agg_null = conn.execute(
                "SELECT dino_embedding IS NULL FROM listings WHERE listing_id=?", (lid,)
            ).fetchone()[0]
            if agg_null:
                # Aggregate over ALL stored vectors (pre-existing + newly embedded).
                all_vecs = [
                    np.frombuffer(b, dtype=np.float32)
                    for (b,) in conn.execute(
                        "SELECT dino_embedding FROM listing_images "
                        "WHERE listing_id=? AND dino_embedding IS NOT NULL",
                        (lid,),
                    )
                ]
                agg = deduplication.aggregate_embedding(all_vecs)
                if agg is not None:
                    conn.execute("UPDATE listings SET dino_embedding=? WHERE listing_id=?", (agg, lid))
            updated[lid] = {"images": ok, "agg_filled": bool(agg_null)}
            total_imgs += ok
            if n_done % 25 == 0:
                conn.commit()  # keep the WAL small over a long run
            if n_done % 50 == 0 or n_done == len(ids):
                logger.info("progress: %d/%d listings, %d images embedded", n_done, len(ids), total_imgs)

        conn.commit()

        if args.no_dedup:
            logger.info("done (--no-dedup): %d listings, %d images embedded", len(updated), total_imgs)
            return 0

        # Dedup re-match with the now-complete baseline (same rule as finalize_listing).
        baseline = {}
        for other in conn.execute("SELECT listing_id FROM listings WHERE is_active=1").fetchall():
            baseline[other["listing_id"]] = [
                np.frombuffer(b, dtype=np.float32)
                for (b,) in conn.execute(
                    "SELECT dino_embedding FROM listing_images WHERE listing_id=? AND dino_embedding IS NOT NULL",
                    (other["listing_id"],),
                )
            ]
        for lid, info in updated.items():
            own = [
                np.frombuffer(b, dtype=np.float32)
                for (b,) in conn.execute(
                    "SELECT dino_embedding FROM listing_images WHERE listing_id=? AND dino_embedding IS NOT NULL",
                    (lid,),
                )
            ]
            other_baseline = {k: v for k, v in baseline.items() if k != lid and v}
            dup, matched = deduplication.find_duplicate(own, other_baseline, DEDUP_THRESHOLD)
            info["dup"] = dup
            info["matched"] = matched
            if dup and matched:
                conn.execute("UPDATE listings SET is_duplicate=1 WHERE listing_id=?", (lid,))
                logger.warning("%s: duplicate of %s -> is_duplicate=1", lid, matched)
        conn.commit()
        logger.info(
            "done: %d listings updated (%d images), %d aggregates recomputed, %d marked duplicate",
            len(updated),
            total_imgs,
            sum(1 for i in updated.values() if i["agg_filled"]),
            sum(1 for i in updated.values() if i.get("dup")),
        )
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
