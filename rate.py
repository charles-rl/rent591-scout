#!/usr/bin/env python3
"""Rate a listing by ID. Usage: rate.py --id <ID> --score <1-5> [--bathroom <1-5>] [--comment "..."]"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from src import database, dynamic_prompt, scoring

logger = logging.getLogger("rate")


def _validate_rating(value: float, name: str) -> float:
    """Scores live on the 1.0-5.0 probe scale; NaN/Inf/out-of-range poison training.

    argparse's type=float happily accepts 'nan'/'inf', so validate here and exit
    non-zero rather than storing a garbage label.
    """
    if not math.isfinite(value) or not (1.0 <= value <= 5.0):
        logger.error("--%s must be a finite number in [1.0, 5.0], got %r", name, value)
        sys.exit(2)
    return value


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Rate a listing to retrain the scoring head.")
    parser.add_argument("--id", required=True, help="Listing ID")
    parser.add_argument("--score", type=float, required=True, help="Overall Score 1-5")
    parser.add_argument(
        "--bathroom",
        type=float,
        default=None,
        help="Bathroom Score 1-5 (omit to leave the bathroom score untouched)",
    )
    parser.add_argument("--comment", default="", help="Optional rating comment")
    args = parser.parse_args()
    score = _validate_rating(args.score, "score")
    bathroom = None if args.bathroom is None else _validate_rating(args.bathroom, "bathroom")

    conn = database.connect()
    ok = database.rate_listing(conn, args.id, score, bathroom, args.comment)
    if not ok:
        logger.error("Listing %s not found", args.id)
        return 1

    if args.comment:
        dynamic_prompt.update_preferences(conn, args.comment)

    # Retrain the scoring head when enough ratings exist, then rescore the backlog.
    # Strictly PAST the threshold: scoring.predict_score/score_all_unrated use the
    # qwen fallback while `rated <= RATED_THRESHOLD`, so at exactly the threshold a
    # retrain here would log "Retrained head" while scoring still served qwen.
    if database.get_rating_count(conn) > scoring.RATED_THRESHOLD:
        scoring.train_and_save(conn)
        scored = scoring.score_all_unrated(conn)
        logger.info("Retrained head. Rescored %d listings.", scored)

        # Collapse guard: warn when the new head's mean is far from the
        # human-labelled mean (e.g. a degenerate ridge probe flattened scores).
        # Only rows that actually carry a predicted_score count: listings rated
        # before any scoring run have predicted_score NULL (get_scoring_rows
        # excludes user_rated=1), and coercing those to 0.0 would fabricate
        # divergence and fire a spurious "degenerate probe" warning.
        try:
            rows = conn.execute(
                "SELECT user_score, predicted_score FROM listings "
                "WHERE user_rated=1 AND predicted_score IS NOT NULL"
            ).fetchall()
            if len(rows) >= 10:
                from statistics import mean

                hum = mean(r["user_score"] for r in rows)
                pred = mean(r["predicted_score"] for r in rows)
                if abs(hum - pred) > 1.5:
                    logger.warning(
                        "Head mean %.2f deviates >1.5 from human mean %.2f — "
                        "possible degenerate probe; inspect models/ before trusting scores.",
                        pred,
                        hum,
                    )
        except Exception:
            logger.exception("collapse guard failed (non-fatal)")

    conn.close()
    logger.info(
        "Rated listing %s: score=%.1f bathroom=%s",
        args.id,
        score,
        "n/a" if bathroom is None else f"{bathroom:.1f}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
