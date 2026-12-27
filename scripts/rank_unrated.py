#!/usr/bin/env python3
"""Availability refresh + XGBoost ranking of unrated listings.

Phase 1: live-probe every active listing URL — rated or not, because a delisted
row pollutes the viewer's "Active only" view either way; positive delisting
evidence (404/410 or DOM markers) marks it is_active=0 in the DB. Transport
errors fail open (listing stays active, listed as unverified). A WAF abort guard
(RANK_WAF_ABORT_THRESHOLD consecutive 403s, default 5) short-circuits the
remaining probes as skipped so a mid-sweep block cannot hammer the egress IP.
Probes go
direct when PROXY_URL is empty (this host reaches 591 directly — same
convention as scripts/run_incoming.sh) or through the PC devtunnel proxy when
PROXY_URL is set. Skipped entirely when --no-probe is passed or the egress
probe fails (stored is_active flags are trusted as-is).

Phase 2: re-score all unrated listings with the current XGBoost head
(scoring.score_all_unrated) and print top/middle/bottom N of what's available.

Usage:
    .venv/bin/python scripts/rank_unrated.py             # probe + score + report
    .venv/bin/python scripts/rank_unrated.py --no-probe  # skip liveness check (offline PC ok)
    .venv/bin/python scripts/rank_unrated.py --retrain   # retrain the head first
                                                         # (after new ratings below threshold
                                                         # or a FEATURE_NAMES width change)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import requests
import urllib3
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# devtunnel MITMs TLS with a self-signed CA (verify=False is intentional);
# silence the per-request InsecureRequestWarning noise.
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

from src import database, scoring
from src.utils.health_check import DELISTED_MARKERS, mark_listing_inactive
from src.utils.proxy_check import is_proxy_available, network_available

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("rank_unrated")

# Empty (the run_incoming.sh default) -> direct egress: this host reaches 591
# without the PC devtunnel. Set PROXY_URL=http://127.0.0.1:8999 for hybrid mode.
PROXY_URL = os.environ.get("PROXY_URL", "")
VERIFY_SSL = os.environ.get("PROXY_SSL_VERIFY", "0").lower() in ("1", "true", "yes")
WORKERS = int(os.environ.get("RANK_PROBE_WORKERS", "8"))
PROBE_TIMEOUT = int(os.environ.get("RANK_PROBE_TIMEOUT", "25"))
# Per-probe sleep (seconds) inside each worker. The 2427-URL burst at default
# settings (~40 req/s) tripped 591's WAF into an IP-level 403 block; gentle
# re-probes should set e.g. RANK_PROBE_WORKERS=2 RANK_PROBE_DELAY=2 (~1 req/s).
PROBE_DELAY = float(os.environ.get("RANK_PROBE_DELAY", "0"))
# WAF abort guard: 591 answers a blocked egress IP with 403 for EVERY URL. If
# the sweep itself trips the WAF, sending the remaining ~1400 probes would only
# hammer the blocked IP; after WAF_ABORT_THRESHOLD consecutive 403s later
# probes short-circuit to "skipped" (no request sent, listing stays active).
WAF_ABORT_THRESHOLD = int(os.environ.get("RANK_WAF_ABORT_THRESHOLD", "5"))
_waf_lock = threading.Lock()
_waf_state = {"consecutive_403": 0}
_waf_abort = threading.Event()


def _session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/126.0 Safari/537.36"
            ),
            "Accept-Language": "zh-TW,zh;q=0.9",
            # img*.591.com.tw hotlink rules expect a site referer even for page GETs.
            "Referer": "https://rent.591.com.tw/",
        }
    )
    if PROXY_URL:
        session.proxies.update({"http": PROXY_URL, "https": PROXY_URL})
        # devtunnel MITMs TLS with a self-signed CA (verify=False is intentional)
        session.verify = VERIFY_SSL
    else:
        session.verify = True  # direct egress: 591 serves a real certificate
    session.mount(
        "https://",
        HTTPAdapter(
            max_retries=Retry(
                total=2,
                connect=2,
                read=2,
                status=2,
                backoff_factor=0.5,
                status_forcelist=(429, 500, 502, 503, 504),
                allowed_methods=frozenset({"GET"}),
            )
        ),
    )
    return session


def refresh_availability(conn) -> dict:
    """Probe every active listing; mark positive delisting evidence inactive.

    Covers rated listings too: a row 591 has pulled down is dead for the viewer
    whether or not the user rated it. The relay only pushes payloads for listings
    it FINDS, so delisted ones never reappear to self-correct — this probe is the
    only retirement path.
    """
    rows = conn.execute("SELECT listing_id, url FROM listings WHERE is_active=1").fetchall()
    if not rows:
        logger.info("availability: nothing to probe")
        return {"probed": 0, "alive": 0, "delisted": [], "unverified": [], "skipped": 0}

    session = _session()

    def probe(row) -> tuple[str, str]:
        if _waf_abort.is_set():
            return row["listing_id"], "skipped:waf_abort"
        url = (row["url"] or "").strip()
        if not url:
            return row["listing_id"], "no_url"
        for attempt in range(3):
            try:
                resp = session.get(url, timeout=PROBE_TIMEOUT)
            except requests.RequestException as e:
                if attempt == 2:
                    return row["listing_id"], f"error:{type(e).__name__}"
                time.sleep(1.5 * (attempt + 1))
                continue
            if PROBE_DELAY > 0:
                time.sleep(PROBE_DELAY)
            if resp.status_code in (404, 410):
                return row["listing_id"], "dead_status"
            # 591's WAF answers blocked IPs with 403 for EVERY URL — alive or
            # dead. Never read that as liveness evidence (fail-open would turn a
            # whole mid-sweep block into false "alive" verdicts); leave unverified.
            if resp.status_code == 403:
                with _waf_lock:
                    _waf_state["consecutive_403"] += 1
                    trip = _waf_state["consecutive_403"] >= WAF_ABORT_THRESHOLD
                    if trip:
                        _waf_abort.set()
                if trip:
                    logger.error(
                        "WAF abort guard tripped after %d consecutive 403s -> remaining probes skipped",
                        _waf_state["consecutive_403"],
                    )
                return row["listing_id"], "error:403_waf_blocked"
            with _waf_lock:
                _waf_state["consecutive_403"] = 0
            content = resp.content
            body = content.decode("utf-8", "ignore") if isinstance(content, (bytes, bytearray)) else ""
            if any(m in body for m in DELISTED_MARKERS):
                return row["listing_id"], "delisted_marker"
            if resp.status_code >= 400:
                return row["listing_id"], f"error:http_{resp.status_code}"
            return row["listing_id"], "alive"
        # Unreachable: attempt 2 returns on error and every other path returns
        # inside the loop — exhaustiveness fallback for the declared return type.
        return row["listing_id"], "error:exhausted"

    stats = {"probed": len(rows), "alive": 0, "delisted": [], "unverified": [], "skipped": 0}
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, (lid, reason) in enumerate(pool.map(probe, rows), 1):
            if reason == "alive":
                stats["alive"] += 1
            elif reason == "skipped:waf_abort":
                stats["skipped"] += 1  # never probed; stays active (fail-open)
            elif str(reason).startswith("error") or reason == "no_url":
                logger.warning("%s liveness unverified (%s) -> left active", lid, reason)
                stats["unverified"].append(lid)
            else:
                mark_listing_inactive(conn, lid)
                stats["delisted"].append(lid)
            if i % 25 == 0 or i == len(rows):
                logger.info("availability: %d/%d probed", i, len(rows))
    if stats["skipped"]:
        logger.error(
            "WAF abort: %d/%d listings never probed, left active; re-run when egress is clean",
            stats["skipped"],
            stats["probed"],
        )
    return stats


def _warn_brief(raw) -> str:
    try:
        items = [str(w)[:60] for w in json.loads(raw or "[]")]
    except (TypeError, ValueError):
        return ""
    return " | ".join(items[:3])


def report(conn, n: int = 5) -> None:
    rows = conn.execute(
        """SELECT listing_id, title, region, section, price, area, floor, kind_name,
                  predicted_score, score_source, is_duplicate, qwen_warnings
           FROM listings
           WHERE is_active=1 AND IFNULL(user_rated,0)!=1 AND predicted_score IS NOT NULL
           ORDER BY predicted_score ASC"""
    ).fetchall()
    unscored = conn.execute(
        "SELECT COUNT(*) FROM listings WHERE is_active=1 AND IFNULL(user_rated,0)!=1"
        " AND predicted_score IS NULL"
    ).fetchone()[0]

    def block(name: str, picked) -> None:
        print(f"\n{name} (of {len(rows)} available unrated)")
        for rank, r in enumerate(picked, 1):
            dup = " [DUP]" if r["is_duplicate"] else ""
            price = f"NT${r['price']:,.0f}" if r["price"] else "NT$?"
            print(f"{rank}. {r['listing_id']}  {r['predicted_score']:.2f} ({r['score_source']}){dup}")
            loc = "/".join(x for x in (r["region"], r["section"]) if x)
            print(
                f"   {loc or 'unknown location'}  {price} / {r['area']}ping @ {r['floor']}  {r['kind_name'] or '?'}"
            )
            print(f"   {(r['title'] or '').strip()[:70]}")
            warn = _warn_brief(r["qwen_warnings"])
            if warn:
                print(f"   warnings: {warn}")

    if not rows:
        print("\nno available unrated listings with a predicted score")
        return
    mid = (len(rows) - 1) // 2
    block("TOP", list(reversed(rows[-n:])))
    block("MIDDLE", rows[max(0, mid - n // 2) : max(0, mid - n // 2) + n])
    block("BOTTOM", rows[:n])
    if unscored:
        print(f"\nnote: {unscored} available unrated listings still have no predicted score")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-probe", action="store_true", help="skip the live availability probe")
    ap.add_argument("--retrain", action="store_true", help="retrain the XGBoost head before scoring")
    ap.add_argument("--n", type=int, default=5, help="listings per top/middle/bottom block (default 5)")
    args = ap.parse_args()

    conn = database.connect()
    try:
        if not args.no_probe:
            # Same branching as main.py Phase 2: PROXY_URL set -> devtunnel bridge;
            # empty -> direct egress probe.
            proxy_mode = bool(PROXY_URL)
            online = is_proxy_available(PROXY_URL) if proxy_mode else network_available()
            mode_name = f"proxy {PROXY_URL}" if proxy_mode else "direct egress"
            if online:
                print(f"{mode_name}: LIVE -> probing availability")
                stats = refresh_availability(conn)
                print(
                    f"\navailability: probed={stats['probed']} alive={stats['alive']}"
                    f" delisted_marked_inactive={len(stats['delisted'])}"
                    f" unverified_left_active={len(stats['unverified'])}"
                    f" skipped_after_waf_abort={stats['skipped']}"
                )
                if stats["delisted"]:
                    print("  delisted: " + ", ".join(sorted(stats["delisted"])))
            else:
                logger.warning(
                    "%s offline -> skipping availability probe, trusting stored is_active", mode_name
                )
        else:
            print("--no-probe: skipping availability check")

        if args.retrain:
            try:
                scoring.train_and_save(conn)
            except RuntimeError as e:
                logger.warning("retrain skipped: %s (scoring with the saved head)", e)
        backfilled = scoring.score_all_unrated(conn)
        print(f"\nxgboost: re-scored {backfilled} unrated listings\n")

        report(conn, args.n)
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
