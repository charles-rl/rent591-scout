"""Hard-filter edge cases not exercised by the hybrid pipeline payloads:
price band boundaries (inclusive) and the ENFORCE_HARD_FILTERS env bypass."""

import os
import subprocess
import sys
from pathlib import Path

from src import ingestion


def _listing(**over):
    base = {
        "price": 12000,
        "area": 8.0,
        "kind_name": "分租套房",
        "title": "ok listing",
        "description": "",
        "tags": [],
        "gender": "",
    }
    base.update(over)
    return base


def test_price_band_bounds_inclusive():
    assert ingestion.passes_hard_filters(_listing(price=ingestion.HARD_PRICE_MIN))[0]
    assert ingestion.passes_hard_filters(_listing(price=ingestion.HARD_PRICE_MAX))[0]


def test_price_above_max_drops():
    keep, reasons = ingestion.passes_hard_filters(_listing(price=ingestion.HARD_PRICE_MAX + 1))
    assert not keep
    assert any("outside" in r for r in reasons)


def test_price_none_or_zero_drops():
    assert not ingestion.passes_hard_filters(_listing(price=None))[0]
    assert not ingestion.passes_hard_filters(_listing(price=0))[0]


def test_enforce_hard_filters_env_bypass(monkeypatch):
    monkeypatch.setenv("ENFORCE_HARD_FILTERS", "0")
    keep, reasons = ingestion.passes_hard_filters(
        _listing(price=99999, kind_name="整層住家", gender="限女生")
    )
    assert keep and reasons == []


def test_filter_bypass_defaults_on(monkeypatch):
    monkeypatch.delenv("ENFORCE_HARD_FILTERS", raising=False)
    assert not ingestion.passes_hard_filters(_listing(price=99999))[0]


def test_price_band_and_kind_defaults_under_clean_env():
    """ingestion reads HARD_PRICE_MIN/MAX at IMPORT time, so the in-process
    constants above only prove the CURRENT env's values. Pin the shipped
    defaults in a subprocess whose environment cannot leak test/CI settings in
    (same pattern as test_scoring.test_relay_import_graph_is_lightweight)."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("HARD_PRICE_MIN", "HARD_PRICE_MAX", "X591_KIND", "X591_KINDS")
    }
    code = (
        "from src import ingestion\n"
        "assert ingestion.HARD_PRICE_MIN == 11000, ingestion.HARD_PRICE_MIN\n"
        "assert ingestion.HARD_PRICE_MAX == 18000, ingestion.HARD_PRICE_MAX\n"
        "assert set(ingestion.ACCEPTED_KIND_NAMES) == {'獨立套房', '分租套房'}\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(__file__).resolve().parents[1],
        env=env,
    )
    assert r.returncode == 0, r.stderr
