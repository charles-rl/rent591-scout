"""Regression tests for the strict bug-fix pass (rate.py label poisoning, bath-probe
cross-fitting/staleness stamps, bathroom-priority VLM selection, active-only dedup
baseline, and the runtime/parsing guards). Offline, temp DBs, hermetic model paths
(the conftest autouse fixture pins MODEL_PATH / dino PROBE_PATH / bath PROBE_PATH)."""

import logging
import sys
import types

import numpy as np
import pytest
import xgboost as xgb

import main
import rate
from src import (
    bathroom_probe,
    database,
    dynamic_prompt,
    ingestion,
    scoring,
    vision_llm,
    visual_preference,
)


def _unit(dim, *idx) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for i in idx:
        v[i] = 1.0
    return v / np.linalg.norm(v)


def _noise(seed, dim) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32) * 0.05
    return (v / np.linalg.norm(v)).astype(np.float32)


_orig_connect = database.connect  # rate.main() closes what connect() returns


# ---------------------------------------------------------------------------
# A1: rate.py / database.py label poisoning + validation
# ---------------------------------------------------------------------------


def test_validate_rating_bounds():
    assert rate._validate_rating(4.0, "score") == 4.0
    assert rate._validate_rating(1.0, "score") == 1.0
    assert rate._validate_rating(5.0, "score") == 5.0
    for bad in (float("nan"), float("inf"), float("-inf"), 0.5, 5.5, -1.0):
        with pytest.raises(SystemExit) as exc:
            rate._validate_rating(bad, "score")
        assert exc.value.code == 2


def _row(db_path, lid):
    """rate.main() closes its connection; re-open for assertions."""
    c = database.connect(db_path)
    try:
        return c.execute(
            "SELECT bathroom_score, user_score FROM listings WHERE listing_id=?", (lid,)
        ).fetchone()
    finally:
        c.close()


def test_rate_cli_bathroom_none_semantics(tmp_path, monkeypatch):
    """Omitting --bathroom must never write a label: first rating -> NULL,
    re-rating without --bathroom preserves the stored score (COALESCE)."""
    db_path = tmp_path / "rate.db"
    conn = database.connect(db_path)
    database.upsert_listing(conn, {"listing_id": "777", "title": "t", "price": 12000})
    conn.close()
    monkeypatch.setattr(database, "connect", lambda *a, **k: _orig_connect(db_path))
    # --comment routes through dynamic_prompt.update_preferences -> consolidate;
    # keep the Ollama call offline regardless of what listens on the endpoint.
    monkeypatch.setattr(vision_llm, "ask_ollama", lambda messages, timeout=0: "")

    monkeypatch.setattr(sys, "argv", ["rate.py", "--id", "777", "--score", "4"])
    rate.main()
    assert _row(db_path, "777")[0] is None, "omitted --bathroom must store NULL, not a fake 3.0"

    monkeypatch.setattr(sys, "argv", ["rate.py", "--id", "777", "--score", "4", "--bathroom", "2"])
    rate.main()
    assert _row(db_path, "777")[0] == 2.0

    # Re-rating WITHOUT --bathroom keeps the prior label (no clobber to NULL/3.0).
    monkeypatch.setattr(sys, "argv", ["rate.py", "--id", "777", "--score", "5", "--comment", "ok"])
    rate.main()
    bath, score = _row(db_path, "777")
    assert bath == 2.0 and score == 5.0


def test_rate_cli_rejects_out_of_range(tmp_path, monkeypatch):
    db_path = tmp_path / "rate2.db"
    conn = database.connect(db_path)
    database.upsert_listing(conn, {"listing_id": "1", "title": "t", "price": 12000})
    conn.close()
    monkeypatch.setattr(database, "connect", lambda *a, **k: _orig_connect(db_path))
    for argv in (
        ["rate.py", "--id", "1", "--score", "nan"],
        ["rate.py", "--id", "1", "--score", "inf"],
        ["rate.py", "--id", "1", "--score", "0.9"],
        ["rate.py", "--id", "1", "--score", "5.1"],
        ["rate.py", "--id", "1", "--score", "4", "--bathroom", "nan"],
        ["rate.py", "--id", "1", "--score", "4", "--bathroom", "6"],
    ):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as exc:
            rate.main()
        assert exc.value.code == 2
    assert _row(db_path, "1")[1] is None, "invalid ratings must never reach the DB"


def _seed_guard_rows(conn, scored: list[tuple[float, float | None]], null_pred: int, target: str) -> None:
    """Seed the collapse guard: `scored` = (user_score, predicted_score) rated
    rows, plus `null_pred` rated rows with predicted_score NULL (rated before
    any scoring run ever wrote one), plus one UNRATED row for rate.main() to rate."""
    i = 0
    for user_score, predicted in scored:
        lid = f"G{i}"
        i += 1
        database.upsert_listing(
            conn, {"listing_id": lid, "title": lid, "price": 12000, "predicted_score": predicted}
        )
        database.rate_listing(conn, lid, user_score)
    for _j in range(null_pred):
        lid = f"G{i}"
        i += 1
        database.upsert_listing(conn, {"listing_id": lid, "title": lid, "price": 12000})
        database.rate_listing(conn, lid, 4.0)
    database.upsert_listing(conn, {"listing_id": target, "title": target, "price": 12000})


def test_rate_collapse_guard_ignores_rated_rows_without_predictions(tmp_path, monkeypatch, caplog):
    """Rows rated before any scoring run carry predicted_score NULL. The old guard
    coerced those to 0.0, so |human - predicted| exploded and fired a SPURIOUS
    'degenerate probe' warning on a perfectly healthy head. The guard must
    compare means over rated rows that actually HAVE predictions."""
    db_path = tmp_path / "guard.db"
    conn = database.connect(db_path)
    _seed_guard_rows(conn, [(4.0, 4.0)] * 12, null_pred=10, target="GUARD")
    conn.close()
    monkeypatch.setattr(database, "connect", lambda *a, **k: _orig_connect(db_path))
    monkeypatch.setattr(scoring, "train_and_save", lambda conn: None)
    monkeypatch.setattr(scoring, "score_all_unrated", lambda conn: 0)
    monkeypatch.setattr(sys, "argv", ["rate.py", "--id", "GUARD", "--score", "4"])
    caplog.set_level(logging.WARNING, logger="rate")
    rate.main()
    assert "degenerate" not in caplog.text, "NULL predictions fabricated divergence: " + caplog.text


def test_rate_collapse_guard_still_fires_on_real_divergence(tmp_path, monkeypatch, caplog):
    """The guard's false-negative direction stays covered: 15 scored rows at
    predicted 1.0 vs human 4.0 diverge by 3.0 > 1.5 and must warn even with 7
    NULL-prediction rated rows present (excluded from the means, not averaged in)."""
    db_path = tmp_path / "guard2.db"
    conn = database.connect(db_path)
    _seed_guard_rows(conn, [(4.0, 1.0)] * 15, null_pred=7, target="GUARD")
    conn.close()
    monkeypatch.setattr(database, "connect", lambda *a, **k: _orig_connect(db_path))
    monkeypatch.setattr(scoring, "train_and_save", lambda conn: None)
    monkeypatch.setattr(scoring, "score_all_unrated", lambda conn: 0)
    monkeypatch.setattr(sys, "argv", ["rate.py", "--id", "GUARD", "--score", "4"])
    caplog.set_level(logging.WARNING, logger="rate")
    rate.main()
    assert "possible degenerate probe" in caplog.text


def test_rate_cli_unknown_listing_returns_1_without_side_effects(tmp_path, monkeypatch):
    """rate.main() on a nonexistent id returns 1 (the UPDATE hit 0 rows) and must
    NOT retrain the head or touch preferences: no model file may appear."""
    db_path = tmp_path / "unknown.db"
    database.connect(db_path).close()
    monkeypatch.setattr(database, "connect", lambda *a, **k: _orig_connect(db_path))

    def forbid(*a, **k):
        raise AssertionError("retrain/preference side effects ran for an unknown listing")

    monkeypatch.setattr(scoring, "train_and_save", forbid)
    monkeypatch.setattr(dynamic_prompt, "update_preferences", forbid)
    monkeypatch.setattr(sys, "argv", ["rate.py", "--id", "no-such-id", "--score", "4"])
    assert rate.main() == 1
    assert not scoring.MODEL_PATH.exists(), "unknown listing must not trigger a retrain"


def test_retrain_fires_only_strictly_past_rated_threshold(tmp_path, monkeypatch):
    """Boundary pin for rate.main()'s retrain trigger: predict_score serves qwen
    while rated <= RATED_THRESHOLD and score_all_unrated matures at rated >
    RATED_THRESHOLD, so a '>=' here would log "Retrained head" at exactly the
    threshold while scoring still serves qwen -- silent drift nothing else catches.
    At exactly RATED_THRESHOLD ratings: no retrain. One past: retrain + rescore."""
    db_path = tmp_path / "boundary.db"
    conn = _orig_connect(db_path)
    for i in range(scoring.RATED_THRESHOLD - 1):
        lid = f"BD{i}"
        database.upsert_listing(conn, {"listing_id": lid, "title": lid, "price": 12000})
        database.rate_listing(conn, lid, 4.0)
    database.upsert_listing(conn, {"listing_id": "BDN", "title": "BDN", "price": 12000})
    conn.close()
    monkeypatch.setattr(database, "connect", lambda *a, **k: _orig_connect(db_path))
    retrains = []
    monkeypatch.setattr(scoring, "train_and_save", lambda conn: retrains.append(1))
    monkeypatch.setattr(scoring, "score_all_unrated", lambda conn: 0)

    # Count == RATED_THRESHOLD: qwen is still served -> must NOT retrain.
    monkeypatch.setattr(sys, "argv", ["rate.py", "--id", "BDN", "--score", "4"])
    assert rate.main() == 0
    assert retrains == [], "exactly RATED_THRESHOLD must not retrain"

    # Count > RATED_THRESHOLD: the head is now served -> retrain + rescore fire.
    # "BDX" must stay outside the seeded BD0..BD(RATED_THRESHOLD-2) range: an
    # upsert onto an already-rated id would ON CONFLICT-update that row and the
    # rated count would not grow, silently defeating the boundary being pinned.
    conn = _orig_connect(db_path)
    database.upsert_listing(conn, {"listing_id": "BDX", "title": "BDX", "price": 12000})
    conn.close()
    monkeypatch.setattr(sys, "argv", ["rate.py", "--id", "BDX", "--score", "4"])
    assert rate.main() == 0
    assert retrains == [1], "one past RATED_THRESHOLD must retrain"


def test_consolidate_preferences_never_promotes_prose(monkeypatch):
    monkeypatch.setattr(
        vision_llm, "ask_ollama", lambda messages, timeout=0: "I think you prefer quiet places."
    )
    assert vision_llm.consolidate_preferences("- no pets", "want quiet") == "- no pets"
    # No previous list either -> empty string, not the prose.
    assert vision_llm.consolidate_preferences(None, "want quiet") == ""

    monkeypatch.setattr(vision_llm, "ask_ollama", lambda messages, timeout=0: "- Prefer quiet\n- Near MRT")
    assert vision_llm.consolidate_preferences("- old", "new") == "- Prefer quiet\n- Near MRT"

    def boom(messages, timeout=0):
        raise RuntimeError("ollama down")

    monkeypatch.setattr(vision_llm, "ask_ollama", boom)
    assert vision_llm.consolidate_preferences("- keep me", "x") == "- keep me"


# ---------------------------------------------------------------------------
# A2: bathroom probe cross-fitting + train_id / staleness stamps
# ---------------------------------------------------------------------------


@pytest.fixture
def bath_rated_conn(tmp_path):
    """12 bathroom-rated listings (>= MIN_BATH_RATED) with photo embeddings."""
    conn = database.connect(tmp_path / "bathrated.db")
    dim = bathroom_probe.EMBED_DIM
    good, bad = _unit(dim, 0, 1, 2), _unit(dim, 3, 4, 5)
    for i in range(12):
        lid = f"B{i}"
        bath = 5.0 if i % 2 == 0 else 1.0
        database.upsert_listing(
            conn,
            {
                "listing_id": lid,
                "title": lid,
                "price": 12000,
                "dino_embedding": _noise(i * 13 + 5, dim).tobytes(),
            },
        )
        database.rate_listing(conn, lid, 4.0, bath)
        bath_vec = good if i % 2 == 0 else bad
        rows = [
            {
                "ordinal": 0,
                "image_url": f"u{lid}0",
                "image_path": f"/p/{lid}_0",
                "is_bathroom": 1,
                "dino_embedding": _noise(i * 7, dim).__add__(bath_vec).astype(np.float32).tobytes(),
            },
            {
                "ordinal": 1,
                "image_url": f"u{lid}1",
                "image_path": f"/p/{lid}_1",
                "is_bathroom": 0,
                "dino_embedding": _noise(i * 7 + 1, dim).tobytes(),
            },
        ]
        database.replace_images(conn, lid, rows)
    return conn


def test_bath_cross_fitted_none_below_min(tmp_path):
    conn = database.connect(tmp_path / "few.db")
    dim = bathroom_probe.EMBED_DIM
    for i in range(bathroom_probe.MIN_BATH_RATED - 1):
        lid = f"F{i}"
        database.upsert_listing(conn, {"listing_id": lid, "title": lid, "price": 12000})
        database.rate_listing(conn, lid, 4.0, 3.0)
        database.replace_images(
            conn,
            lid,
            [
                {
                    "ordinal": 0,
                    "image_url": f"u{lid}",
                    "image_path": f"/p/{lid}",
                    "is_bathroom": 1,
                    "dino_embedding": _noise(i, dim).tobytes(),
                },
            ],
        )
    assert bathroom_probe.cross_fitted_values(conn) is None
    conn.close()


def test_bath_cross_fitted_values_in_range(bath_rated_conn):
    cf = bathroom_probe.cross_fitted_values(bath_rated_conn)
    assert cf is not None
    assert len(cf) == 12
    assert all(isinstance(v, float) and 1.0 <= v <= 5.0 for v in cf.values())
    assert set(cf) == {f"B{i}" for i in range(12)}


def test_bath_cross_fitted_zero_variance_bails(bath_rated_conn):
    """All pooled vectors identical -> nothing to generalize -> None (fail soft)."""
    dim = bathroom_probe.EMBED_DIM
    same = _unit(dim, 0, 1, 2).tobytes()
    for i in range(12):
        lid = f"B{i}"
        database.replace_images(
            bath_rated_conn,
            lid,
            [
                {
                    "ordinal": 0,
                    "image_url": f"u{lid}0",
                    "image_path": f"/p/{lid}_0",
                    "is_bathroom": 1,
                    "dino_embedding": same,
                },
            ],
        )
    assert bathroom_probe.cross_fitted_values(bath_rated_conn) is None


def test_bath_probe_stamps_train_id(bath_rated_conn):
    w, b, n = bathroom_probe.train_and_save(bath_rated_conn)
    meta = bathroom_probe.load_probe_meta()
    assert meta is not None
    assert meta["train_id"] == bathroom_probe.train_id_of(w, b)
    assert meta["n_trained"] == n == 12
    assert meta["alpha"] > 0


def _load_head():
    model = xgb.XGBRegressor()
    model.load_model(str(scoring.MODEL_PATH))
    return model


@pytest.fixture
def head_seed_conn(tmp_path):
    """12 rated listings WITH dino embeddings but NO bathroom labels."""
    conn = database.connect(tmp_path / "head.db")
    dim = visual_preference.EMBED_DIM
    for i in range(12):
        lid = f"H{i}"
        score = 4.0 if i % 2 == 0 else 2.0
        database.upsert_listing(
            conn,
            {
                "listing_id": lid,
                "title": lid,
                "price": 12000,
                "dino_embedding": _noise(i, dim).tobytes(),
                "qwen_direct_score": score,
            },
        )
        database.rate_listing(conn, lid, score)  # bathroom omitted -> NULL
    return conn


def test_head_trains_without_bath_probe_and_stays_fresh(head_seed_conn):
    """Bath labels below threshold -> head trains without a bath probe stamp and
    _head_is_stale must NOT fire on every predict (no endless retrain loop)."""
    scoring.train_and_save(head_seed_conn)
    assert scoring.MODEL_PATH.exists()
    assert not bathroom_probe.PROBE_PATH.exists()

    model = _load_head()
    attrs = model.get_booster().attributes() or {}
    assert not attrs.get("bath_probe_train_id")
    assert scoring._head_is_stale(model, head_seed_conn) is False


def test_head_stale_when_bath_probe_replaced(bath_rated_conn, monkeypatch):
    cf_calls = []
    real_cf = bathroom_probe.cross_fitted_values
    monkeypatch.setattr(
        bathroom_probe,
        "cross_fitted_values",
        lambda conn: (cf_calls.append(1), real_cf(conn))[1],
    )
    scoring.train_and_save(bath_rated_conn)
    assert cf_calls, "head training must cross-fit the bath column"

    model = _load_head()
    attrs = model.get_booster().attributes() or {}
    bath_meta = bathroom_probe.load_probe_meta()
    assert bath_meta is not None
    assert attrs.get("bath_probe_train_id") == bath_meta["train_id"]
    assert int(attrs.get("bath_n_trained") or 0) == bath_meta["n_trained"]
    assert scoring._head_is_stale(model, bath_rated_conn) is False

    # Retrain the bath probe on changed labels -> new train_id -> head is stale.
    bath_rated_conn.execute("UPDATE listings SET bathroom_score = 1.0")
    bath_rated_conn.commit()
    bathroom_probe.train_and_save(bath_rated_conn)
    meta2 = bathroom_probe.load_probe_meta()
    assert meta2 is not None
    assert meta2["train_id"] != bath_meta["train_id"]
    assert scoring._head_is_stale(model, bath_rated_conn) is True


def test_head_stale_when_claimed_bath_probe_deleted(bath_rated_conn):
    scoring.train_and_save(bath_rated_conn)
    model = _load_head()
    assert scoring._head_is_stale(model, bath_rated_conn) is False
    bathroom_probe.PROBE_PATH.unlink()  # probe gone, head still claims it
    assert scoring._head_is_stale(model, bath_rated_conn) is True


def test_head_trains_on_out_of_fold_bath_column(bath_rated_conn, monkeypatch):
    """The head's bath_model_score training column must be the CROSS-FITTED
    (out-of-fold) value, not the stored in-sample bath_model_score: the probe is
    fit on the very rows it labels, so stored values leak. Spy on the fit matrix
    and feed a sentinel -- every row must carry normalize_bath(3.0)=0.6 (the
    fixture's stored bath_model_score is NULL -> 0.0, so a leaked column would
    read 0.0 and fail this assertion)."""
    sentinel = {f"B{i}": 3.0 for i in range(12)}
    monkeypatch.setattr(bathroom_probe, "cross_fitted_values", lambda conn: dict(sentinel))
    captured: dict = {}
    real_fit = xgb.XGBRegressor.fit

    def spy_fit(self, X, y=None, **kw):
        captured["X"] = np.asarray(X)
        return real_fit(self, X, y, **kw)

    monkeypatch.setattr(xgb.XGBRegressor, "fit", spy_fit)
    scoring.train_and_save(bath_rated_conn)
    X = captured["X"]
    bath_col = X[:, scoring.FEATURE_NAMES.index("bath_model_score")]
    assert bath_col.shape == (12,)
    assert np.allclose(bath_col, 0.6), (
        "head trained on stored/in-sample bath values instead of the "
        f"cross-fitted sentinel; column={bath_col.tolist()}"
    )


def test_head_stale_when_bath_probe_stamped_but_head_unstamped(bath_rated_conn, monkeypatch):
    """(bath branch of _head_is_stale) A head stamped WITHOUT a bath-probe
    identity stays fresh while no bath probe exists on disk (no endless retrain
    loop while labels are below BATH_PROBE_MIN_RATED), but becomes stale the
    moment a stamped bath probe appears."""
    real_bath_train = bathroom_probe.train_and_save

    def unfit(conn):
        raise RuntimeError("bath probe unavailable")

    with monkeypatch.context() as m:
        m.setattr(bathroom_probe, "train_and_save", unfit)
        scoring.train_and_save(bath_rated_conn)
    model = _load_head()
    attrs = model.get_booster().attributes() or {}
    assert not attrs.get("bath_probe_train_id"), "head must have trained without a bath probe"
    # No bath probe on disk either -> the un-stamped head is fresh (no retrain loop).
    assert bathroom_probe.load_probe() is None
    assert scoring._head_is_stale(model, bath_rated_conn) is False
    # Now write a stamped bath probe: the head claims none -> stale.
    real_bath_train(bath_rated_conn)
    assert bathroom_probe.load_probe_meta() is not None
    assert scoring._head_is_stale(model, bath_rated_conn) is True


def test_head_stale_when_bath_probe_n_trained_mismatches(bath_rated_conn):
    """(bath branch of _head_is_stale) Same train_id but a different n_trained
    stamp: the probe was rewritten without a weight change (pathological), so
    the head must retrain rather than serve a mismatched pair."""
    scoring.train_and_save(bath_rated_conn)
    model = _load_head()
    assert scoring._head_is_stale(model, bath_rated_conn) is False
    bath_meta = bathroom_probe.load_probe_meta()
    assert bath_meta is not None
    # Rewrite the npz keeping weights/bias/train_id but a different label count.
    with np.load(bathroom_probe.PROBE_PATH) as data:
        weights, bias = data["weights"], data["bias"]
        alpha, train_id = float(data["alpha"]), str(data["train_id"])
    np.savez(
        bathroom_probe.PROBE_PATH,
        weights=weights,
        bias=bias,
        n_trained=np.int32(bath_meta["n_trained"] + 1),
        alpha=np.float64(alpha),
        train_id=np.str_(train_id),
    )
    meta_after = bathroom_probe.load_probe_meta()
    assert meta_after is not None and meta_after["train_id"] == train_id
    assert scoring._head_is_stale(model, bath_rated_conn) is True


# ---------------------------------------------------------------------------
# A3: bathroom-priority VLM image selection
# ---------------------------------------------------------------------------


def test_bathroom_priority_paths_order_and_cap(monkeypatch):
    monkeypatch.setattr(vision_llm, "VLM_MAX_IMAGES", 8)
    rows = [
        {"ordinal": i, "image_path": f"/p/{i}", "is_bathroom": 1 if i in (2, 5, 9) else 0} for i in range(10)
    ]
    rows.append({"ordinal": 99, "image_path": "", "is_bathroom": 1})  # unreadable -> skipped
    paths = vision_llm._bathroom_priority_paths(rows)
    # bathroom photos first (relative order preserved), then earliest non-bathroom,
    # capped at VLM_MAX_IMAGES.
    assert paths == ["/p/2", "/p/5", "/p/9", "/p/0", "/p/1", "/p/3", "/p/4", "/p/6"]


def test_analyze_listing_uses_bathroom_priority(monkeypatch):
    captured = {}

    def fake_build(listing, image_paths, bullets):
        captured["paths"] = list(image_paths)
        return [{"role": "user", "content": "x"}]

    monkeypatch.setattr(vision_llm, "build_messages", fake_build)
    monkeypatch.setattr(
        vision_llm,
        "ask_ollama",
        lambda messages, timeout=0: '{"qwen_direct_score": 4, "qwen_warnings": [], "vision_flags": {}}',
    )
    rows = [{"ordinal": i, "image_path": f"/p/{i}", "is_bathroom": 1 if i == 9 else 0} for i in range(10)]
    out = vision_llm.analyze_listing({"listing_id": "X"}, rows, "")
    assert out is not None
    assert captured["paths"][0] == "/p/9", "trailing bathroom photo must lead the VLM budget"


# ---------------------------------------------------------------------------
# A4: active-only dedup baseline
# ---------------------------------------------------------------------------


def _seed_dedup_listings(conn):
    vec = np.arange(4, dtype=np.float32).tobytes()
    database.upsert_listing(conn, {"listing_id": "A", "title": "A", "price": 12000})
    database.upsert_listing(conn, {"listing_id": "B", "title": "B", "price": 12000, "status": "closed"})
    database.upsert_listing(conn, {"listing_id": "C", "title": "C", "price": 12000, "is_active": 0})
    for lid in ("A", "B", "C"):
        database.replace_images(
            conn,
            lid,
            [
                {"ordinal": 0, "image_url": f"u{lid}", "image_path": f"/p/{lid}", "dino_embedding": vec},
            ],
        )


def test_get_all_images_active_only(tmp_path):
    conn = database.connect(tmp_path / "dedup.db")
    _seed_dedup_listings(conn)
    assert set(database.get_all_images(conn)) == {"A", "B", "C"}
    assert set(database.get_all_images(conn, active_only=True)) == {"A"}
    conn.close()


def test_load_baseline_active_only(tmp_path):
    conn = database.connect(tmp_path / "baseline.db")
    _seed_dedup_listings(conn)
    baseline = main.load_baseline(conn)  # default: active only
    assert set(baseline) == {"A"}
    assert len(baseline["A"]) == 1
    full = main.load_baseline(conn, active_only=False)
    assert set(full) == {"A", "B", "C"}
    conn.close()


def test_finalize_listing_excludes_own_vectors_from_dedup_baseline(tmp_path, monkeypatch):
    """A listing's own stored vectors must never match it: finalize_listing
    filters its own id out of the baseline BEFORE find_duplicate, otherwise a
    re-pushed listing would swallow itself as a duplicate of its own photos."""
    conn = database.connect(tmp_path / "selfexcl.db")
    vec = _unit(4, 0, 1)
    captured: dict = {}

    def fake_find(new_vecs, base, thr):
        captured["baseline"] = base
        return (False, None)

    monkeypatch.setattr(main.deduplication, "embed_image_rows", lambda rows: {0: vec})
    monkeypatch.setattr(main.deduplication, "find_duplicate", fake_find)
    monkeypatch.setattr(main.bathroom_detect, "detect_flags", lambda paths, chunk=None: None)
    # Vision fails -> finalize returns "failed" before any store; the baseline
    # exclusion is observable regardless (it happens at the top of finalize).
    monkeypatch.setattr(main.vision_llm, "analyze_listing", lambda l, r, b: None)
    listing = {
        "listing_id": "T1",
        "title": "T1",
        "price": 12000,
        "description": "x",
        "url": "http://x",
        "is_active": 1,
    }
    rows = [{"ordinal": 0, "image_url": "uT1", "image_path": "/p/T1_0"}]
    outcome = main.finalize_listing(conn, listing, rows, {"T1": [vec]}, "", False)
    assert outcome == "failed"
    assert captured["baseline"] == {}, "the listing's own id must be excluded from the baseline"
    conn.close()


def test_finalize_listing_same_run_twins_match_after_baseline_update(tmp_path, monkeypatch):
    """Same-run twins: the baseline is snapshotted before the batch, so the
    second identical listing only matches because finalize_listing adds the
    first listing's vectors to the baseline AFTER storing it."""
    conn = database.connect(tmp_path / "twins.db")
    vec = _unit(4, 0, 1)
    monkeypatch.setattr(main.deduplication, "embed_image_rows", lambda rows: {0: vec})
    monkeypatch.setattr(main.bathroom_detect, "detect_flags", lambda paths, chunk=None: None)
    monkeypatch.setattr(
        main.vision_llm,
        "analyze_listing",
        lambda l, r, b: {"qwen_warnings": [], "vision_flags": {}, "qwen_direct_score": 3.0},
    )
    baseline: dict = {}

    def run_one(lid):
        listing = {
            "listing_id": lid,
            "title": lid,
            "price": 12000,
            "description": "x",
            "url": "http://x",
            "is_active": 1,
        }
        rows = [{"ordinal": 0, "image_url": f"u{lid}", "image_path": f"/p/{lid}_0"}]
        return main.finalize_listing(conn, listing, rows, baseline, "", False)

    assert run_one("TW1") == "stored"
    assert "TW1" in baseline, "stored listing must join the baseline for same-run twins"
    assert run_one("TW2") == "duplicate"
    row = conn.execute("SELECT is_duplicate FROM listings WHERE listing_id='TW2'").fetchone()
    assert int(row[0]) == 1
    conn.close()


def test_finalize_listing_duplicate_persists_flag_and_skips_vision(tmp_path, monkeypatch):
    """A listing matching the stored baseline takes the duplicate short-circuit:
    is_duplicate=1 is persisted (with the aggregated fingerprint) and the Qwen
    vision pass -- including bathroom detection -- is NEVER run for it."""
    conn = database.connect(tmp_path / "dupshort.db")
    vec = _unit(4, 0, 1)
    vision_calls: list[str] = []
    monkeypatch.setattr(main.deduplication, "embed_image_rows", lambda rows: {0: vec})
    monkeypatch.setattr(
        main.vision_llm,
        "analyze_listing",
        lambda l, r, b: vision_calls.append(l["listing_id"]) or {},
    )
    listing = {
        "listing_id": "DUP1",
        "title": "DUP1",
        "price": 12000,
        "description": "x",
        "url": "http://x",
        "is_active": 1,
    }
    rows = [{"ordinal": 0, "image_url": "uDUP1", "image_path": "/p/DUP1_0"}]
    outcome = main.finalize_listing(conn, listing, rows, {"OTHER": [vec]}, "", False)
    assert outcome == "duplicate"
    assert vision_calls == [], "the duplicate branch must skip the vision pass"
    row = conn.execute("SELECT is_duplicate, dino_embedding FROM listings WHERE listing_id='DUP1'").fetchone()
    assert int(row[0]) == 1
    assert row[1] is not None, "duplicate branch persists the aggregated fingerprint"
    conn.close()


# ---------------------------------------------------------------------------
# A5: runtime/parsing guards
# ---------------------------------------------------------------------------


def test_visual_scorer_fit_runtime_error_fails_soft(tmp_path, monkeypatch):
    conn = database.connect(tmp_path / "vs.db")
    calls = []

    def unfit(c):
        calls.append(1)
        raise RuntimeError("no embeddings available for probe training")

    monkeypatch.setattr(visual_preference, "fit_probe", unfit)
    scorer = visual_preference.VisualScorer(conn, "probe", None)
    vec = np.zeros(visual_preference.EMBED_DIM, dtype=np.float32)
    assert scorer.score(vec) == 0.5
    assert scorer.score(vec) == 0.5  # cached: warn once, not per row
    assert len(calls) == 1
    conn.close()


def test_parse_json_string_literal_aware():
    # Brace inside a string value must not truncate the block.
    data = vision_llm.parse_json('{"note": "a}b{c", "score": 4}')
    assert data == {"note": "a}b{c", "score": 4}
    # Escaped quotes inside strings are respected.
    raw = r'{"w": "he said \"hi\" {ok}", "n": 1}'
    assert vision_llm.parse_json(raw) == {"w": 'he said "hi" {ok}', "n": 1}
    # Prose + fence still stripped.
    assert vision_llm.parse_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_validate_analysis_numeric_string_and_rejects():
    ok = vision_llm.validate_analysis({"qwen_direct_score": "4.5"})
    assert ok is not None and ok["qwen_direct_score"] == 4.5
    ok = vision_llm.validate_analysis({"qwen_direct_score": "9"})
    assert ok is not None and ok["qwen_direct_score"] == 5.0
    assert vision_llm.validate_analysis({"qwen_direct_score": True}) is None
    assert vision_llm.validate_analysis({"qwen_direct_score": "nan"}) is None
    assert vision_llm.validate_analysis({"qwen_direct_score": float("inf")}) is None
    assert vision_llm.validate_analysis({"qwen_direct_score": None}) is None
    assert vision_llm.validate_analysis({"qwen_direct_score": "abc"}) is None


def test_main_run_skips_already_stored_ids(tmp_path, monkeypatch):
    conn = database.connect(tmp_path / "run.db")
    database.upsert_listing(conn, {"listing_id": "555", "title": "old", "price": 12000})
    monkeypatch.setattr(database, "connect", lambda *a, **k: conn)
    entries = [
        {"raw_search": {"id": 555}, "raw_metadata": {}},
        {"raw_search": {"id": "NEW1"}, "raw_metadata": {}},
    ]
    monkeypatch.setattr(ingestion, "fetch_raw_listings", lambda **k: entries)
    monkeypatch.setattr(
        main,
        "process_listing",
        lambda c, e, b, bu, dn: processed.append(str(e["raw_search"]["id"])) or "stored",
    )
    processed = []
    assert main.run(fixtures=False, limit=0, do_notify=False) == 0
    assert processed == ["NEW1"], "stored listing ids must be skipped in the live pass"
    conn.close()


def _mock_process_listing_deps(monkeypatch, description, urls):
    """Patch everything process_listing touches except the scraper-fallback branch."""
    listing = {
        "listing_id": "L1",
        "is_active": True,
        "url": "http://x",
        "description": description,
        "price": 12000,
    }
    monkeypatch.setattr(ingestion, "normalize_listing", lambda item, data, detail_failed=False: dict(listing))
    monkeypatch.setattr(ingestion, "passes_hard_filters", lambda l: (True, []))
    monkeypatch.setattr(scoring, "compute_heuristic_score", lambda l: (3.0, []))
    monkeypatch.setattr(main, "extract_text_warnings", lambda l: [])
    monkeypatch.setattr(main.health_check, "is_listing_active", lambda url: True)
    monkeypatch.setattr(ingestion, "fetch_image_urls", lambda item, data: list(urls))
    monkeypatch.setattr(ingestion, "download_images", lambda lid, urls, placeholder=False: [])
    monkeypatch.setattr(main, "finalize_listing", lambda *a, **k: "stored")
    scraper_calls = []

    def fake_scraper(lid):
        scraper_calls.append(lid)

    monkeypatch.setattr(ingestion, "scraper_fallback", fake_scraper)
    return scraper_calls


def test_process_listing_scraper_only_when_fields_missing(tmp_path, monkeypatch):
    conn = database.connect(tmp_path / "pl.db")
    entry = {"raw_search": {"id": "L1"}, "raw_metadata": {}, "detail_failed": False}

    calls = _mock_process_listing_deps(monkeypatch, description="nice place", urls=["u1"])
    assert main.process_listing(conn, entry, {}, "", False) == "stored"
    assert calls == [], "complete listings must not pay the browser-launch cost"

    calls = _mock_process_listing_deps(monkeypatch, description="", urls=["u1"])
    main.process_listing(conn, entry, {}, "", False)
    assert calls == ["L1"], "missing description must trigger scraper_fallback"

    calls = _mock_process_listing_deps(monkeypatch, description="nice place", urls=[])
    main.process_listing(conn, entry, {}, "", False)
    assert calls == ["L1"], "missing image urls must trigger scraper_fallback"
    conn.close()


def test_tabular_vector_rent_per_fallback_and_sentinel():
    vec = scoring.tabular_vector({"price": 12000, "area": 0, "rent_per": 500})
    assert vec[2] == pytest.approx(500.0), "area<=0 falls back to rent_per"
    vec = scoring.tabular_vector({"price": 12000, "area": 0})
    assert vec[2] == -1.0, "no rent_per -> -1.0 sentinel, not 0.0"
    vec = scoring.tabular_vector({"price": 12000, "area": 8})
    assert vec[2] == pytest.approx(1500.0)
    vec = scoring.tabular_vector({"price": 12000, "area": 8, "rent_per": 500})
    assert vec[2] == pytest.approx(1500.0), "known area wins over rent_per"


def test_warn_search_gate_conflicts(monkeypatch, caplog):
    monkeypatch.delenv("X591_KIND", raising=False)
    caplog.set_level(logging.WARNING, logger="src.ingestion")

    monkeypatch.setenv("X591_PRICE_STR", "9000_18000")
    monkeypatch.setenv("X591_KINDS", "獨立套房,分租套房")
    ingestion._warn_search_gate_conflicts()
    assert caplog.text == ""

    monkeypatch.setenv("X591_PRICE_STR", "12000_20000")
    ingestion._warn_search_gate_conflicts()
    assert "X591_PRICE_STR=12000_20000" in caplog.text

    caplog.clear()
    monkeypatch.setenv("X591_PRICE_STR", "9000_18000")
    monkeypatch.setenv("X591_KINDS", "電梯大樓")
    ingestion._warn_search_gate_conflicts()
    assert "does not match the accepted kinds" in caplog.text

    # Shipped-default lockstep: with env unset, the function's own default
    # "9000_18000" (src/ingestion.py) must agree with HARD_PRICE_MIN/MAX so
    # NO warning logs; this fails if the default literal is reverted to e.g.
    # "11000_18000" while the gate stays 9000.
    caplog.clear()
    monkeypatch.delenv("X591_PRICE_STR", raising=False)
    monkeypatch.delenv("X591_KINDS", raising=False)
    ingestion._warn_search_gate_conflicts()
    assert caplog.text == "", "shipped X591_PRICE_STR default drifted from the hard gate"


# ---------------------------------------------------------------------------
# A6: scraper fallback teardown safety (DrissionPage faked via sys.modules)
# ---------------------------------------------------------------------------


def _fake_drission(monkeypatch, *, init_exc=None, get_exc=None, quit_exc=None):
    """Install a fake DrissionPage module; returns the fake page whose quit()
    behavior is controlled by quit_exc (init_exc makes ChromiumPage raise)."""

    class FakeNode:
        text = "12,000 元/月"

        def eles(self, selector):
            return [FakeNode(), FakeNode()]

        def parent(self):
            return types.SimpleNamespace(ele=lambda sel, timeout=None: FakeNode())

    class FakePage:
        def __init__(self):
            self.quit_calls = 0
            self.wait = types.SimpleNamespace(eles_loaded=lambda *a, **k: None)

        def get(self, url):
            if get_exc:
                raise get_exc

        def ele(self, selector, timeout=None):
            return FakeNode()

        def quit(self):
            self.quit_calls += 1
            if quit_exc:
                raise quit_exc

    page = FakePage()

    def make_chrome(opts):
        if init_exc:
            raise init_exc
        return page

    module = types.ModuleType("DrissionPage")
    module.__dict__.update(
        {
            "ChromiumPage": make_chrome,
            "ChromiumOptions": lambda: types.SimpleNamespace(
                set_paths=lambda **k: None, set_argument=lambda *a: None
            ),
        }
    )
    monkeypatch.setitem(sys.modules, "DrissionPage", module)
    monkeypatch.delenv("CHROME_BINARY", raising=False)
    return page


def test_scraper_fallback_init_failure_returns_none(monkeypatch):
    """ChromiumPage construction failure (no browser) must fail soft to None."""
    _fake_drission(monkeypatch, init_exc=RuntimeError("no chrome binary"))
    assert ingestion.scraper_fallback("101000701") is None


def test_scraper_fallback_quit_runs_when_scrape_fails(monkeypatch):
    """The finally block must quit the page even when the scrape itself raised,
    and the failure still fails soft to None (no browser leak)."""
    page = _fake_drission(monkeypatch, get_exc=RuntimeError("nav failed"))
    assert ingestion.scraper_fallback("101000701") is None
    assert page.quit_calls == 1


def test_scraper_fallback_quit_error_never_masks_result(monkeypatch):
    """A raising page.quit() must not swallow or corrupt the scraped result."""
    page = _fake_drission(monkeypatch, quit_exc=OSError("quit failed"))
    result = ingestion.scraper_fallback("101000701")
    assert result is not None
    assert result["price"] == 12000
    assert page.quit_calls == 1
