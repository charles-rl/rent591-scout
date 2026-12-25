"""Offline tests for scripts/export_viewer.py (static viewer export).

Hermetic by design: a minimal fixture SQLite DB (the export opens it
read-only), monkeypatched module ROOT for image-path resolution, and a
stubbed llm_generate — no network, no torch, no real apartments.db.
"""

import importlib.util
import json
import re
import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location("export_viewer", ROOT / "scripts" / "export_viewer.py")
assert _spec is not None and _spec.loader is not None
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

CJK = re.compile(r"[\u4e00-\u9fff]")


def _insert(db_path, listing_id, **over):
    row = {
        "listing_id": listing_id,
        "title": f"title{listing_id}",
        "price": 15000,
        "url": f"https://rent.591.com.tw/{listing_id}",
        "status": "open",
        "is_active": 1,
        "is_duplicate": 0,
        "region": "台北市",
        "section": "北投區",
        "address": "地址",
        "floor": "5F /5F",
        "shape": "電梯大樓",
        "kind_name": "獨立套房",
        "deposit": "押金二個月租金",
        "area": 14.0,
        "tags": "[]",
        "facilities": "[]",
        "description": "",
        "image_paths": "[]",
        "qwen_warnings": "[]",
        "qwen_vision_flags": None,
        "qwen_score": None,
        "dino_visual_score": None,
        "predicted_score": None,
        "score_source": None,
        "heuristic_score": None,
        "user_rated": 0,
        "user_score": None,
        "bathroom_score": None,
        "user_comments": None,
        "bath_model_score": None,
        "days_on_market": 5,
        "created_at": "2026-12-01 00:00:00",
        "updated_at": "2026-12-01 00:00:00",
    }
    row.update(over)
    con = sqlite3.connect(db_path)
    con.execute(
        "INSERT INTO listings (listing_id, title, price, url, status, is_active, is_duplicate, "
        "region, section, address, floor, shape, kind_name, deposit, area, tags, facilities, "
        "description, image_paths, qwen_warnings, qwen_vision_flags, qwen_score, dino_visual_score, "
        "predicted_score, score_source, heuristic_score, user_rated, user_score, bathroom_score, "
        "user_comments, bath_model_score, days_on_market, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
        "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            row["listing_id"],
            row["title"],
            row["price"],
            row["url"],
            row["status"],
            row["is_active"],
            row["is_duplicate"],
            row["region"],
            row["section"],
            row["address"],
            row["floor"],
            row["shape"],
            row["kind_name"],
            row["deposit"],
            row["area"],
            row["tags"],
            row["facilities"],
            row["description"],
            row["image_paths"],
            row["qwen_warnings"],
            row["qwen_vision_flags"],
            row["qwen_score"],
            row["dino_visual_score"],
            row["predicted_score"],
            row["score_source"],
            row["heuristic_score"],
            row["user_rated"],
            row["user_score"],
            row["bathroom_score"],
            row["user_comments"],
            row["bath_model_score"],
            row["days_on_market"],
            row["created_at"],
            row["updated_at"],
        ),
    )
    con.commit()
    con.close()


@pytest.fixture
def db(tmp_path):
    """Three listings: rich+active+rated, closed+inactive, legacy NULLs."""
    path = tmp_path / "fixture.db"
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE listings (listing_id INTEGER PRIMARY KEY, title TEXT, price INTEGER, "
        "url TEXT, status TEXT, is_active INTEGER, is_duplicate INTEGER, region TEXT, "
        "section TEXT, address TEXT, floor TEXT, shape TEXT, kind_name TEXT, deposit TEXT, "
        "area REAL, tags TEXT, facilities TEXT, description TEXT, image_paths TEXT, "
        "qwen_warnings TEXT, qwen_vision_flags TEXT, qwen_score REAL, dino_visual_score REAL, "
        "predicted_score REAL, score_source TEXT, heuristic_score REAL, user_rated INTEGER, "
        "user_score REAL, bathroom_score REAL, user_comments TEXT, bath_model_score REAL, "
        "days_on_market INTEGER, created_at TEXT, updated_at TEXT)"
    )
    con.execute(
        "CREATE TABLE listing_images (id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "listing_id TEXT, ordinal INTEGER, image_path TEXT, is_bathroom INTEGER)"
    )
    con.commit()
    con.close()
    _insert(
        path,
        101,
        price=16000,
        title="質感北投套房",
        tags='["近捷運","可開伙","神祕標籤"]',
        facilities='["冷氣","洗衣機"]',
        description="<p>近捷運 <b>好採光</b></p>",
        qwen_warnings='["HIGH_WALKUP：5F+ walk-up, no elevator","頂樓加蓋疑慮"]',
        qwen_vision_flags='{"has_bathroom_img": true, "shower_sink_combo": false}',
        predicted_score=3.5,
        score_source="xgboost",
        heuristic_score=85.0,
        user_rated=1,
        user_score=4.0,
        bathroom_score=3.0,
        user_comments="安靜",
        days_on_market=10,
        updated_at="2026-12-03 00:00:00",
    )
    _insert(path, 102, status="closed", is_active=0, updated_at="2026-12-02 00:00:00")
    _insert(
        path,
        103,
        status=None,
        is_active=None,
        section="板橋區",
        region="新北市",
        kind_name="分租套房",
        shape="公寓",
        deposit="面議",
        floor="頂層加蓋 /6F",
        updated_at="2026-12-01 00:00:00",
    )
    return path


def test_export_no_llm_end_to_end(db, tmp_path):
    out = tmp_path / "listings.json"
    stats = ev.export(db, out, tmp_path / "cache.json", no_llm=True)
    assert stats == {"llm_calls": 0, "cache_hits": 0, "fallbacks": 3}
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["count"] == 3
    # sorted by updated_at DESC
    assert [r["id"] for r in payload["listings"]] == ["101", "102", "103"]

    a = payload["listings"][0]
    assert a["active"] is True
    assert a["rated"] is True
    assert a["district_en"] == "Beitou"
    assert a["city_en"] == "Taipei"
    assert a["kind_en"] == "Independent Studio"
    assert a["building_en"] == "Elevator building"
    assert a["deposit_en"] == "2 months"
    assert a["floor_en"] == "5F of 5F"
    assert a["price_per_ping"] == round(16000 / 14.0)
    # unknown vocabulary entries are dropped from English chips, kept in *_zh
    assert a["tags_en"] == ["Near MRT", "Cooking allowed"]
    assert a["tags_zh"] == ["近捷運", "可開伙", "神祕標籤"]
    assert a["facilities_en"] == ["Air conditioning", "Washing machine"]
    assert a["description_zh"] == "近捷運 好採光"
    assert a["warnings"] == [
        {"key": "HIGH_WALKUP", "text": "5F+ walk-up, no elevator"},
        {"key": None, "text": "Suspected illegal rooftop addition"},
    ]
    assert a["vision_flags"] == {"has_bathroom_img": True, "shower_sink_combo": False}
    assert a["user_score"] == 4.0
    assert a["bathroom_score"] == 3.0
    assert a["predicted_score"] == 3.5
    assert a["score_source"] == "xgboost"
    assert a["title_en"] == "Independent Studio in Beitou"
    assert a["summary_en"].startswith("An independent studio in Beitou, Taipei")
    assert a["summary_en"].endswith("elevator building, deposit 2 months.")

    assert payload["listings"][1]["active"] is False  # closed + is_active=0
    c = payload["listings"][2]
    assert c["active"] is True  # NULL is_active/status means live
    assert c["vision_flags"] is None
    assert c["images"] == []
    assert c["floor_en"] == "Rooftop addition (building 6F)"
    assert c["deposit_en"] == "Negotiable"
    assert c["district_en"] == "Banqiao"
    assert c["city_en"] == "New Taipei"

    # internal helper keys never leak into the snapshot
    for r in payload["listings"]:
        assert not [k for k in r if k.startswith("_")]


def test_no_cjk_in_english_fields(db, tmp_path):
    out = tmp_path / "listings.json"
    ev.export(db, out, tmp_path / "cache.json", no_llm=True)
    for r in json.loads(out.read_text(encoding="utf-8"))["listings"]:
        for field in (
            "title_en",
            "summary_en",
            "district_en",
            "city_en",
            "kind_en",
            "building_en",
            "deposit_en",
            "floor_en",
        ):
            assert not CJK.search(r[field] or ""), (r["id"], field, r[field])
        for v in r["tags_en"] + r["facilities_en"]:
            assert not CJK.search(v)
        for w in r["warnings"]:
            assert not CJK.search(w["text"])


def test_images_tri_state_and_missing_files(db, tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    img_dir = tmp_path / "img"
    img_dir.mkdir()
    (img_dir / "00.webp").write_bytes(b"RIFF0000")
    (img_dir / "01.webp").write_bytes(b"RIFF0000")
    con = sqlite3.connect(db)
    con.execute(
        "INSERT INTO listing_images (listing_id, ordinal, image_path, is_bathroom) VALUES (101, 0, ?, 1)",
        (str(img_dir / "00.webp"),),
    )
    con.execute(
        "INSERT INTO listing_images (listing_id, ordinal, image_path, is_bathroom) VALUES (101, 1, ?, 0)",
        (str(img_dir / "01.webp"),),
    )
    # missing file on disk → dropped (viewer would render a broken image)
    con.execute(
        "INSERT INTO listing_images (listing_id, ordinal, image_path, is_bathroom) VALUES (101, 2, ?, NULL)",
        (str(tmp_path / "gone.webp"),),
    )
    # outside the repo root → cannot be served → dropped
    con.execute(
        "INSERT INTO listing_images (listing_id, ordinal, image_path, is_bathroom) VALUES (102, 0, ?, NULL)",
        ("/etc/hostname",),
    )
    con.commit()
    con.close()
    out = tmp_path / "listings.json"
    ev.export(db, out, tmp_path / "cache.json", no_llm=True)
    by_id = {r["id"]: r for r in json.loads(out.read_text(encoding="utf-8"))["listings"]}
    assert by_id["101"]["images"] == [
        {"src": "/img/00.webp", "bathroom": True},
        {"src": "/img/01.webp", "bathroom": False},
    ]
    assert by_id["102"]["images"] == []


def test_image_paths_fallback(db, tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    legacy = tmp_path / "legacy.webp"
    legacy.write_bytes(b"x")
    con = sqlite3.connect(db)
    con.execute("UPDATE listings SET image_paths = ? WHERE listing_id = 103", (json.dumps([str(legacy)]),))
    con.commit()
    con.close()
    out = tmp_path / "listings.json"
    ev.export(db, out, tmp_path / "cache.json", no_llm=True)
    c = next(r for r in json.loads(out.read_text(encoding="utf-8"))["listings"] if r["id"] == "103")
    assert c["images"] == [{"src": "/legacy.webp", "bathroom": None}]


def test_llm_cache_is_resumable(db, tmp_path, monkeypatch):
    calls = []

    def fake_llm(session, prompt):
        calls.append(prompt)
        return {"title": "Bright Studio", "summary": "Sunny corner unit."}

    monkeypatch.setattr(ev, "llm_generate", fake_llm)
    out = tmp_path / "listings.json"
    cache_path = tmp_path / "cache.json"

    stats = ev.export(db, out, cache_path, no_llm=False)
    assert stats == {"llm_calls": 3, "cache_hits": 0, "fallbacks": 0}
    assert json.loads(out.read_text(encoding="utf-8"))["listings"][0]["title_en"] == "Bright Studio"
    assert cache_path.is_file()

    # second run: everything cached, LLM never touched
    def boom(session, prompt):
        raise AssertionError("cache hit should avoid the LLM")

    monkeypatch.setattr(ev, "llm_generate", boom)
    stats2 = ev.export(db, out, cache_path, no_llm=False)
    assert stats2 == {"llm_calls": 0, "cache_hits": 3, "fallbacks": 0}

    # source text changed for 101 → hash miss → exactly one fresh call
    con = sqlite3.connect(db)
    con.execute("UPDATE listings SET title = ? WHERE listing_id = 101", ("新標題",))
    con.commit()
    con.close()
    monkeypatch.setattr(ev, "llm_generate", fake_llm)
    calls.clear()
    stats3 = ev.export(db, out, cache_path, no_llm=False)
    assert stats3 == {"llm_calls": 1, "cache_hits": 2, "fallbacks": 0}
    assert len(calls) == 1


def test_llm_failure_falls_back(db, tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "llm_generate", lambda session, prompt: None)
    out = tmp_path / "listings.json"
    stats = ev.export(db, out, tmp_path / "cache.json", no_llm=False)
    assert stats == {"llm_calls": 3, "cache_hits": 0, "fallbacks": 3}
    rec = json.loads(out.read_text(encoding="utf-8"))["listings"][0]
    assert rec["title_en"] == "Independent Studio in Beitou"


def test_max_llm_cap_falls_back(db, tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "llm_generate", lambda s, p: {"title": "T", "summary": "S"})
    out = tmp_path / "listings.json"
    stats = ev.export(db, out, tmp_path / "cache.json", no_llm=False, max_llm=1)
    assert stats == {"llm_calls": 1, "cache_hits": 0, "fallbacks": 2}


def test_limit_takes_newest(db, tmp_path):
    out = tmp_path / "listings.json"
    ev.export(db, out, tmp_path / "cache.json", no_llm=True, limit=1)
    recs = json.loads(out.read_text(encoding="utf-8"))["listings"]
    assert [r["id"] for r in recs] == ["101"]  # newest updated_at


def test_main_missing_db_returns_1(tmp_path):
    assert ev.main(["--db", str(tmp_path / "nope.db"), "--no-llm"]) == 1


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("5F /5F", "5F of 5F"),
        ("8F", "8F"),
        ("5f/12f", "5F of 12F"),
        ("頂層加蓋 /6F", "Rooftop addition (building 6F)"),
        ("頂樓加蓋", "Rooftop addition"),
        ("B1", "Basement B1"),
        ("garbage", ""),
        ("", ""),
        (None, ""),
    ],
)
def test_translate_floor(raw, expected):
    assert ev.translate_floor(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("面議", "Negotiable"),
        ("免押金", "No deposit"),
        ("(3000元)", "NT$ 3000"),
        ("二個月", "2 months"),
        ("一個月", "1 month"),
        ("", ""),
        (None, ""),
    ],
)
def test_translate_deposit(raw, expected):
    assert ev.translate_deposit(raw) == expected


def test_parse_warning_forms():
    assert ev.parse_warning("HIGH_WALKUP：5F+ walk-up, no elevator") == {
        "key": "HIGH_WALKUP",
        "text": "5F+ walk-up, no elevator",
    }
    assert ev.parse_warning("頂樓加蓋疑慮") == {
        "key": None,
        "text": "Suspected illegal rooftop addition",
    }
    assert ev.parse_warning("Top floor: heat/leak risk") == {
        "key": None,
        "text": "Top floor: heat/leak risk",
    }
    assert ev.parse_warning("") is None
    assert ev.parse_warning(None) is None


def test_translate_warning_text_strips_chinese():
    assert ev.translate_warning_text("Cooking allowed (可開伙)") == "Cooking allowed"
    assert ev.translate_warning_text("Cooking allowed (可開伙 / open flame permitted per tags)") == (
        "Cooking allowed (open flame permitted per tags)"
    )
    assert ev.translate_warning_text("Bathroom privacy unconfirmed: text never says 獨立衛浴") == (
        "Bathroom privacy unconfirmed: text never says private bathroom"
    )
    # leftover unknown CJK fragments never survive into English warnings
    assert not CJK.search(ev.translate_warning_text("Pool (游泳池) not usable"))
    # no doubled words/parenthetical echoes after translation
    out = ev.translate_warning_text("Bathroom privacy unconfirmed: private (獨立衛浴) bathroom")
    assert "private private" not in out
    assert "(private bathroom)" not in out


def test_floor_basement_with_total():
    assert ev.translate_floor("B1 /5F") == "Basement B1 of 5F"


def test_compute_pet_policy():
    tags_allowed = ["可養寵物"]
    fac_denied = ["不可養寵物"]
    pet_warn = [{"key": "NO_PETS", "text": "No pets allowed"}]
    assert ev.compute_pet_policy(tags_allowed, [], []) == "allowed"
    assert ev.compute_pet_policy([], fac_denied, pet_warn) == "not_allowed"
    assert ev.compute_pet_policy(tags_allowed, [], pet_warn) == "conflict"
    assert ev.compute_pet_policy([], [], []) == "unknown"
    # free-text warning evidence only fills gaps, and 'No pets allowed' is not
    # mistaken for an allow statement
    assert ev.compute_pet_policy([], [], [{"key": None, "text": "No pets allowed"}]) == "not_allowed"
    assert ev.compute_pet_policy([], [], [{"key": None, "text": "Pet-friendly unit"}]) == "allowed"


def test_export_includes_pet_policy_and_english_warnings(db, tmp_path):
    con = sqlite3.connect(db)
    con.execute(
        "UPDATE listings SET tags = ?, facilities = ?, qwen_warnings = ? WHERE listing_id = 101",
        (
            '["可養寵物"]',
            '["冷氣"]',
            '["Cooking allowed (可開伙)","Pet policy conflict: tags allow pets, description says no pets"]',
        ),
    )
    con.commit()
    con.close()
    out = tmp_path / "listings.json"
    ev.export(db, out, tmp_path / "cache.json", no_llm=True)
    a = next(r for r in json.loads(out.read_text(encoding="utf-8"))["listings"] if r["id"] == "101")
    assert a["pet_policy"] in {"allowed", "conflict"}
    assert a["warnings"][0]["text"] == "Cooking allowed"
    assert not any(CJK.search(w["text"]) for w in a["warnings"])


def test_no_llm_reuses_cached_titles(db, tmp_path, monkeypatch):
    monkeypatch.setattr(
        ev, "llm_generate", lambda s, p: {"title": "Cached Title", "summary": "Cached summary."}
    )
    out = tmp_path / "listings.json"
    cache = tmp_path / "cache.json"
    ev.export(db, out, cache, no_llm=False)
    stats = ev.export(db, out, cache, no_llm=True)
    assert stats == {"llm_calls": 0, "cache_hits": 3, "fallbacks": 0}
    assert json.loads(out.read_text(encoding="utf-8"))["listings"][0]["title_en"] == "Cached Title"


def test_strip_html():
    assert ev.strip_html("<p>近捷運 <b>好採光</b></p>") == "近捷運 好採光"
    assert ev.strip_html("") == ""
    assert ev.strip_html(None) == ""


def test_image_webpath_guards(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    f = tmp_path / "a.webp"
    f.write_bytes(b"x")
    assert ev.image_webpath(str(f)) == "/a.webp"
    assert ev.image_webpath(str(tmp_path / "missing.webp")) is None
    assert ev.image_webpath("/etc/hostname") is None
    assert ev.image_webpath("") is None
