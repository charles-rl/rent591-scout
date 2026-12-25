"""Export a read-only JSON snapshot for the static local viewer (viewer/).

Reads data/apartments.db (STRICTLY READ-ONLY) and writes viewer/listings.json,
the single data source the static viewer loads. Also maintains a resumable
English title/summary cache (viewer/.title_cache.json) so re-exports only pay
LLM cost for listings whose source text changed.

Design rules (docs/website_viewer_playbook.md):
  * Zero coupling: never writes SQLite, never triggers scraping/training,
    imports nothing from src/ (standalone: stdlib + requests only).
  * English-first: districts, kinds, floors, tags, facilities and warnings are
    translated to English at export time; raw Chinese is kept in *_zh fields
    for the viewer's collapsed "original Chinese text" toggle only.
  * Short English titles/summaries come from the local Strata text model
    (qwen4 35b, OpenAI-compatible endpoint). If Strata is unreachable the
    export stays fully offline: deterministic English fallbacks are used.

Usage:
    .venv/bin/python scripts/export_viewer.py               # full export + LLM titles
    .venv/bin/python scripts/export_viewer.py --no-llm      # deterministic English only
    .venv/bin/python scripts/export_viewer.py --max-llm 50  # cap LLM calls this run
    .venv/bin/python scripts/export_viewer.py --limit 20    # smoke test (first N rows)
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import os
import re
import sqlite3
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT / "data" / "apartments.db"
DEFAULT_OUT = ROOT / "viewer" / "listings.json"
DEFAULT_CACHE = ROOT / "viewer" / ".title_cache.json"

# Local model routing (playbook §1): text tasks -> Strata qwen4 35b.
LLM_URL = os.environ.get("VIEWER_LLM_URL", "http://127.0.0.1:8879/v1")
LLM_MODEL = os.environ.get("VIEWER_LLM_MODEL", "qwen4-35b-a3b-gsq-rco-q4_k_s")
LLM_TIMEOUT = 90

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("export_viewer")

# ---------------------------------------------------------------- translations

CITIES = {
    "台北市": "Taipei",
    "新北市": "New Taipei",
    "基隆市": "Keelung",
    "桃園市": "Taoyuan",
}

DISTRICTS = {
    # Taipei City
    "中正區": "Zhongzheng",
    "大同區": "Datong",
    "中山區": "Zhongshan",
    "松山區": "Songshan",
    "大安區": "Da'an",
    "萬華區": "Wanhua",
    "士林區": "Shilin",
    "北投區": "Beitou",
    "內湖區": "Neihu",
    "南港區": "Nangang",
    "文山區": "Wenshan",
    "信義區": "Xinyi",
    # New Taipei City
    "板橋區": "Banqiao",
    "新莊區": "Xinzhuang",
    "中和區": "Zhonghe",
    "土城區": "Tucheng",
    "三峽區": "Sanxia",
    "樹林區": "Shulin",
    "鶯歌區": "Yingge",
    "三重區": "Sanchong",
    "淡水區": "Tamsui",
    "汐止區": "Xizhi",
    "萬里區": "Wanli",
    "金山區": "Jinshan",
    "石門區": "Shimen",
    "瑞芳區": "Ruifang",
    "平溪區": "Pingxi",
    "雙溪區": "Shuangxi",
    "貢寮區": "Gongliao",
    "新店區": "Xindian",
    "深坑區": "Shenkeng",
    "石碇區": "Shiding",
    "坪林區": "Pinglin",
    "烏來區": "Wulai",
    "蘆洲區": "Luzhou",
    "五股區": "Wugu",
    "八里區": "Bali",
    "林口區": "Linkou",
    "泰山區": "Taishan",
    "三芝區": "Sanzhi",
}

KINDS = {
    "獨立套房": "Independent Studio",
    "分租套房": "Shared Studio",
    "整層住家": "Whole Apartment",
    "雅房": "Shared Room",
    "套房": "Studio",
    "廠辦": "Workspace",
    "店面": "Shopfront",
    "辦公商業大樓": "Office Building",
}

SHAPES = {
    "公寓": "Walk-up apartment",
    "電梯大樓": "Elevator building",
    "透天厝": "Townhouse",
    "別墅": "Villa",
}

TAGS = {
    "隨時可遷入": "Available anytime",
    "拎包入住": "Furnished, move-in ready",
    "近捷運": "Near MRT",
    "可開伙": "Cooking allowed",
    "近商圈": "Near shopping",
    "新上架": "New listing",
    "有陽台": "Balcony",
    "租金補貼": "Rent subsidy eligible",
    "可養寵物": "Pets allowed",
    "屋主直租": "Direct from landlord",
    "免管理費": "No management fee",
    "可報稅": "Tax deductible",
    "影片賞屋": "Video tour",
    "有電梯": "Elevator",
    "可入籍": "Hukou registration OK",
    "可短租": "Short-term stay OK",
    "免服務費": "No service fee",
    "有車位": "Parking",
    "社會住宅": "Social housing",
    "南北通透": "North-south ventilation",
    "高齡友善": "Senior-friendly",
    "AI影音": "AI video",
    "有戶外窗": "Outdoor window",
    "有汽車位": "Car parking",
    "AI影音講房": "AI video tour",
    "垃圾代收": "Trash collection service",
    "押一付一": "1-month deposit, monthly pay",
    "有機車位": "Scooter parking",
    "免押金": "No deposit",
}

FACILITIES = {
    "冷氣": "Air conditioning",
    "熱水器": "Water heater",
    "床": "Bed",
    "冰箱": "Refrigerator",
    "衣櫃": "Wardrobe",
    "洗衣機": "Washing machine",
    "電視": "TV",
    "網路": "Internet",
    "桌椅": "Desk & chairs",
    "不可養寵物": "No pets",
    "第四台": "Cable TV",
    "沙發": "Sofa",
    "陽台": "Balcony",
    "可養寵物": "Pets allowed",
    "電梯": "Elevator",
    "天然瓦斯": "Natural gas",
    "平面車位": "Flat parking space",
    "車位": "Parking",
    "垃圾代收": "Trash collection",
    "機械車位": "Mechanical parking",
    "固定停放": "Fixed parking spot",
    "其他車位": "Other parking",
}

# Mirrors src/notifier.py::_WARN_EN (fixed pipeline warning vocabulary). Duplicated
# here on purpose: the viewer export must stay standalone (playbook §1 zero coupling).
_LEGACY_WARN_EN = [
    ("衛浴獨立性未確認", "Bathroom privacy unconfirmed"),
    ("頂樓加蓋疑慮", "Suspected illegal rooftop addition"),
    ("無窗/採光不足", "No window / poor light"),
    ("採光不足", "Poor light"),
    ("共用卫浴", "Shared bathroom"),
    ("共用衛浴", "Shared bathroom"),
    ("無窗", "No window"),
    ("頂樓：可能炎熱/漏水", "Top floor: heat/leak risk"),
    ("一樓：注意採光與隱私", "1st floor: light & privacy concerns"),
    ("水電/管理費另計", "Utilities/management fees extra"),
    ("要求半年付", "6-month upfront payment required"),
    ("要求季付", "Quarterly upfront payment required"),
    ("付款規則", "Unusual payment rule"),
    ("電費超過 5 元/度", "Electricity billed above 5 NTD/kWh"),
    ("禁止養寵", "No pets allowed"),
    ("5樓以上無電梯", "5F+ walk-up, no elevator"),
    ("需追垃圾車", "Manual trash disposal (garbage-truck chasing)"),
    ("共享/投幣洗衣", "Shared / coin-operated laundry"),
]

# Glossary for Chinese fragments that the vision LLM leaves inside free-text
# English warnings (e.g. "Cooking allowed (可開伙)"). Ordered longest-first by
# _translate_warning_fragments; unknown fragments are dropped from parentheses.
_ZH_GLOSSARY = {
    "可插電器設備開伙": "plug-in appliance cooking allowed",
    "此為工業宅不得居住使用": "industrial unit not permitted for residential use",
    "洗衣機跟另一間共用": "washing machine shared with another unit",
    "住都中心包租代管": "social housing managed",
    "樓上還有頂加遮陽": "rooftop canopy above",
    "本層共用陽台": "shared balcony on this floor",
    "陽台共同使用": "shared balcony",
    "公共區域大陽台": "large shared balcony",
    "獨立台水台電": "separate water and electricity meters",
    "獨立洗脫烘": "private washer-dryer",
    "1套房+3雅房": "1 studio + 3 shared rooms",
    "電腦桌椅": "computer desk & chair",
    "公用洗衣機": "shared washing machine",
    "共用洗衣機": "shared washing machine",
    "寵物友善": "pet-friendly",
    "不可養寵物": "no pets allowed",
    "可養寵物": "pets allowed",
    "頂層加蓋": "rooftop addition",
    "頂樓加蓋": "rooftop addition",
    "頂樓鐵皮": "metal rooftop addition",
    "公寓套房": "apartment studio",
    "透天分套": "townhouse suite",
    "分租套房": "shared studio",
    "獨立套房": "independent studio",
    "獨立衛浴": "private bathroom",
    "單獨衛浴": "private bathroom",
    "乾濕分離": "dry/wet separation",
    "乾溼分離": "dry/wet separation",
    "衛浴開窗": "bathroom window",
    "社會住宅": "social housing",
    "租金補貼": "rent subsidy",
    "租金未稅": "rent excludes tax",
    "收取服務費": "service fee charged",
    "禁用明火": "open flame prohibited",
    "電可開伙": "electric cooking allowed",
    "可開伙": "cooking allowed",
    "可炊煮": "cooking allowed",
    "可開火": "open-flame cooking allowed",
    "禁開伙": "cooking prohibited",
    "禁瓦斯": "gas cooking prohibited",
    "可炊": "cooking allowed",
    "開伙": "cooking",
    "明火": "open flame",
    "無炊": "no cooking",
    "瓦斯爐": "gas stove",
    "瓦斯桶": "gas cylinder",
    "黑金爐": "induction cooktop",
    "電磁爐": "induction cooktop",
    "流理台": "kitchen sink",
    "流理臺": "kitchen sink",
    "書桌椅": "desk & chairs",
    "桌椅": "desk & chairs",
    "書桌": "desk",
    "共用": "shared",
    "公用": "shared",
    "共洗": "shared laundry",
    "獨洗": "private laundry",
    "格套": "subdivided suite",
    "透天厝": "townhouse",
    "樓中樓": "duplex/mezzanine",
    "大套房": "large suite",
    "大一房": "large room",
    "共生宅": "co-living house",
    "老屋": "older building",
    "套房": "studio",
    "雅房": "shared room",
    "獨立": "private",
    "獨衛": "private bathroom",
    "衛浴": "bathroom",
    "1房1衛": "1 bedroom/1 bathroom",
    "1衛": "1 bathroom",
    "房": "room",
    "陽台": "balcony",
    "有陽台": "balcony",
    "貓友善": "cat-friendly",
    "包租代管": "social housing managed",
    "社宅": "social housing",
    "租補": "rent subsidy",
    "台水電瓦斯": "water/electricity/gas",
    "台電": "TPC electricity",
    "依帳單均分": "split per bill",
    "此房無對外窗": "no exterior window",
    "無對外窗": "no exterior window",
    "對外窗": "exterior window",
    "採光": "natural light",
    "無光": "no natural light",
    "非頂樓": "not top floor",
    "軟裝示意圖": "staged furnishing rendering",
    "房屋已出租": "already rented",
    "已收訂": "deposit received",
    "限上班族": "office workers only",
    "都女生": "female-only",
    "屋況差": "poor condition",
    "大空間": "large space",
    "寬敞": "spacious",
    "南北通透": "north-south ventilation",
    "工業用地": "industrial land",
    "頂加": "rooftop addition",
    "加蓋": "top-floor addition",
    "公寓": "walk-up",
    "坪": "ping",
}
_ZH_GLOSSARY_RE = re.compile("|".join(re.escape(k) for k in sorted(_ZH_GLOSSARY, key=len, reverse=True)))
_CJK_FRAGMENT_RE = re.compile(r"[\u4e00-\u9fff]+")
_PAREN_CJK_RE = re.compile(r"\s*[（(]([^()（）]*[\u4e00-\u9fff][^()（）]*)[）)]")

_PET_ALLOW = "可養寵物"
_PET_DENY = "不可養寵物"
_PET_DENY_TEXT_RE = re.compile(
    r"\bno pets?\b|\bpets? (?:are )?not allowed\b|\bnot pet[- ]friendly\b|\bcannot keep pets\b",
    re.IGNORECASE,
)
# Negative lookbehind keeps "No pets allowed" from counting as an allow match.
_PET_ALLOW_TEXT_RE = re.compile(
    r"(?<!no )\b(?:pets?|cats?|dogs?) (?:are )?allowed\b|(?<!not )\bpet[- ]friendly\b",
    re.IGNORECASE,
)

_ZH_NUM = {"一": "1", "二": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7"}
_WARN_KEY_RE = re.compile(r"^([A-Z][A-Z0-9_]{2,})\s*[：:]\s*(.+)$", re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")


# ------------------------------------------------------------------- helpers


def _json_col(value, default):
    """Parse a JSON-encoded DB column, tolerating NULL/garbage (fail-soft)."""
    if value is None:
        return default
    if isinstance(value, (list, dict)):
        return value
    try:
        parsed = json.loads(value)
    except Exception:
        return default
    return parsed if isinstance(parsed, type(default)) else default


def strip_html(text: str) -> str:
    """Plain text from a 591 HTML description (whitespace collapsed)."""
    if not text:
        return ""
    out = _TAG_RE.sub(" ", str(text))
    out = html.unescape(out).replace("\xa0", " ")
    return re.sub(r"\s+", " ", out).strip()


def translate_deposit(raw: str | None) -> str:
    s = str(raw or "").strip().strip("()（）").strip()
    if not s:
        return ""
    if "面議" in s:
        return "Negotiable"
    if "免押金" in s:
        return "No deposit"
    m = re.search(r"([\d,，]+)\s*元", s)
    if m:
        return f"NT$ {m.group(1)}"
    m = re.search(r"([一二三四五六七八])\s*個月", s)
    if m:
        n = _ZH_NUM.get(m.group(1), m.group(1))
        return f"{n} month" + ("s" if n != "1" else "")
    return ""


def translate_floor(raw: str | None) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    m = re.fullmatch(r"(\d+)\s*F\s*/\s*(\d+)\s*F", s, re.IGNORECASE)
    if m:
        return f"{m.group(1)}F of {m.group(2)}F"
    m = re.fullmatch(r"(\d+)\s*F", s, re.IGNORECASE)
    if m:
        return f"{m.group(1)}F"
    if "頂層加蓋" in s or "頂樓加蓋" in s:
        m2 = re.search(r"(\d+)\s*F", s)
        return f"Rooftop addition (building {m2.group(1)}F)" if m2 else "Rooftop addition"
    m = re.fullmatch(r"B(\d+)\s*/\s*(\d+)\s*F", s, re.IGNORECASE)
    if m:
        return f"Basement B{m.group(1)} of {m.group(2)}F"
    m = re.fullmatch(r"B(\d+)\w*", s, re.IGNORECASE)
    if m:
        return f"Basement B{m.group(1)}"
    return ""  # unknown → hidden; raw stays in floor_zh behind the Chinese toggle


def translate_list(values, mapping: dict) -> list[str]:
    """English chips for known vocabulary; unknown entries are dropped (they
    remain visible in the raw *_zh fields behind the viewer's Chinese toggle)."""
    out = []
    for v in values or []:
        en = mapping.get(str(v).strip())
        if en and en not in out:
            out.append(en)
    return out


def _drop_repeated_runs(segment: str, before: str) -> str:
    """Remove 2+ word runs from `segment` that already appear in `before`."""
    words = segment.split()
    before_words = set(re.findall(r"[a-z0-9'-]+", before.lower()))
    out: list[str] = []
    i = 0
    while i < len(words):
        dropped = False
        for run_len in range(min(6, len(words) - i), 1, -1):
            run = words[i : i + run_len]
            if all(re.sub(r"[^a-z0-9'-]", "", w.lower()) in before_words for w in run):
                i += run_len
                dropped = True
                break
        if not dropped:
            out.append(words[i])
            i += 1
    return " ".join(out)


def _dedupe_parentheticals(text: str) -> str:
    """Drop parenthetical/slash fragments that repeat nearby English.

    Translation can turn 'Cooking allowed (可開伙)' into 'Cooking allowed
    (cooking allowed)' and 'studio/套房' into 'studio/studio'. Split repeated
    fragments out, keep genuinely new details, collapse doubled words.
    """

    def paren_repl(m: re.Match) -> str:
        inner = m.group(1)
        before = text[max(0, m.start() - 160) : m.start()].lower()
        kept = []
        for seg in re.split(r"\s*/\s*|,\s*", inner):
            s = seg.strip()
            if not s:
                continue
            low = s.lower()
            if low in before:
                continue
            if any(low in k.lower() for k in kept):
                continue
            s = _drop_repeated_runs(s, before)
            if not s or any(s.lower() in k.lower() for k in kept):
                continue
            kept.append(s)
        return " (" + ", ".join(kept) + ")" if kept else ""

    out = re.sub(r"\s*[（(]([^()（）]+)[）)]", paren_repl, text)
    # 'studio / studio' or 'studio/studio' → 'studio'
    out = re.sub(
        r"\b([A-Za-z][A-Za-z'-]*(?: [A-Za-z][A-Za-z'-]*){0,3})\s*/\s*\1\b", r"\1", out, flags=re.IGNORECASE
    )
    # 'private private bathroom' → 'private bathroom'
    out = re.sub(r"\b([A-Za-z][A-Za-z'-]*)\s+\1\b", r"\1", out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip()


def translate_warning_text(text: str) -> str:
    """English-only warning text: translate embedded Chinese vocabulary and
    drop any leftover CJK fragments so the viewer never shows raw Chinese
    outside its collapsed original-text toggle."""
    out = str(text or "").replace("：", ": ")
    for zh, en in _LEGACY_WARN_EN:
        if zh in out:
            out = out.replace(zh, en)
    out = _ZH_GLOSSARY_RE.sub(lambda m: _ZH_GLOSSARY[m.group(0)], out)
    out = _PAREN_CJK_RE.sub("", out)
    out = _CJK_FRAGMENT_RE.sub("", out)
    out = re.sub(r"\s+([,.;:!?])", r"\1", out)
    out = re.sub(r"\s+", " ", out).strip(" ,;:-")
    out = _dedupe_parentheticals(out)
    return out


def parse_warning(raw: str) -> dict | None:
    """Split a stored warning into {key, text}; translate legacy Chinese text.

    Stored forms: 'HIGH_WALKUP：5F+ walk-up, no elevator' (pipeline heuristic),
    free English ('Top floor: heat/leak risk'), or legacy Chinese (pre-EN era).
    """
    s = str(raw or "").strip()
    if not s:
        return None
    m = _WARN_KEY_RE.match(s)
    if m:
        return {"key": m.group(1), "text": translate_warning_text(m.group(2))}
    return {"key": None, "text": translate_warning_text(s)}


def compute_pet_policy(tags: object, facilities: object, warnings: object) -> str:
    """Pet policy from structured tags/facilities plus warning evidence.

    Returns 'allowed' | 'not_allowed' | 'conflict' | 'unknown'. The structured
    columns are authoritative; free-text warnings only break ties/flags
    (Qwen occasionally leaves an explicit 'pets allowed' or 'no pets' note).
    """
    tags = [str(t) for t in (tags if isinstance(tags, list) else [])]
    facilities = [str(f) for f in (facilities if isinstance(facilities, list) else [])]
    warnings = warnings if isinstance(warnings, list) else []
    texts = [str(w.get("text") or "") for w in warnings if isinstance(w, dict)]
    allow = _PET_ALLOW in tags or _PET_ALLOW in facilities
    deny = _PET_DENY in facilities or any(isinstance(w, dict) and w.get("key") == "NO_PETS" for w in warnings)
    if not allow:
        allow = any(_PET_ALLOW_TEXT_RE.search(t) for t in texts)
    if not deny:
        deny = any(_PET_DENY_TEXT_RE.search(t) for t in texts)
    if allow and deny:
        return "conflict"
    if allow:
        return "allowed"
    if deny:
        return "not_allowed"
    return "unknown"


def image_webpath(image_path: str) -> str | None:
    """Repo-root-relative web URL for a stored absolute image path, or None
    when the file is missing / lives outside the repo (cannot be served)."""
    if not image_path:
        return None
    p = Path(str(image_path))
    if not p.is_file():
        return None
    try:
        rel = p.resolve().relative_to(ROOT.resolve())
    except ValueError:
        return None
    return "/" + rel.as_posix()


def fallback_title(rec: dict) -> str:
    kind = rec.get("kind_en") or "Listing"
    district = rec.get("district_en")
    return f"{kind} in {district}" if district else kind


def fallback_summary(rec: dict) -> str:
    """Qualitative one-liner. Numbers (price/ping/floor/days) already live
    in the card's facts list — repeating them read as duplicated metadata."""
    kind = (rec.get("kind_en") or "rental").lower()
    place = ", ".join(x for x in (rec.get("district_en"), rec.get("city_en")) if x)
    article = "An" if kind[:1] in "aeiou" else "A"
    text = f"{article} {kind}" + (f" in {place}" if place else "")
    extras = []
    if rec.get("building_en"):
        extras.append(rec["building_en"].lower())
    if rec.get("deposit_en"):
        extras.append("deposit " + rec["deposit_en"].lower())
    if extras:
        text += " · " + ", ".join(extras)
    return text + "."


# ------------------------------------------------------------------ LLM titles

SYSTEM_PROMPT = (
    "You write concise English descriptions for a rental-listing browser. "
    'Reply with strict JSON only: {"title": string, "summary": string}. '
    "title: at most 8 words, no emoji, no Chinese characters. "
    "summary: exactly one sentence, at most 20 words, plain English, "
    "no Chinese characters, no markdown, and do not repeat the rent, "
    "size, floor, or days-on-market numbers — the interface shows those "
    "separately."
)


def source_hash(rec: dict) -> str:
    blob = f"{rec.get('title_zh') or ''}\n{rec.get('_desc_excerpt') or ''}"
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def build_prompt(rec: dict) -> str:
    facts = []
    if rec.get("kind_en"):
        facts.append(f"kind: {rec['kind_en']}")
    place = ", ".join(x for x in (rec.get("district_en"), rec.get("city_en")) if x)
    if place:
        facts.append(f"location: {place}")
    if rec.get("price"):
        facts.append(f"rent: NT$ {rec['price']:,}/month")
    if rec.get("area_ping"):
        facts.append(f"area: {rec['area_ping']:g} ping")
    if rec.get("floor_en"):
        facts.append(f"floor: {rec['floor_en']}")
    if rec.get("days_on_market") is not None:
        facts.append(f"listed for {int(rec['days_on_market'])} days")
    lines = ["Listing facts:", *(f"- {f}" for f in facts)]
    if rec.get("title_zh"):
        lines.append(f"Original title (Chinese): {rec['title_zh']}")
    if rec.get("_desc_excerpt"):
        lines.append(f"Description excerpt (Chinese): {rec['_desc_excerpt']}")
    lines.append('Return JSON {"title": "...", "summary": "..."}.')
    return "\n".join(lines)


def _extract_json(text: str) -> dict | None:
    text = str(text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def llm_generate(session: requests.Session, prompt: str) -> dict | None:
    """One Strata chat-completion call → {title, summary} or None (fail-soft)."""
    try:
        resp = session.post(
            f"{LLM_URL.rstrip('/')}/chat/completions",
            json={
                "model": LLM_MODEL,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.2,
                # qwen4-35b spends most of the budget on reasoning tokens; a tight
                # cap truncates the JSON mid-reply, so leave generous headroom.
                "max_tokens": 2000,
            },
            timeout=LLM_TIMEOUT,
        )
        resp.raise_for_status()
        choice = resp.json()["choices"][0]
        content = choice["message"]["content"]
        finish = choice.get("finish_reason")
    except Exception as exc:
        logger.warning("LLM call failed: %s", exc)
        return None
    data = _extract_json(content)
    if not data:
        logger.warning("LLM reply unparseable (finish=%s): %.160r", finish, content)
        return None
    title = str(data.get("title") or "").strip()
    summary = str(data.get("summary") or "").strip()
    if not title or not summary:
        logger.warning("LLM reply missing title/summary: %.160r", content)
        return None
    if re.search(r"[\u4e00-\u9fff]", title + summary):
        logger.warning("LLM reply contains Chinese, rejected: %.160r", content)
        return None
    return {"title": title, "summary": summary}


def load_cache(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        entries = data.get("entries")
        if isinstance(entries, dict):
            return {"version": 1, "entries": entries}
    except Exception as exc:
        logger.debug("title cache unreadable (%s); starting fresh", exc)
    return {"version": 1, "entries": {}}


def save_cache_atomic(path: Path, cache: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------- export

# The listings SELECT is a single static literal at its call site; --limit is a
# bound parameter (SQLite treats LIMIT -1 as "no limit"), so no query text is
# ever built from runtime values.


def build_record(row: sqlite3.Row) -> dict:
    tags = _json_col(row["tags"], [])
    facilities = _json_col(row["facilities"], [])
    image_paths = _json_col(row["image_paths"], [])
    warnings_raw = _json_col(row["qwen_warnings"], [])
    vision_flags = _json_col(row["qwen_vision_flags"], {}) or None

    area = row["area"]
    price = row["price"]
    district_en = DISTRICTS.get(str(row["section"] or "").strip(), "")
    city_en = CITIES.get(str(row["region"] or "").strip(), "")

    warnings = [w for w in (parse_warning(x) for x in warnings_raw) if w]
    rec = {
        "id": str(row["listing_id"]),
        "url": row["url"] or "",
        "title_zh": row["title"] or "",
        "description_zh": strip_html(row["description"])[:1500],
        "price": price,
        "deposit_en": translate_deposit(row["deposit"]),
        "area_ping": area,
        "price_per_ping": round(price / area) if price and area else None,
        "floor_en": translate_floor(row["floor"]),
        "floor_zh": row["floor"] or "",
        "building_en": SHAPES.get(str(row["shape"] or "").strip(), row["shape"] or ""),
        "kind_en": KINDS.get(str(row["kind_name"] or "").strip(), row["kind_name"] or ""),
        "city_en": city_en,
        "district_en": district_en,
        "address_zh": row["address"] or "",
        "days_on_market": row["days_on_market"],
        "tags_en": translate_list(tags, TAGS),
        "tags_zh": [str(t) for t in tags],
        "facilities_en": translate_list(facilities, FACILITIES),
        "facilities_zh": [str(f) for f in facilities],
        "pet_policy": compute_pet_policy(tags, facilities, warnings),
        "active": bool(row["is_active"] if row["is_active"] is not None else 1)
        and str(row["status"] or "").lower() != "closed",
        "duplicate": bool(row["is_duplicate"]),
        "rated": bool(row["user_rated"]),
        "user_score": row["user_score"],
        "bathroom_score": row["bathroom_score"],
        "user_comments": row["user_comments"] or "",
        "predicted_score": row["predicted_score"],
        "score_source": row["score_source"] or None,
        "heuristic_score": row["heuristic_score"],
        "dino_visual_score": row["dino_visual_score"],
        "qwen_score": row["qwen_score"],
        "bath_model_score": row["bath_model_score"],
        "vision_flags": vision_flags,
        "warnings": warnings,
        "images": [],
        "created_at": row["created_at"] or "",
        "updated_at": row["updated_at"] or "",
    }
    rec["_desc_excerpt"] = rec["description_zh"][:400]
    rec["_image_paths"] = image_paths  # fallback when listing_images has no rows
    return rec


def attach_images(rec: dict, img_rows: list[sqlite3.Row]) -> None:
    """Gallery photos in ordinal order; bathroom tri-state (1/0/None).

    Only files that exist on disk are referenced — the viewer serves local
    .webp files, so a missing file would render as a broken image.
    """
    images = []
    for r in img_rows:
        src = image_webpath(r["image_path"])
        if not src:
            continue
        bath = r["is_bathroom"]
        images.append({"src": src, "bathroom": True if bath == 1 else False if bath == 0 else None})
    if not images:
        for path in rec.pop("_image_paths", []):
            src = image_webpath(path)
            if src:
                images.append({"src": src, "bathroom": None})
    rec["images"] = images
    rec.pop("_image_paths", None)


def run_llm_pass(records: list[dict], cache: dict, cache_path: Path, max_llm: int) -> tuple[int, int, int]:
    """Fill title_en/summary_en from the cache + Strata. Returns (llm_calls,
    cache_hits, fallbacks). Resumable: only uncached listings cost a call."""
    session = requests.Session()
    calls = hits = fallbacks = 0
    dirty = False
    for i, rec in enumerate(records):
        h = source_hash(rec)
        entry = cache["entries"].get(rec["id"])
        if entry and entry.get("hash") == h and entry.get("title") and entry.get("summary"):
            rec["title_en"] = entry["title"]
            rec["summary_en"] = entry["summary"]
            hits += 1
            continue
        if max_llm and calls >= max_llm:
            rec["title_en"] = fallback_title(rec)
            rec["summary_en"] = fallback_summary(rec)
            fallbacks += 1
            continue
        calls += 1
        result = llm_generate(session, build_prompt(rec))
        if result:
            rec["title_en"] = result["title"]
            rec["summary_en"] = result["summary"]
            cache["entries"][rec["id"]] = {"hash": h, "title": result["title"], "summary": result["summary"]}
            dirty = True
            if calls % 25 == 0:
                save_cache_atomic(cache_path, cache)
                dirty = False
        else:
            rec["title_en"] = fallback_title(rec)
            rec["summary_en"] = fallback_summary(rec)
            fallbacks += 1
        if (i + 1) % 100 == 0:
            logger.info(
                "LLM pass: %d/%d (calls=%d hits=%d fallbacks=%d)", i + 1, len(records), calls, hits, fallbacks
            )
    if dirty:
        save_cache_atomic(cache_path, cache)
    return calls, hits, fallbacks


def export(
    db_path: Path, out_path: Path, cache_path: Path, *, no_llm: bool = False, max_llm: int = 0, limit: int = 0
) -> dict:
    """Build the viewer snapshot. Returns summary stats dict."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT listing_id, title, price, url, status, is_active, is_duplicate, region, section, "
            "address, floor, shape, kind_name, deposit, area, tags, facilities, description, "
            "image_paths, qwen_warnings, qwen_vision_flags, qwen_score, dino_visual_score, "
            "predicted_score, score_source, heuristic_score, user_rated, user_score, "
            "bathroom_score, user_comments, bath_model_score, days_on_market, "
            "created_at, updated_at FROM listings ORDER BY updated_at DESC LIMIT ?",
            (int(limit) if limit else -1,),
        ).fetchall()

        img_rows: dict[str, list[sqlite3.Row]] = {}
        for r in con.execute(
            "SELECT listing_id, ordinal, image_path, is_bathroom FROM listing_images ORDER BY listing_id, ordinal"
        ):
            img_rows.setdefault(str(r["listing_id"]), []).append(r)
    finally:
        con.close()

    records = [build_record(row) for row in rows]
    for rec in records:
        attach_images(rec, img_rows.get(rec["id"], []))

    if no_llm:
        # Offline mode still reuses titles already paid for in the cache;
        # only uncached listings fall back to deterministic English.
        cache = load_cache(cache_path)
        hits = 0
        for rec in records:
            h = source_hash(rec)
            entry = cache["entries"].get(rec["id"])
            if entry and entry.get("hash") == h and entry.get("title") and entry.get("summary"):
                rec["title_en"] = entry["title"]
                rec["summary_en"] = entry["summary"]
                hits += 1
            else:
                rec["title_en"] = fallback_title(rec)
                rec["summary_en"] = fallback_summary(rec)
        stats = {"llm_calls": 0, "cache_hits": hits, "fallbacks": len(records) - hits}
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache = load_cache(cache_path)
        t0 = time.time()
        calls, hits, fallbacks = run_llm_pass(records, cache, cache_path, max_llm)
        logger.info(
            "LLM pass done in %.1fs: %d calls, %d cache hits, %d fallbacks",
            time.time() - t0,
            calls,
            hits,
            fallbacks,
        )
        stats = {"llm_calls": calls, "cache_hits": hits, "fallbacks": fallbacks}

    for rec in records:
        rec.pop("_desc_excerpt", None)
    records.sort(key=lambda r: r.get("updated_at") or "", reverse=True)

    payload = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "db_path": str(db_path),
        "count": len(records),
        "listings": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, out_path)
    logger.info("wrote %s (%d listings, %.1f MB)", out_path, len(records), out_path.stat().st_size / 1e6)
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Export a read-only JSON snapshot for the static local viewer (viewer/)"
    )
    ap.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite path (read-only)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output JSON path")
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="English title cache path")
    ap.add_argument("--no-llm", action="store_true", help="skip Strata; deterministic English only")
    ap.add_argument(
        "--max-llm",
        type=int,
        default=0,
        metavar="N",
        help="cap LLM calls this run (0 = unlimited); rest get fallback titles",
    )
    ap.add_argument("--limit", type=int, default=0, metavar="N", help="export only the newest N listings")
    args = ap.parse_args(argv)

    if not args.db.is_file():
        logger.error("database not found: %s", args.db)
        return 1
    stats = export(args.db, args.out, args.cache, no_llm=args.no_llm, max_llm=args.max_llm, limit=args.limit)
    logger.info("done: %s", stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
