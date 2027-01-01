"""Qwen3.8 Flash Next (Ollama) vision + text analysis wrapper.

Two-tier system prompt: immutable BASE_SYSTEM_PROMPT (structured JSON) + dynamic
preference bullets. Uses the non-uncensored local model
qwen3.8-flash-next-vision (ISTA-DASLab Qwen3.8-Flash-Next GGUF + mmproj vision
projector, MTP draft) via Ollama /api/chat or an OpenAI-compatible
/v1/chat/completions server (the local Strata runtime) -- vision-capable either way.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import os
import re

import requests

logger = logging.getLogger(__name__)

# NOTE: on this host the local model server is Strata, not Ollama (installed at
# ~/.local/share/strata; OpenAI-compatible /v1 endpoints). Strata already serves
# qwen3.8-flash-next-iq3_s (vision-capable) on :8878 and qwen4-35b-a3b on :8879
# (viewer text). The OLLAMA_* names below are historical; to run vision here set
# OLLAMA_BASE_URL=http://127.0.0.1:8878/v1 (auto-detected as OpenAI-compatible,
# or force VLM_PROTOCOL=openai) and OLLAMA_MODEL=qwen3.8-flash-next-iq3_s.
# The defaults assume a separate Ollama server instead.
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.8-flash-next-vision:latest")
# Rater protocol: "openai" forces the OpenAI-compatible /v1/chat/completions path
# (Strata); unset auto-detects -- a base URL ending in /v1 means OpenAI-compatible,
# anything else keeps the native Ollama /api/chat protocol.
VLM_PROTOCOL = os.environ.get("VLM_PROTOCOL", "").strip().lower()
VLM_ATTEMPTS = max(1, int(os.environ.get("VLM_ATTEMPTS", "3")))
VLM_IMAGE_MAX_SIDE = max(256, int(os.environ.get("VLM_IMAGE_MAX_SIDE", "1024")))
VLM_MAX_IMAGES = max(1, int(os.environ.get("VLM_MAX_IMAGES", "8")))

BASE_SYSTEM_PROMPT = """\
You are an expert real estate auditor analyzing a Rent591 apartment listing.
You must extract facts from Chinese listing text and analyze all provided images.

Return ONLY a valid JSON object matching this schema (no prose, no code fences):
{
  "qwen_warnings": ["warning highlights written in ENGLISH, e.g. 4th floor walk-up, shared meter"],
  "vision_flags": {
    "has_bathroom_img": bool,
    "shower_sink_combo": bool,
    "drainage_risk": bool,
    "has_kitchen_sink": bool,
    "has_exterior_window": bool
  },
  "qwen_direct_score": float
}
qwen_direct_score is 1.0 to 5.0 based on the user context rules and overall condition.
If no images are available, set all vision_flags to false and base the score on text only.
If the user message includes an independent bathroom-quality estimate, treat it as a
reliable second opinion on the bathroom: a low estimate (<3) is a bathroom defect and
should lower qwen_direct_score and produce an English bathroom warning; a high estimate
(>=4) is positive evidence about the bathroom.

All qwen_warnings strings must be written in English (the reviewer does not read Chinese),
even though the listing text you read is Chinese.

Verification rules (soft constraints — warn, never silently reject):
- 分租套房/共居 listing: determine whether the bathroom is 獨立衛浴 (private, inside the
  rented unit) or 共用 (shared hallway/floor). If text and photos cannot confirm it, do NOT
  guess — add warning "Bathroom privacy unconfirmed" and let the human reviewer decide.
- Windowless spaces: if the room (or bathroom) has no exterior window/balcony access,
  set has_exterior_window=false and add a "No window / poor light" warning.
- 頂樓加蓋 (illegal rooftop addition): metal sheet roofing, exterior staircases, or
  cramped top-floor construction → add warning "Suspected illegal rooftop addition".
- Cooking: note any 可開伙 / 電可開伙 / 禁用明火 mentions in warnings, phrased in English
  (e.g. "Cooking allowed", "Electric cooking only", "Open flame prohibited").
- Uncertainty policy: when evidence is missing or ambiguous, surface a specific warning
  instead of changing the score; only certain defects should lower qwen_direct_score.
"""

DEFAULT_BULLETS = (
    "- Priority 1 is the bathroom: prioritize dry/wet separation; flag shower-sink combo "
    "faucet setups.\n"
    "- For suite-in-shared-house listings, confirm a private bathroom; if unsure, "
    "flag 'Bathroom privacy unconfirmed' for the human reviewer.\n"
    "- Priority 2 (after the bathroom) is a desk: the unit should have a desk for "
    "work/study, preferably large enough for two people to sit at side by side (or a "
    "long desk). If no desk is visible in the photos or text, add the warning 'No desk "
    "visible'; if a desk exists but is clearly too small for two people, add the warning "
    "'Desk too small for two people'.\n"
    "- A couch is not required and a TV is not required: never warn or lower the score "
    "because they are missing.\n"
    "- Flag no-window, suspected rooftop-addition and shared-bathroom concerns in qwen_warnings."
)

_RETRY_NOTE = (
    "Your previous response was not a valid JSON object for the required schema. "
    "Respond again with ONLY the JSON object described in the system prompt — "
    "no prose, no code fences, all keys present."
)

_DEFAULT_FLAGS = {
    "has_bathroom_img": False,
    "shower_sink_combo": False,
    "drainage_risk": False,
    "has_kitchen_sink": False,
    "has_exterior_window": False,
}


def construct_full_prompt(bullets: str | None) -> str:
    dynamic = (bullets or "").strip() or DEFAULT_BULLETS
    return f"{BASE_SYSTEM_PROMPT}\n\n### User Context & Evolving Preferences ###\n{dynamic}"


def _image_b64(path: str) -> str | None:
    """Downscale before encode: full-size PNG base64 bloats every Ollama call.

    Returns None for missing/corrupt files so one dead photo never fails the
    whole vision pass (DB rows can outlive data/images/ cleanups).
    """
    from PIL import Image

    try:
        with Image.open(path) as raw:
            img = raw.convert("RGB")
        try:
            w, h = img.size
            m = max(w, h)
            if m > VLM_IMAGE_MAX_SIDE:
                scale = VLM_IMAGE_MAX_SIDE / m
                img = img.resize(
                    (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS
                )
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=85)
        finally:
            img.close()
    except Exception as e:
        logger.warning("image %s skipped for vision: %s", path, e)
        return None
    return base64.b64encode(buf.getvalue()).decode()


def build_messages(listing: dict, image_paths: list[str], bullets: str | None) -> list[dict]:
    facts = {
        "title": listing.get("title", ""),
        "description": listing.get("description", ""),
        "layout": listing.get("layout", ""),
        "area": listing.get("area"),
        "floor": listing.get("floor", ""),
        "shape": listing.get("shape", ""),
        "tags": listing.get("tags", []),
        "contain_cost": listing.get("contain_cost", []),
        "facilities": listing.get("facilities", []),
        "social_house": listing.get("social_house"),
        "deposit": listing.get("deposit", ""),
        "rent_per": listing.get("rent_per"),
    }
    text = (
        "Analyze this Rent591 rental listing. Return the JSON object.\n"
        f"Listing facts: {json.dumps(facts, ensure_ascii=False)}\n"
        "Images are attached below (each corresponds to one photo of the property)."
    )
    bath_score = listing.get("bath_model_score")
    if bath_score and listing.get("bath_hint_ok"):
        # Only injected when the bathroom probe demonstrably carries signal
        # (bathroom_probe.is_degenerate False). A collapsed probe returns ~the
        # training mean for every listing, so the line would be constant noise on
        # every call -- and could read as mild positive evidence.
        text += (
            f"\nIndependent bathroom-quality estimate from a separate photo model: "
            f"{float(bath_score):.1f}/5. Weigh it per the verification rules above."
        )
    user_msg: dict = {"role": "user", "content": text}
    images = [b for b in (_image_b64(p) for p in image_paths[:VLM_MAX_IMAGES] if p) if b]
    if images:
        user_msg["images"] = images
    return [
        {"role": "system", "content": construct_full_prompt(bullets)},
        user_msg,
    ]


def _uses_openai_protocol() -> bool:
    if VLM_PROTOCOL:
        return VLM_PROTOCOL.startswith("openai")
    return OLLAMA_BASE_URL.rstrip("/").endswith("/v1")


def _openai_chat_url() -> str:
    base = OLLAMA_BASE_URL.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    return f"{base}/chat/completions"


def _to_openai_messages(messages: list[dict]) -> list[dict]:
    """Ollama-style {content, images:[b64]} -> OpenAI content parts with data URIs."""
    out: list[dict] = []
    for m in messages:
        images = m.get("images") or []
        content = m.get("content", "")
        role = m.get("role", "user")
        if not images:
            out.append({"role": role, "content": content})
            continue
        parts: list[dict] = []
        if content:
            parts.append({"type": "text", "text": content})
        parts.extend(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}} for b in images
        )
        out.append({"role": role, "content": parts})
    return out


def ask_ollama(messages: list[dict], timeout: int = 600) -> str:
    """Send the conversation to the configured rater, return the reply text.

    Single seam for both protocols (tests monkeypatch this function). On the
    OpenAI path, reasoning models may spend completion tokens on hidden reasoning
    first; the final answer still lands in message.content as plain text.
    """
    if _uses_openai_protocol():
        resp = requests.post(
            _openai_chat_url(),
            json={
                "model": OLLAMA_MODEL,
                "messages": _to_openai_messages(messages),
                "stream": False,
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        choices = resp.json().get("choices") or []
        if not choices:
            raise RuntimeError(f"rater response carried no choices: {resp.text[:200]}")
        return choices[0].get("message", {}).get("content") or ""
    resp = requests.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={"model": OLLAMA_MODEL, "messages": messages, "stream": False},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


def parse_json(text: str) -> dict:
    """Robust JSON extraction: strip fences/code blocks, pull balanced {…} block.

    Brace matching is string-literal-aware (a `\"` inside a string value must
    not end the string), so JSON whose values contain braces is not truncated
    at the first inner brace the way a naive depth counter is.
    """
    if not text:
        return {}
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    if start == -1:
        return {}
    depth = 0
    in_string = False
    escaped = False
    end = -1
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end == -1:
        return {}
    try:
        return json.loads(text[start:end])
    except Exception:
        return {}


def validate_analysis(data) -> dict | None:
    """Strict schema validation: qwen_warnings list, 5 boolean vision_flags, score 1.0-5.0.

    Returns a normalized {qwen_warnings, vision_flags, qwen_direct_score} dict,
    or None if the payload is unusable (missing/non-numeric/non-finite score, bad types).
    """
    if not isinstance(data, dict):
        return None
    score = data.get("qwen_direct_score", data.get("predicted_score"))  # accept legacy key
    if isinstance(score, str):
        # Qwen sometimes answers with a numeric string ("4.5"); accept it when it
        # parses to a finite float. bools stay rejected (bool is int in Python).
        try:
            score = float(score.strip())
        except ValueError:
            return None
    if score is None or isinstance(score, bool):
        return None
    try:
        score = float(score)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(score):  # json.loads accepts bare NaN/Infinity tokens
        return None
    score = max(1.0, min(5.0, score))
    flags_raw = data.get("vision_flags")
    if flags_raw is None:
        flags_raw = {}
    if not isinstance(flags_raw, dict):
        return None
    warnings = data.get("qwen_warnings")
    if warnings is None:
        warnings = []
    if not isinstance(warnings, list):
        warnings = [str(warnings)]
    flags = dict(_DEFAULT_FLAGS)
    for k, v in flags_raw.items():
        if k in _DEFAULT_FLAGS:
            flags[k] = bool(v)
    return {
        "qwen_warnings": [str(w) for w in warnings],
        "vision_flags": flags,
        "qwen_direct_score": score,
    }


def _bathroom_priority_paths(image_rows: list[dict]) -> list[str]:
    """Photo paths for the VLM budget: is_bathroom==1 photos first (relative order
    preserved), remaining slots filled with the earliest non-bathroom photos.

    bathroom_detect.detect_flags labels every photo before analyze_listing runs,
    so blindly taking image_paths[:VLM_MAX_IMAGES] can drop a bathroom photo that
    591 appended last — the model would then score the bathroom blind. Rows
    without a readable path are skipped (they cannot be shown anyway).
    """
    shown = [r for r in image_rows if r.get("image_path")]
    bathroom = [r for r in shown if r.get("is_bathroom") == 1]
    rest = [r for r in shown if r.get("is_bathroom") != 1]
    return [r["image_path"] for r in (bathroom + rest)[:VLM_MAX_IMAGES]]


def analyze_listing(listing: dict, image_rows: list[dict], bullets: str | None) -> dict | None:
    """Returns {qwen_warnings, vision_flags, qwen_direct_score} or None on failure.

    Retry fallback loop: up to VLM_ATTEMPTS exchanges with a correction message on
    malformed/invalid JSON, then a final text-only attempt (no images) as fallback.
    """
    try:
        paths = _bathroom_priority_paths(image_rows)
        messages = build_messages(listing, paths, bullets)
        for attempt in range(1, VLM_ATTEMPTS + 1):
            try:
                raw = ask_ollama(messages)
            except Exception as e:
                logger.warning("qwen attempt %d/%d endpoint error: %s", attempt, VLM_ATTEMPTS, e)
                raw = ""
            data = validate_analysis(parse_json(raw))
            if data is not None:
                if attempt > 1:
                    logger.info("qwen JSON recovered on attempt %d", attempt)
                return data
            messages = messages + [
                {"role": "assistant", "content": (raw or "")[:2000]},
                {"role": "user", "content": _RETRY_NOTE},
            ]
        if paths:
            logger.warning("qwen malformed after %d attempts -> text-only fallback", VLM_ATTEMPTS)
            data = validate_analysis(parse_json(ask_ollama(build_messages(listing, [], bullets))))
            if data is not None:
                return data
        logger.warning("qwen analysis failed: no valid JSON after retries")
        return None
    except Exception as e:
        logger.warning("analyze failed: %s", e)
        return None


def consolidate_preferences(current_bullets: str | None, feedback: str) -> str:
    """Text-only Qwen call merging current preference bullets with new feedback (max 7)."""
    prompt = f"""\
Current user preferences:
{current_bullets or "(none)"}

New feedback received: "{feedback}"

Task: Update the bulleted list of user preferences (max 7 items).
If the feedback introduces a new rule, add or update a bullet.
If it is redundant or invalid, keep the list unchanged.
Return ONLY the bulleted list, one bullet per line starting with "-".
"""
    try:
        messages = [
            {
                "role": "system",
                "content": "You summarize rental preferences concisely. "
                "Always write the bullets in English, even when feedback is in another language.",
            },
            {"role": "user", "content": prompt},
        ]
        raw = ask_ollama(messages, timeout=300)
        lines = [
            ln.strip().lstrip("-•*").strip()
            for ln in raw.splitlines()
            if ln.strip().startswith(("-", "*", "•"))
        ]
        if not lines:
            # No parseable bullets: keep the previous list unchanged — never
            # promote free prose into the preference bullets.
            return current_bullets or ""
        return "\n".join(f"- {ln}" for ln in lines[:7])
    except Exception as e:
        logger.warning("consolidate failed: %s", e)
        return current_bullets or ""
