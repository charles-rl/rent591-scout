# System Architecture & Implementation Spec: `rent591-scout`

`rent591-scout` is an automated, Active Learning-driven rental monitor for Rent591 (`rent.591.com.tw`). It combines API querying, a conditional headless-browser fallback, local Vision LLM analysis (Qwen via Ollama), multi-image semantic deduplication, bathroom detection/probing, and tabular machine learning to evaluate rental properties against granular personal preferences (bathroom conditions, desk/workspace, hidden costs, building rules).

> This document mirrors the code as it exists at HEAD. Where behavior is enforced in more than one place (e.g. hard filters on the relay side and the incoming side), both locations are named. `README.md` has setup/env details; `docs/591research.md` has polling-tier and penalty-engine research; `AGENTS.md` is the agent-facing operations guide.

---

## 1. Primary Repositories & Dependencies

Two open-source scraping components are vendored under `external/` (gitignored; fixtures for offline tests live in `external/mcp-591/tests/fixtures`):

1. **`asgard-ai-platform/mcp-591`** → `external/mcp-591`
   - **Role:** High-speed API-based ingestion. Extracts structured JSON metadata (rent price, room layout, floor, pet/cooking policies, address coordinates, direct image links). The API client is vendored into the repo as `src/client591.py` + `src/constants591.py` (region/section/kind ID maps, MIT).
2. **`ceshine/591scraper`** → `external/591scraper`
   - **Role:** Browser-driven fallback (`DrissionPage`, CDP protocol). **Conditional, not always-on**: `ingestion.scraper_fallback(listing_id)` runs only for listings whose normalized description or image list is empty, and `apply_scraper` fills blanks only — API data is never overwritten. There is no tracked `browser_profile/` directory.

Runtime dependencies split in two: `pyproject.toml` holds the heavy GPU/inference stack (torch, transformers, xgboost, DrissionPage; uv-managed `.venv`), while `requirements.txt` is **relay-runner-only** (`requests` + `Pillow`) — the GitHub Actions relay must never need torch (enforced by `tests/test_scoring.py::test_relay_import_graph_is_lightweight`).

---

## 2. End-to-End System Architecture

```text
        ┌──────────────────────────────────────────────┐
        │            Ingestion (env-driven queries)     │
        │  GitHub Actions relay (cron tiers, requests   │
        │  only) ──commits──▶ data/incoming/ payloads   │
        │  live: mcp-591 API search + detail fetch      │
        │  fallback: 591scraper (only if desc/images    │
        │  missing; fills blanks only)                  │
        └───────────────────────┬──────────────────────┘
                                ▼
        ┌──────────────────────────────────────────────┐
        │ Hard filters (price/kind/area/cooking/gender) │
        │ + fail-open liveness probe                    │
        └───────────────────────┬──────────────────────┘
                                ▼
        ┌──────────────────────────────────────────────┐
        │ Dedup: DINOv3 group cosine >= 0.95            │
        │ (active-listings baseline; self excluded)     │
        └───────────────────────┬──────────────────────┘
                                ▼
        ┌──────────────────────────────────────────────┐
        │ Bathroom detect (Qwen) → is_bathroom labels   │
        │ Qwen vision + text (bathroom-priority order)  │
        └───────────────────────┬──────────────────────┘
                                ▼
        ┌──────────────────────────────────────────────┐
        │ 3-Layer Scoring                              │
        │  L1: dino_visual_score (centroid/Ridge, LOO) │
        │  L2: qwen_score = (direct − 1) / 4           │
        │  L3: XGBoost on 18-dim fusion (>20 rated)    │
        └───────────────────────┬──────────────────────┘
                                ▼
        ┌──────────────────────────────────────────────┐
        │ STORE EVERYTHING in SQLite — every processed  │
        │ listing is persisted regardless of score     │
        └───────────────────────┬──────────────────────┘
                                ▼
                  score >= 3.5 AND not user_rated ?
                    │ yes                 │ no
                    ▼                     ▼
        ┌───────────────────────┐  (silent: stays in DB
        │ ntfy.sh alert         │   as training data;
        │ "Apartment Match      │   rated re-pushes are
        │  (x.xx/5)" + warnings │   never re-alerted)
        └───────────┬───────────┘
                    ▼
        ┌──────────────────────────────────────────────┐
        │ Feedback: rate.py --id N --score 4            │
        │   [--bathroom 1-5] [--comment "..."]          │
        │ → consolidate preference bullets (English)    │
        │ → > 20 ratings: retrain head + probe AND      │
        │   rescore all unrated listings                │
        └──────────────────────────────────────────────┘
```

Two ingestion modes share the same `finalize_listing` pipeline: **live mode** (`python main.py`, direct egress or PC-devtunnel proxy) and **relay/incoming mode** (`python main.py --incoming`, what `scripts/run_incoming.sh` + the 30-min systemd timer run: git pull the relay's committed payloads, then process locally).

---

## 3. SQLite Database Schema (`data/apartments.db`)

Single local SQLite database (WAL). The DDL below is the initial schema; **source of truth is `src/database.py`**. Columns added after the initial release arrive via idempotent, fail-soft `ALTER TABLE` migrations: `database._EXTRA_COLUMNS` (listings — incl. `is_duplicate`, `image_status`, `text_only_notified`, `heuristic_score`, `qwen_score`, `dino_visual_score`, **`bath_model_score`**, `days_on_market`, whose one-shot backfill runs when the column is added) and `_IMAGE_EXTRA_COLUMNS` (listing_images — `is_bathroom`). Full field rationale: `docs/data-maxification.md`.

```sql
CREATE TABLE IF NOT EXISTS listings (
    listing_id TEXT PRIMARY KEY,            -- post_id
    title TEXT,
    price INTEGER,                          -- NT$/month
    price_unit TEXT,
    url TEXT,
    status TEXT,                            -- open / closed
    is_active BOOLEAN DEFAULT TRUE,
    is_duplicate BOOLEAN DEFAULT FALSE,     -- DINOv3 group-cosine dup of a stored listing

    -- Denormalized canonical fields (API-first, scraper fallback)
    region TEXT, section TEXT, address TEXT,
    lat REAL, lng REAL,
    community_name TEXT, community_id INTEGER,
    layout TEXT, area REAL, floor TEXT, shape TEXT, kind_name TEXT,
    deposit TEXT, rent_per REAL, rent_per_unit TEXT,
    browse_count INTEGER, refresh_time TEXT,
    days_on_market REAL,                    -- age (days) snapshot at ingest (parse_days_on_market); NULL = never parsed
    tags JSON, contain_cost JSON,
    social_house BOOLEAN,                   -- 社宅 (social housing) flag
    facilities JSON,                        -- fridge/washer/AC/pet policy/etc.

    -- Zero-loss raw captures
    raw_search JSON,                        -- full search item (photoList, video, surrounding, ...)
    raw_metadata JSON,                      -- full rent-detail data{}
    scraper_raw JSON,                       -- 591scraper DOM fallback
    description TEXT,                       -- remark.content (API) or scraper desc
    image_urls JSON,
    image_paths JSON,                       -- local .webp paths

    -- Qwen Extracted Features
    qwen_warnings JSON,                     -- English, e.g. ["4th floor walk-up", "Elec $6/kWh"]
    qwen_vision_flags JSON,                 -- e.g. {"has_bathroom_img": true, "shower_sink_combo": false, ...}
    qwen_direct_score REAL,                 -- 1.0 to 5.0 native Qwen score (cold-start score)
    qwen_score REAL,                        -- Layer 2 normalized: (qwen_direct_score - 1) / 4, 0.0-1.0
    dino_visual_score REAL,                 -- Layer 1 scalar 0.0-1.0 (centroid cosine / Ridge probe)

    -- Feature Vectors & scores
    dino_embedding BLOB,                    -- mean-aggregated float32 (768-dim); raw input to Layer 1
    predicted_score REAL,
    score_source TEXT,                      -- 'qwen' | 'xgboost'
    heuristic_score REAL,                   -- Stage-3 penalty engine, baseline 100 (591research.md §4)
    bath_model_score REAL,                  -- bathroom probe 1-5; 0.0 = confirmed-absent OR no evidence (NULL only pre-scoring)

    -- Hybrid relay mode (README "Hybrid PC-proxy mode")
    image_status TEXT DEFAULT 'pending',    -- pending → completed | failed | skipped
    text_only_notified BOOLEAN DEFAULT FALSE,  -- anti-spam flag for the offline proxy alert

    -- Active Learning Feedback
    user_rated BOOLEAN DEFAULT FALSE,
    user_score REAL,                        -- Overall rating (1.0 to 5.0)
    bathroom_score REAL,                    -- Bathroom score (1.0 to 5.0); NULL until first rated
    user_comments TEXT,                     -- User + partner raw notes

    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS listing_images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    listing_id TEXT NOT NULL REFERENCES listings(listing_id),
    ordinal INTEGER,                        -- 0-based photo order
    image_url TEXT, image_path TEXT,        -- path to .webp
    dino_embedding BLOB,                    -- per-image float32 (768-dim)
    is_bathroom INTEGER,                    -- Qwen label: 1 bathroom / 0 not / NULL unlabelled
    UNIQUE(listing_id, ordinal)
);
CREATE INDEX IF NOT EXISTS idx_listing_images_lid ON listing_images(listing_id);

CREATE TABLE IF NOT EXISTS dynamic_preferences (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt_bullet_list TEXT,                -- Current synthesized prompt bullet points
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS relay_state (
    listing_id     TEXT PRIMARY KEY,        -- per-listing payload dedup gate
    payload_sha256 TEXT,                    -- unchanged payloads skipped on both sides
    processed_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

### Image Storage Pipeline (standardized)
- Fetch images by stripping the 591 CDN resize suffix (e.g. `!510x400.jpg`) from `photoList`; in PC-devtunnel proxy mode the CDN 403s original URLs, so `src/utils/image_queue.py` appends the `PROXY_IMAGE_SUFFIX` resize variant (default `!fit.1000x.water2.jpg`) instead.
- Re-encode every downloaded image to **WebP, quality=85** (Pillow) and store at `data/images/{listing_id}/{ordinal:02d}.webp`; relay-mode payloads stage under `data/incoming/images/`.
- WebP q85 keeps ~visual fidelity for Qwen-VL analysis and DINOv3 feature extraction while cutting disk usage roughly 40–70% vs JPEG originals.
- Per-image download/encode failures are non-fatal; the listing is still stored with whatever images succeeded. Downloads are capped at `MAX_IMAGE_BYTES` (20 MB) and validated by `ingestion._valid_webp`.

---

## 4. Subsystem Implementations

### Component 1: Ingestion — search, hard filters, fallback, relay (`src/ingestion.py`)

**Query configuration is env-driven** (no hardcoded regions or price bands):

| Env var | Default | Meaning |
| --- | --- | --- |
| `X591_QUERIES` | — | `"region:section,section;region2:section"` pair list (preferred) |
| `X591_REGION` / `X591_SECTION` | — | legacy single-query form |
| `X591_KINDS` | `獨立套房,分租套房` | comma-separated kind names; the BFF API takes one kind int per call, so kinds fan out into separate searches (`X591_KIND` = legacy single kind) |
| `X591_PRICE_STR` | `11000_18000` | search price band |
| `X591_FIRST_PAGES` | `1` | pagination depth per query |
| `HARD_PRICE_MIN` / `HARD_PRICE_MAX` | `11000` / `18000` | hard-gate bounds |
| `HARD_MIN_AREA_PING` | `6.0` | minimum area in ping |
| `ENFORCE_HARD_FILTERS` | `1` | `0`/`false`/`no` disables the gate |

`fetch_raw_listings(fixtures=False, limit=-1)` returns `[{"raw_search": item, "raw_metadata": data|None, "detail_failed": bool}]`: it resolves region/section/kind IDs via `constants591` maps, pages through `Client591.search_rent` (dedup by id across queries), then fetches `get_rent_detail` per listing with 0.5–2.0 s jitter; a failed detail fetch sets `detail_failed=True` and continues (fail-soft). `--fixtures` mode replays `external/mcp-591/tests/fixtures` for fully offline E2E.

**Search vs. gate reconciliation:** `_warn_search_gate_conflicts()` logs once per fetch startup when `X591_PRICE_STR` bounds or `X591_KINDS` disagree with the hard gate (`HARD_PRICE_MIN/MAX`, `ACCEPTED_KIND_NAMES`) — a search wider than the gate wastes relay payloads on guaranteed drops, a narrower one hides listings the gate would accept. Mismatch is non-fatal.

**Hard filters** — `passes_hard_filters(listing) -> (keep: bool, reasons: list[str])` drops a listing when any of:
- price is falsy or outside `[HARD_PRICE_MIN, HARD_PRICE_MAX]`;
- area is known and `< HARD_MIN_AREA_PING` (unknown area never drops);
- `kind_name` is known and not in `ACCEPTED_KIND_NAMES` (unknown kind never drops);
- the description+tags blob contains any `COOKING_PROHIBITIONS` string (e.g. 嚴禁開伙);
- `GENDER_RESTRICTION_RE` (`(?<!不)限[男女]|(?<!不)[男女](?:性|生)?限`) matches the gender field or the title+body blob.

The **same gate runs on both sides**: relay (`dump_relay_payloads` in GitHub Actions) and incoming (`process_listing` / `run_incoming`). Change one and payloads mismatch.

**Normalization & fallback:** `normalize_listing(raw_search, raw_metadata, detail_failed=False)` produces the canonical dict (price, area, kind_name, floor, tags, contain_cost, facilities, `social_house`, `days_on_market` via the stdlib-only `src/refresh_age.py` parser). `scraper_fallback(listing_id)` (DrissionPage) runs **only** when description or image URLs are missing; `apply_scraper` fills blanks only. `download_images(listing_id, urls, placeholder=False)` fetches, re-encodes to WebP q85, and returns per-image rows; individual failures are non-fatal.

**Relay path:** `dump_relay_payloads` + `_relay_main(argv)` is the GitHub Actions entrypoint (`.github/workflows/scrape_relay.yml`, cron tiers 15 min / hourly / 3 h per `docs/591research.md` §5). It commits raw payloads + WebP to `data/incoming/` (`auto(ingest): ... [skip ci]`). Idempotency is per-listing `payload_sha256` + the `relay_state` table; both sides skip unchanged payloads. The relay runner installs `requirements.txt` only.

---

### Component 2: Active Check & Multi-Image DINOv3 Deduplication (`src/deduplication.py`, `src/utils/health_check.py`)

Before expensive visual passes, verify availability and skip re-uploaded properties.

#### Feature Extractor: Meta DINOv3 (`dinov3-vit-base`)

The extractor is **Meta DINOv3 ViT-B/16** (`facebook/dinov3-vitb16-pretrain-lvd1689m`, self-supervised LVD-1689M pretraining), loaded via Hugging Face `transformers` (`AutoModel` / `AutoImageProcessor`). Weight resolution is offline-first (`_model_source()`): `DINOV3_MODEL_PATH` override → staged `models/dinov3_cache/facebook_dinov3-vit-base` (must contain `config.json` + `model.safetensors`) → HF hub fallback into the `DINOV3_CACHE` dir. CUDA is used **only when available** (`torch.cuda.is_available()`); CPU is the normal path in tests/CI.

**Why DINOv3 over DINOv2:**

- **RoPE positional embeddings** replace learnable absolute positions — resolution-independent attention with higher spatial detail recognition (exact fixture/room placement matters when deciding whether two photos show the same bathroom).
- **Register tokens + improved dense patch features** — better preservation of fine texture and layout cues across bathroom/layout photos, which sharpens the per-image cosine signal that the group-average dedup formula consumes.
- **Same vector contract** — ViT-B/16 still emits a 768-dim L2-normalized float32 CLS embedding, so the SQLite BLOB schema is unchanged (the XGBoost head consumes the Layer-1 compressed `dino_visual_score`, not the raw embedding).

#### Group Cosine Similarity Formula

For listing image embedding set $A$ and existing database listing image set $B$:

$$\text{Group Similarity}(A, B) = \frac{1}{\vert{}A\vert}\sum_{a \in A} \max_{b \in B} \frac{\vec{a} \cdot \vec{b}}{\Vert{}\vec{a}\Vert\,\Vert{}\vec{b}\Vert}$$

#### Behavioral contract

- `embed_paths_batch(paths)` / `embed_image_rows(rows)` → ordinal-keyed `{ordinal: vec}` (failed photos absent, never zero-filled); `embed_image(path)` → single L2-normalized float32 CLS or `None`.
- `find_duplicate(new_vecs, baseline, threshold=0.95) -> (bool, listing_id|None)`: per new photo take max cosine against the stored listing's vectors, average over the new photos, and flag a duplicate when the group average `>= threshold` (default `DEDUP_THRESHOLD` env in `main.py`, 0.95).
- The baseline is built from **active listings only** (`database.get_all_images(conn, active_only=True)`), so a re-posted expired unit is evaluated fresh instead of matching its delisted twin; a listing's own vectors are excluded from its baseline (same-run twins, e.g. consecutive post ids).
- Duplicates are stored (`is_duplicate=1`, mean-aggregated embedding via `aggregate_embedding`) and skip the vision pass entirely; `replace_images(..., preserve_labels=True)` keeps prior bathroom verdicts.
- **Liveness is fail-open:** `health_check.is_listing_active(url_or_payload)` returns `False` only on positive delisting evidence (HTTP 404/410, `DELISTED_MARKERS` DOM strings, dead status values, or an explicit `is_active=False` payload). Unreachable URLs / transport errors are treated as **active** — a transient network failure is not evidence of delisting.

---

### Component 3: Vision & Text Parsing — Qwen3.8 Flash Next Vision (`src/vision_llm.py`, `src/dynamic_prompt.py`)

The LLM call uses a **Two-Tier System Prompt**: an immutable `BASE_SYSTEM_PROMPT` (structured JSON only) plus dynamic preference bullets (updated from user feedback).

- **Prompt assembly:** `dynamic_prompt.get_bullets(conn)` reads the latest row from `dynamic_preferences` via `database.get_latest_preferences`, falling back to `vision_llm.DEFAULT_BULLETS` (bathroom-first priority, private-bathroom confirmation, desk-for-two rule, no couch/TV warnings); `construct_full_prompt(bullets)` appends them to the base prompt. No raw SQL outside `src/database.py`.
- **Base prompt contract:** English-only `qwen_warnings`, five `vision_flags` (`has_bathroom_img`, `shower_sink_combo`, `drainage_risk`, `has_kitchen_sink`, `has_exterior_window`), and `qwen_direct_score` (1.0–5.0). Verification rules are **soft constraints — warn, never silently reject** (bathroom privacy unconfirmed, no window, rooftop addition, cooking policy, uncertainty policy). An independent bathroom-quality estimate in the user message is treated as a second opinion (low `<3` → defect + warning; high `>=4` → positive evidence). The legacy emitted key `predicted_score` is still accepted by the parser for old payloads.
- **Env knobs:** `OLLAMA_BASE_URL` (default `http://localhost:11434`), `OLLAMA_MODEL` (default `qwen3.8-flash-next-vision:latest`), `VLM_ATTEMPTS=3`, `VLM_IMAGE_MAX_SIDE=1024`, `VLM_MAX_IMAGES=8`.
- **Bathroom-priority photo selection:** `_bathroom_priority_paths(image_rows)` puts `is_bathroom==1` photos first (relative order preserved), fills remaining budget with the earliest non-bathroom photos, capped at `VLM_MAX_IMAGES` — otherwise a bathroom photo 591 appended last would be dropped and the model would score the bathroom blind.
- **Message building:** `build_messages` sends the listing facts JSON (title, description, layout, area, floor, shape, tags, contain_cost, facilities, social_house, deposit, rent_per) + base64 images; the bathroom-quality hint line is appended **only** when the probe score is truthy and `listing["bath_hint_ok"]` — a degenerate (collapsed) probe never injects noise, and `bath_model_score=0.0` is falsy so "no evidence" suppresses the hint.
- **Parsing:** `parse_json` strips code fences and extracts a balanced `{…}` block with **string-literal-aware** brace matching (a `\"` inside a string value must not end the string; inner braces in values don't truncate). `validate_analysis` accepts numeric strings (`"4.5"`), rejects bools/None/NaN/Inf, clamps the score to [1,5], merges flags over `_DEFAULT_FLAGS`, and coerces warnings to `list[str]`.
- **Fail-soft:** `analyze_listing` never raises into the batch: it retries up to `VLM_ATTEMPTS` exchanges with a correction note on malformed/invalid JSON, then makes ONE final text-only attempt (listing facts, no images) before returning `None`. What `None` costs depends on the path: in **live mode** `finalize_listing` returns `failed` *before* any DB write (nothing is stored; the listing is retried next run), while in **relay/incoming mode** the row was already stored in Phase 1 without vision scores and the self-heal pass (`get_completed_unscored`) re-feeds it on a later run.
- **Feedback consolidation:** `consolidate_preferences(current_bullets, feedback)` is a text-only Qwen call that forces **English bullets**, parses only lines starting with `-`/`*`/`•` (never promotes prose), keeps at most 7 bullets, and returns `current_bullets` unchanged on any failure.

---

### Component 4: Scoring Engine — 3-Layer Preference Fusion

**Layer 1 — Visual Preference Engine** (`src/visual_preference.py`): compresses the 768-dim DINOv3 embedding into a single normalized scalar `dino_visual_score` (0.0–1.0).

* **Phase 1 — Cold Start (≤ 20 labeled listings):** cosine similarity between the listing embedding and the mean embedding ($\vec{V}_{\text{liked}}$) of liked listings (`user_score >= LIKED_MIN_SCORE=4.0`), clipped to [0,1]. Avoids parameter overfitting while data is scarce.
* **Phase 2 — Matured Model (> 20 labeled listings):** closed-form **Ridge linear probe** on the raw 768-dim vectors (regression target $(\text{user\_score}-1)/4$, output clipped to [0,1]). Weights persist to `models/dino_probe.npz` (`DINO_PROBE_PATH`; ridge strength `DINO_PROBE_ALPHA`, default 0.01, must be strictly positive — a zero alpha makes the system exactly singular and LAPACK returns garbage rather than raising).
* **Fail-soft scoring:** `VisualScorer.score(vec)` — probe missing → fit; fit failing → warn once and return the neutral 0.5 (never crash a batch); `save_probe` OSError → keep serving in-memory. Module helper `compute_visual_score(conn, vec)` is the single entry used by the pipeline.
* **Out-of-fold values:** `cross_fitted_values(rows)` returns leave-one-out probe predictions; these (not in-sample outputs) are the Layer-1 column the XGBoost head trains on (see below).

**Layer 2 — Textual Preference Memory** (Component 3): Qwen's `qwen_direct_score` (1–5) is normalized to `qwen_score = (qwen_direct_score - 1) / 4` (0.0–1.0).

**Bathroom layer** (`src/bathroom_detect.py` + `src/bathroom_probe.py`):

* `bathroom_detect.detect_flags(image_paths)` labels each photo with a cheap JSON-only Qwen call (`BATH_DETECT_CHUNK=8` photos/chunk) → `listing_images.is_bathroom` **tri-state: 1 = bathroom, 0 = not, NULL = never classified**. `detect_chunk` *raises* when no image in a chunk could be read or the reply lacks `bathroom_indices` — infrastructure failures must not be recorded as an authoritative "no bathroom".
* `bathroom_probe` ridge-maps pooled bathroom-photo DINO embeddings to `listings.bath_model_score` on a 1–5 scale (`probe_value` maps to [1,5]; `0.0` covers both "detection confirmed no bathroom" and "no evidence at all" — it never reports a bad 1/5 for the no-evidence case). Tunables: `BATH_PROBE_ALPHA_HEAVY=0.05`, `BATH_PROBE_ALPHA_SOFT=0.01` (switch at `BATH_PROBE_SOFT_N=30` rated rows), `BATH_PROBE_MIN_RATED=10`, `BATH_SIM_MIN=0.30`, `BATH_PROBE_PATH` (default `models/bathroom_probe.npz`).
* **Coverage decides authority:** Qwen's bathroom verdict is used only when every photo with an embedding carries a label (`main.finalize_listing` `bath_covered`, computed from labels on the rows — not from whether detection ran this round; a partial run leaves positions absent and the centroid fallback stays eligible). `predict_listing(conn, photo_vecs, centroid, photo_indices=...)` scores only confirmed-bathroom positions when covered.
* **Cross-fitting:** `bathroom_probe.cross_fitted_values(conn)` returns `{listing_id: 1-5}` leave-one-out predictions (None when rated rows `< BATH_PROBE_MIN_RATED` or per-dim variance is degenerate — callers keep stored values and warn). The XGBoost head trains on these out-of-fold values, mirroring Layer 1.
* **Stamps & degeneration gate:** `train_and_save` writes weights/bias/`n_trained`/`alpha`/`train_id` atomically; `is_degenerate(conn)` gates the vision-prompt hint so a collapsed probe never injects noise; seed/retrain via `scripts/backfill_bathrooms.py` (`--rescore`, `--clear-unsupported`).

**Layer 3 — Feature Fusion & XGBoost Regressor** (`src/scoring.py`):

* **Cold-Start Phase (≤ `RATED_THRESHOLD=20` rated):** `predicted_score = qwen_direct_score` (`score_source='qwen'`); Layer 1 still computes and stores `dino_visual_score` via centroid.
* **Supervised Phase (> 20 rated):** `XGBRegressor(max_depth=3, n_estimators=50, lr=0.1)` trained on `user_score` over the compressed fusion vector, persisted to `models/xgboost_head.json` (`XGB_MODEL_PATH`), prediction clamped to [1.0, 5.0]:

```text
X = [dino_visual_score, qwen_score,
     has_bathroom_img, shower_sink_combo, drainage_risk, has_kitchen_sink,
     has_exterior_window, has_warnings,
     log1p(price), area_ping, price_per_ping, floor_num,
     HIGH_ELEC_FEE, MANUAL_TRASH, NO_PETS, ELEC_EXTRA_HIGH_COST,
     log_days_on_market, bath_model_score]      # scoring.FEATURE_NAMES (18 dims)
```

* Layer-1 (`dino_visual_score`) enters the training matrix as an **OUT-OF-FOLD** value (`visual_preference.cross_fitted_values`): the Ridge probe is fit on exactly the rows the head trains on, so its in-sample output is a near-perfect predictor of `user_score`; training on it hands XGBoost all its gain from one column and starves the other 17 features. Same principle for `bath_model_score` (bathroom probe cross-fitted values).
* `log_days_on_market` is a snapshot taken at ingest (`ingestion.normalize_listing` → `parse_days_on_market` in stdlib-only `src/refresh_age.py`); **-1.0 is the "never parsed" sentinel** and is distinct from 0.0 (brand new). `price_per_ping` and `floor_num` use **-1.0 sentinels** when unknown (a fake 0.0 would sit inside the real distributions). `bath_model_score` enters via `normalize_bath` (1-5 → /5); 0.0 covers both "detection confirmed no bathroom" and "no evidence at all".
* **Identity stamps & staleness:** the head is stamped with `feature_version="2"`, `feature_names_sha`, `feature_width`, the Layer-1 probe's `train_id`/`alpha`/`n_trained`, and the bathroom probe's `train_id`/`n_trained`; `dino_probe.npz` / `bathroom_probe.npz` carry their own `alpha`/`n_trained`/`train_id`. `_head_is_stale` retrains on **any** disagreement (including a restored head/probe pair from different generations, so they can never be served mismatched). A head stamped *without* a bathroom-probe identity stays fresh — no endless retrain loop while bathroom labels are below `BATH_PROBE_MIN_RATED`.
* **Collapse guards:** `check_score_health(conn)` is a read-only guard run **once per incoming run** (after the vision loop, gated on any listing stored or duplicated this run) (`_MIN_COLLAPSE_SAMPLES=20`, `_MIN_SCORE_SPREAD=0.05`, `_MIN_SCORE_DISTINCT_RATIO=0.10`, `_MIN_COLLAPSE_STD=1e-12`); `rate.py`'s rescore path carries its own guard (≥10 rated rows that also carry a predicted_score, and |mean(user_score) − mean(predicted_score)| > 1.5 → warn "possible degenerate probe").
* The raw 768-dim embedding is never concatenated into the XGBoost vector; every stage fails soft (probe/model load failures fall back to the liked centroid / Qwen score; `predict_score` catches all exceptions → `(qwen_direct, 'qwen')`).

---

### Component 5: Push Notifications (`src/notifier.py`)

**Match alerts** — `send_ntfy_alert(listing, predicted_score=None, threshold=3.5, proxy=None) -> bool`:

* Sends only when `predicted_score >= threshold` (default `SCORE_THRESHOLD=3.5`, env-overridable); returns `False` on any failure — **never raises into the pipeline**.
* Body: one-line summary, then `NT${price}/mo | Rating {score:.2f}/5 (XGBoost|vision) | heuristic {n}/100 | posted {age}`, then `⚠️ {warnings joined by " | "}` (or "No major issues"), then the 591 URL.
* **All user-facing text is English.** Legacy Chinese DB rows are translated through the fixed `notifier._WARN_EN` table; `_posted_en` renders 591 relative-age text (`N 分鐘/小時/天/週前`, `M月D日`) in English.
* **Headers are ASCII/latin-1-safe** via `_header_safe` (ntfy rejects non-latin-1 header bytes): the title is `Apartment Match ({score:.2f}/5 ...)` — score rendered with 2 decimals, never `★`.
* Proxy routing: `_post(message, headers, proxy=...)` — ntfy.sh is blocked from the GPU server directly, so alerts ride the PC devtunnel when `PROXY_URL` is set and reachable; tunnel-first, then direct fallback, best-effort `False` when both fail. ntfy POSTs pass **no** `verify=` — CA verification is always on — so a devtunnel MITM cert fails TLS and the alert falls through to direct egress; `PROXY_SSL_VERIFY=1` governs only the image fetches (`src/utils/image_queue.py`) and the proxy/rank probes, not ntfy.

**Proxy-request alerts** — `send_proxy_request_alert(pending_count, proxy=None) -> bool`: when an incoming-mode run finds the proxy/network unavailable, it asks the user to power on the PC and start the devtunnel (port 8999) so queued listing images can be fetched (`Priority: high`). Anti-spam: fires at most once per pending batch via the `text_only_notified` flag, which is re-armed only when a CHANGED payload is re-ingested (Phase 1 calls `database.reset_text_only_notified`; unchanged payloads are skipped via `relay_state`/`payload_sha256`).

---

### Component 6: User Feedback & CLI (`rate.py`)

Users enter partner ratings and text comments through a thin CLI; **all DB access goes through `src/database.py`** (no raw SQL in `rate.py`):

* **Interface:** `python rate.py --id N --score 4 [--bathroom 1-5] [--comment "..."]`.
* **Validation:** `--bathroom` defaults to **None** (not 3.0). Ratings must be finite and within [1.0, 5.0] or the process exits 2 (argparse `type=float` happily accepts `nan`/`inf`, so validation lives in `_validate_rating`).
* **Write:** `database.rate_listing(conn, listing_id, score, bathroom=None, comment="")` sets `user_rated=1`, `user_score`, `user_comments`, and `bathroom_score=COALESCE(?, bathroom_score)` — a re-rating with no `--bathroom` **preserves the prior label**, and a first rating without one leaves it NULL (a fabricated default would poison probe training).
* **Feedback → prompt:** a non-empty comment triggers `dynamic_prompt.update_preferences` (Qwen consolidation into ≤7 English bullets, Component 3).
* **Retrain + rescore:** when `database.get_rating_count(conn) > RATED_THRESHOLD` (20 — strictly past, matching the `<=` qwen-fallback gate in `scoring.predict_score`), `scoring.train_and_save(conn)` retrains the XGBoost head **and** the Layer-1 probe (bathroom probe cross-fit values included), then `scoring.score_all_unrated(conn)` rescores the entire unrated backlog with the new head. A fail-soft collapse guard compares the human-rated mean against the predicted mean over ≥10 rated rows **that also carry a `predicted_score`** (rows rated before any scoring run have NULL `predicted_score` and are excluded — coercing them to 0.0 would fabricate divergence), warning when they diverge by more than 1.5 ("possible degenerate probe; inspect models/").
* **Rating comments triage** (which feedback is deterministic code vs. dynamic prompt) is documented in `docs/feedback-triage.md`; triage happens in-chat, not in `rate.py`.

---

## 5. Repository Structure Layout

```text
rent591-scout/
├── main.py                      # Execution loops: live run / --incoming relay mode / --train
├── rate.py                      # CLI feedback (ratings + comments → retrain + rescore)
├── pyproject.toml               # Heavy deps (torch, transformers, xgboost, DrissionPage); uv .venv
├── requirements.txt             # Relay-runner-only deps (requests + Pillow) — never add torch
├── src/
│   ├── ingestion.py             # Search queries, hard filters, normalize, relay payload dump
│   ├── client591.py             # Vendored mcp-591 Client591 (MIT)
│   ├── constants591.py          # Vendored region/section/kind ID maps
│   ├── refresh_age.py           # 591 age-text parser (stdlib-only; keeps relay import graph light)
│   ├── database.py              # SQLite DDL, idempotent migrations, upserts, sample queries
│   ├── deduplication.py         # DINOv3 embeddings + group-cosine dedup (>= 0.95)
│   ├── visual_preference.py     # Layer 1: liked centroid / Ridge probe -> dino_visual_score (cross-fit)
│   ├── bathroom_detect.py       # Qwen photo classifier -> listing_images.is_bathroom (tri-state)
│   ├── bathroom_probe.py        # Bathroom Ridge probe -> bath_model_score (cross-fit, degeneration gate)
│   ├── vision_llm.py            # Qwen vision (Ollama) wrapper, prompt building, JSON parse/validate
│   ├── scoring.py               # Layer 3: fusion vector, router, XGBoost head, collapse guards
│   ├── notifier.py              # ntfy.sh publisher (ASCII headers, proxy routing, English text)
│   ├── dynamic_prompt.py        # Preference bullet manager (get/build/update)
│   └── utils/
│       ├── proxy_check.py       # is_proxy_available / network_available probes
│       ├── health_check.py      # Fail-open listing liveness probe
│       ├── image_queue.py       # Pending-image drain (relay mode, PROXY_IMAGE_SUFFIX variants)
│       └── gdrive_backup.py     # Google Drive backup snapshots (build_zip/upload/prune)
├── scripts/
│   ├── run_incoming.sh          # git pull --ff-only + --incoming (what the systemd timer runs)
│   ├── run_scheduler.sh         # No-systemd alternative cadence
│   ├── backfill_vision.py       # Resumable Qwen re-run after prompt changes (~200 s/listing)
│   ├── backfill_bathrooms.py    # Bathroom label seeding + --rescore / --clear-unsupported
│   ├── backup.py                # Snapshot DB + model heads -> data/backups/
│   ├── purge_noncompliant.py    # Deletes non-compliant rows (run backup.py first)
│   ├── bootstrap.py             # Fresh-machine setup
│   ├── ai_audit.py              # ML audit helper
│   ├── rank_unrated.py          # Unrated backlog ranking
│   └── systemd/                 # rent591-incoming.{service,timer} (30-min cycle) + gdrive timers
├── tests/                       # Offline suite (fixture replay, mocked Ollama/ntfy/proxy)
├── .github/workflows/
│   ├── ci.yml                   # Light deps only (never torch): ruff + pytest
│   └── scrape_relay.yml         # Cron relay scraper (tiers 15 min / hourly / 3 h)
├── data/                        # apartments.db (WAL), images/, backups/; incoming/ is relay-committed
├── models/                      # xgboost_head.json, dino_probe.npz, bathroom_probe.npz, dinov3_cache/
├── external/                    # Vendored mcp-591 + 591scraper (gitignored)
└── docs/                        # 591research, feedback-triage, rent591-network-access,
                                 # data-maxification, gdrive-backup, ml-rework-audit-2026-10-05
```

`data/*` (except `data/incoming/`), `models/`, and `external/` are gitignored but required locally; model heads auto-retrain from the DB. Only the DB holds non-re-derivable data (ratings/comments, `dynamic_preferences`, DINOv3 embeddings of soon-delisted photos).

---

## 6. Execution Loops (`main.py`)

### Live mode (`python main.py [--fixtures] [--limit N] [--no-notify]`)

1. **Query:** `ingestion.fetch_raw_listings()` collects listings for the env-driven region/section/kind/price queries (fixture replay with `--fixtures`).
2. **Skip stored:** listings already in the DB are skipped via `database.get_listing_ids(conn)` — the live pass has no change detection; content-change re-pushes are the relay's `payload_sha256` job.
3. **Normalize + hard-filter:** `normalize_listing` then `passes_hard_filters`; drops are logged with reasons and never stored.
4. **Dedup baseline:** built from **active** listings only (`get_all_images(conn, active_only=True)`).
5. **Active check:** payload `is_active` plus `health_check.is_listing_active(url)` — **fail-open** (only positive delisting evidence marks a listing inactive; probe errors assume active).
6. **Scraper fallback:** only when description or image URLs are missing; `apply_scraper` fills blanks only.
7. **Images:** `download_images` (WebP q85; per-image failures non-fatal).
8. **`finalize_listing` — dedup:** embed photos → `find_duplicate` against the baseline (group cosine **>= 0.95**, self excluded). A duplicate is stored with `is_duplicate=1` + aggregated embedding, `replace_images(preserve_labels=True)`, and **skips vision entirely** (outcome `duplicate`).
9. **Bathroom layer:** `bathroom_detect.detect_flags` labels every photo (`is_bathroom`); the bathroom probe scores confirmed-bathroom positions when coverage is complete (`bath_covered`), and `is_degenerate` gates the vision-prompt hint.
10. **Vision:** `analyze_listing` with bathroom-priority photo order (`_bathroom_priority_paths`); total failure → outcome `failed` (fail-soft).
11. **Score:** Layer 1 `compute_visual_score`; Layer 3 `predict_score` (Qwen direct when ≤ 20 ratings, XGBoost on the fusion vector when > 20, clamped [1,5]); the heuristic penalty score (baseline 100, `591research.md` §4) is computed alongside and stored.
12. **Store (always, before any notify):** `upsert_listing` + `replace_images(preserve_labels=True)` + same-run baseline update. **Every processed listing is persisted regardless of score.**
13. **Notify (after store):** only when `predicted_score >= SCORE_THRESHOLD` (3.5) **and** the listing is not `user_rated` — rated re-pushes are training data, not alert targets. Notification failure never affects the stored outcome.

### Relay/incoming mode (`python main.py --incoming`, systemd timer every 30 min)

* **Phase 1 — text-only (always runs):** consume `data/incoming/` payloads. Per-payload `relay_state`/`payload_sha256` skip; hard filters; liveness probe from the payload (no network); image rows staged under `data/incoming/images/` and gated by `_valid_webp`; `image_status` set to `pending`/`completed`/`failed`/`skipped`; `replace_images(preserve_labels=True)`; `mark_relay_processed`. Listings without usable images stay `pending` (never crash).
* **Phase 2 — images:** proxy mode when `PROXY_URL` is set (`proxy_check.is_proxy_available`), otherwise direct egress (`proxy_check.network_available`). Online → `image_queue.process_pending_images` drains the queue and runs `finalize_listing` on completed listings; offline → `send_proxy_request_alert` once (`text_only_notified` anti-spam) and listings stay `pending`.
* **Self-heal:** `database.get_completed_unscored` re-feeds stored listings whose images completed later, so text-only listings still get the full vision pipeline.
* **Health:** once per run -- after the vision loop, gated on any stored/duplicate listing -- `scoring.check_score_health(conn)` runs the read-only collapse guard.

### CI & relay

`.github/workflows/ci.yml` installs light deps only (pytest/ruff/numpy/xgboost/Pillow/requests — never torch; real-DINOv3 tests self-skip without staged weights) and runs ruff + the offline test suite. `.github/workflows/scrape_relay.yml` runs the relay scraper on cron tiers (15 min / hourly / 3 h, `docs/591research.md` §5), commits raw payloads + WebP to `data/incoming/`, and is idempotent via `payload_sha256`/`relay_state`. Repo var `RELAY_SKIP_IMAGES=true` = text-only relay (the 591 image CDN 403s datacenter runner IPs).