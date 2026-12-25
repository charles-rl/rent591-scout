# 591-mcp-vision

Automated, Active Learning-driven rental monitor for Rent591 (`rent.591.com.tw`).
Combines API ingestion (mcp-591), browser fallback scraping (591scraper), local
DINOv3 image embeddings for deduplication, a local Qwen3.8 Flash Next vision LLM (Ollama),
an XGBoost scoring head, and ntfy.sh push notifications.

## Credits & License

This project was conceived, designed, and is maintained by **Charles A. Sosmeña**
(GitHub: [`charles-rl`](https://github.com/charles-rl)). If you find it useful and
reuse or adapt it anywhere, a credit back would be sincerely appreciated — please
keep this notice and the [LICENSE](LICENSE) file intact. Thank you!

It proudly stands on the shoulders of these open-source projects:

- **[asgard-ai-platform/mcp-591](https://github.com/asgard-ai-platform/mcp-591)** — MIT License,
  Copyright (c) 2026 Asgard AI Platform. Fast API-based ingestion; `src/client591.py` and
  `src/constants591.py` are vendored from it.
- **[ceshine/591scraper](https://github.com/ceshine/591scraper)** — MIT License,
  Copyright (c) 2021 CeShine Lee. Browser-driven DOM fallback scraper (`external/591scraper`).
- **[Meta DINOv3](https://github.com/facebookresearch/dinov3)** (`facebook/dinov3-vitb16-pretrain-lvd1689m`) — image embeddings.
- **Qwen** vision/language models (Alibaba Qwen Team), served locally via **Ollama**.
- **[DrissionPage](https://github.com/g1879/DrissionPage)** — headless browser automation.
  Note: DrissionPage uses a custom **non-commercial** license; commercial use requires the
  author's permission (this repo's own MIT license does not override that).

This repository's own code is released under the **MIT License** (see [LICENSE](LICENSE));
all third-party components remain under their respective licenses.

## Architecture

```
Ingestion (mcp-591 API → 591scraper DOM fallback)
   → WebP images (quality=85)
    → DINOv3 group-cosine dedup (≥0.95, 768-dim ViT-B/16 CLS embeddings from models/dinov3_cache, offline-capable)
   → Qwen3.8 Flash Next vision + text JSON analysis (Base + Dynamic prompt)
   → Score (Qwen direct ≤20 ratings | XGBoost >20 ratings)
   → ntfy.sh push if score ≥ 3.5 (via PC devtunnel when online, see hybrid mode)
   → SQLite storage + CLI feedback → dynamic preference prompt retrain
```

### GitHub Actions cron relay (firewall workaround)

The GPU server's egress firewall blocks `rent.591.com.tw` / `bff-house.591.com.tw` /
`ntfy.sh` but whitelists `github.com`. Scraping is therefore offloaded to GitHub's
cloud runners (`.github/workflows/scrape_relay.yml`, every 30 min + manual dispatch):

```
GitHub runner (can reach 591)                    GPU server (591 blocked)
  python -m src.ingestion --output-dir data/incoming/
    raw JSON payloads + WebP images
  git commit + push  ────────────────────────────▶  git pull
                                                    python main.py --incoming
                                                      DINOv3 dedup (local)
                                                      Qwen vision (Ollama)
                                                      XGBoost score + SQLite
```

Payloads land in `data/incoming/listings/<id>.json` + `data/incoming/images/<id>/*.webp`
(shipped in-git; `.gitignore` un-ignores `data/incoming/`). Per-listing `payload_sha256`
plus a `relay_state` table make both sides idempotent: the runner skips unchanged
payloads (no commit churn), the server skips already-processed hashes. Text payloads
usually arrive **without** images (`images: []`) — photos are fetched by the GPU
server itself through the PC proxy bridge described next.

### Hybrid PC-proxy mode (devtunnel)

The personal PC runs a local HTTP proxy (port `8999`) bridged to the GPU server as
`127.0.0.1:8999` via `devtunnel host`. Each `python main.py --incoming` run:

1. **Text ingestion (always, zero egress):** payloads stored in SQLite with
   `image_status='pending'` + rule-based text warnings (floor / utilities / pricing).
2. **Proxy probe** (`src/utils/proxy_check.py`): GET `www.591.com.tw` through the
   tunnel — HTTP 200 means the PC is online.
3. **LIVE** → `src/utils/image_queue.py` drains all pending listings through the
   proxy (WebP q85 → `data/images/`), then each completed listing runs DINOv3
   dedup → Qwen vision → XGBoost; match alerts (score ≥ `SCORE_THRESHOLD`) push to
   ntfy **via the tunnel**.
4. **OFFLINE** → listings stay queued and one ntfy "connect PC proxy" alert is sent
   per batch (`text_only_notified` flag prevents spam; re-armed on payload change).

Details & gotchas:
- 591's CDN serves **403** for stripped original photo URLs through the tunnel; the
  queue requests resize variants instead (`PROXY_IMAGE_SUFFIX`, default
  `!fit.1000x.water2.jpg` ≈ 1000px, watermarked, served as WebP — ample for DINOv3/Qwen).
- devtunnel MITMs TLS with its own cert chain, which Python's OpenSSL rejects
  (`Missing Subject Key Identifier`) → proxy traffic uses `verify=False`
  (`PROXY_SSL_VERIFY=1` to re-enable once the tunnel CA is installed).
- CDN 502 storms are treated as **throttling**, not a dead PC: the listing stays
  `pending`, the drainer backs off (`PROXY_RATE_LIMIT_BACKOFF`) and resumes the
  next run; only true connection failures stop the drain.
- ntfy delivery is **tunnel-first with direct fallback** for every alert (match +
  proxy-request). When the PC is fully powered off there is no network path at
  that moment — the alert is best-effort by design; the queue and DB state persist.
- Listings stuck `completed` but unscored (Ollama was down) are retried every run; the
  retry reloads their stored `listing_images` rows so embeddings are never lost, and one
  missing/corrupt photo file is skipped instead of failing the whole vision call.
- `listings.image_status` lifecycle: `pending → completed | failed | skipped`
  (skipped = inactive or no photos). The migration requeues legacy rows whose photo
  files are missing or solid-color placeholders from old `PLACEHOLDER_IMAGES=1` runs.

## Setup

```bash
uv venv --python 3.12 .venv
# CUDA wheels via nexus proxy on this host; torch must be the cu128 build (default cu130 fails to initialize)
uv pip install --python .venv/bin/python requests Pillow numpy xgboost scikit-learn DrissionPage transformers
uv pip install --python .venv/bin/python torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
```

The vision model `qwen3.8-flash-next-vision` is a local Ollama model created from the
ISTA-DASLab `Qwen3.8-Flash-Next-GSQ-RCO-GGUF` IQ3_S split shards + the repo's
`mmproj-Qwen3.8-Flash-Next-BF16.gguf` vision projector + the MTP draft (one `ollama create`
Modelfile with three `FROM`s + `DRAFT`). A bare `hf.co/...` pull ships no mmproj and Ollama
rejects image input with "image input is not supported ... provide the mmproj" — vision was
verified by color-ID round-trip through `/api/chat`.

Config via env vars (defaults shown): `X591_REGION=台北市`, `X591_SECTION=` (or a multi-region
`X591_QUERIES` spec), `X591_KINDS=獨立套房,分租套房` (`X591_KIND` overrides with one kind),
`X591_PRICE_STR=11000_18000`, `NTFY_TOPIC=rent591-scout`,
`OLLAMA_BASE_URL=http://localhost:11434`,
`OLLAMA_MODEL=qwen3.8-flash-next-vision:latest`, `SCORE_THRESHOLD=3.5`,
`RATED_THRESHOLD=20`. Stage-1 hard filters (`src/ingestion.py`, applied on both the
relay and the local side): `HARD_PRICE_MIN=11000`, `HARD_PRICE_MAX=18000`,
`HARD_MIN_AREA_PING=6.0`, `ENFORCE_HARD_FILTERS=1` (set `0` to disable the drops).

Probe tuning (defaults shown). Both Layer-1 probes are Ridge fits; an alpha that
dominates the ~1.0 data-eigenvalue scale collapses them onto their bias term, which
leaves the ranking noise while still producing plausible-looking scores. They must
stay strictly positive — a zero alpha makes the system singular and LAPACK returns
garbage rather than raising: `DINO_PROBE_PATH`, `DINO_PROBE_ALPHA=0.01` (band
0.001-0.1), `BATH_PROBE_PATH`, `BATH_PROBE_ALPHA_HEAVY=0.05`,
`BATH_PROBE_ALPHA_SOFT=0.01` (band 0.001-0.5, heavy >= soft),
`BATH_PROBE_SOFT_N=30`, `BATH_PROBE_MIN_RATED=10`, `BATH_SIM_MIN=0.30`,
`LIKED_MIN_SCORE=4.0`.

Hosts that reach 591/ntfy directly (no devtunnel): set `PROXY_URL=` (empty) —
the pipeline switches to direct-egress mode (probe `PROXY_PROBE_URL` without a
proxy, fetch images + push ntfy without a tunnel, normal TLS verification).
`scripts/run_incoming.sh` defaults `PROXY_URL` to empty for such hosts.

Hybrid proxy mode (see above): `PROXY_URL=http://127.0.0.1:8999`,
`PROXY_PROBE_URL=https://www.591.com.tw/`, `PROXY_SSL_VERIFY=0`,
`PROXY_IMAGE_SUFFIX=!fit.1000x.water2.jpg`, `PROXY_DOWNLOAD_TIMEOUT=30`,
`PROXY_RATE_LIMIT_BACKOFF=20`, `PROXY_RATE_LIMIT_MAX_STREAK=3`,
`PLACEHOLDER_MAX_BYTES=4096`.

## Usage

```bash
python main.py                    # live run
python main.py --incoming         # hybrid run over relay payloads: text always; images +
                                  # vision + alerts via PC devtunnel proxy when online
python main.py --fixtures --limit 3   # offline test with captured fixtures
python main.py --train            # train XGBoost head from rated rows
python rate.py --id 21103645 --score 4 --bathroom 4 --comment "dry-wet separation preferred"

# manual relay trigger (needs gh / repo token):
gh workflow run scrape_relay.yml

# backup DB + trained model heads to data/backups/ (keep 10) — run before
# scripts/purge_noncompliant.py or any destructive DB maintenance:
python scripts/backup.py
```

Google Drive backup (db/full tiers, systemd timers, fresh-machine bootstrap):
see [docs/gdrive-backup.md](docs/gdrive-backup.md).

### Local scheduling (host side)

The GitHub relay only produces payloads; the local ingest must run on a cadence
here. `scripts/run_incoming.sh` does `git pull --ff-only` + `main.py --incoming`
(pull failures are logged, never block the idempotent ingest). Install the units
in `scripts/systemd/` for a 30-minute cycle:

```bash
sudo cp scripts/systemd/rent591-incoming.{service,timer} /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now rent591-incoming.timer
systemctl list-timers rent591-incoming.timer
```

Hosts without systemd/cron (e.g. containers) can run the loop fallback instead:

```bash
nohup bash scripts/run_scheduler.sh >> data/logs/scheduler.log 2>&1 &
```

### Static local viewer (read-only)

A dependency-free local browser for the DB, built to `docs/website_viewer_playbook.md`.
Zero coupling: the export opens `data/apartments.db` read-only, never writes it, never
triggers scraping/training, and imports nothing from `src/`.

```bash
python scripts/export_viewer.py --no-llm   # deterministic English snapshot (fully offline)
python scripts/export_viewer.py            # + English titles/summaries via Strata qwen4 35b
                                           # (resumable cache: viewer/.title_cache.json)
python -m http.server 8765 --bind 127.0.0.1   # serve from the REPO ROOT
# then open http://127.0.0.1:8765/viewer/
```

The snapshot `viewer/listings.json` is gitignored (multi-MB, regenerable). The UI is
English-first: districts, kinds, floors, tags, facilities and warnings are translated
at export time; raw Chinese lives only in `*_zh` fields behind the collapsed
"Show original Chinese text" toggle in the detail modal. When Strata is unreachable the
export degrades to deterministic English titles and stays fully offline (`--no-llm`,
`--max-llm N`, `--limit N` available). `--no-llm` still reuses cached English titles
from `viewer/.title_cache.json` when the source text is unchanged.

Viewer filters: min/max rent sliders, pet policy (pets allowed / no pets / conflict /
unknown — derived at export time from tags, facilities, and warnings), district, text
search, Active/Hide duplicates/Unrated/Shortlisted/Bathroom window toggles, and sorting
by score, price, price per ping, days listed, or newest. Card and modal badges show
pet policy and icon-labeled penalty warnings; photo galleries mark AI-classified
bathroom photos with an icon.

## Notes

- Requires Chrome/Chromium for the 591scraper DOM fallback; it degrades gracefully.
- Images stored as WebP q85 (`data/images/{id}/{n}.webp`). Ollama cannot ingest WebP
  directly, so images are transcoded to PNG in-memory for the vision call.
- The 591 API and website are firewalled on this dev host; use `--fixtures` for
  end-to-end testing against captured responses in `external/mcp-591/tests/fixtures`.
- Live runs honor `HTTPS_PROXY`/`HTTP_PROXY` automatically (requests `trust_env=True`).
  On a restricted host, export a forward proxy that can reach 591 before running.
- **English user output:** the Qwen prompt mandates English `qwen_warnings`, rule/heuristic
  warnings are English, and `src/notifier.py` renders the alert body from structured fields
  (district/kind/layout/floor/shape maps) plus a fixed-string translation table for legacy
  Chinese DB rows — 591 titles/addresses stay Chinese in the DB, out of the alert body.
  Only short glosses like "(頂樓加蓋)" may leak through; acceptable.
- All ntfy pushes are tunnel-first with direct fallback (`src/notifier.py`): the GPU
  server cannot reach `ntfy.sh` directly, but the PC devtunnel path returns 200 while
  the PC is online. The offline "connect the proxy" alert can only be delivered when
  the tunnel is partially alive — a fully-off PC means no egress path, by design.
- DrissionPage is non-commercial licensed. See `docs/` for full analysis.
- **DINOv3 dedup:** feature extraction uses Meta DINOv3 ViT-B/16 (`dinov3-vit-base`). Weights are cached under
  `models/dinov3_cache/` (offline after initial pull; set `HF_HUB_OFFLINE=1` to force). The extractor emits
  768-dim float32 L2-normalized CLS embeddings, keeping the SQLite BLOB schema unchanged. The raw
  vector feeds Layer 1 (`src/visual_preference.py`), which compresses it to the scalar
  `dino_visual_score` (liked-centroid cosine ≤20 ratings, Ridge linear probe >20) for the XGBoost fusion.
  The head is trained on *out-of-fold* Layer-1 values (leave-one-out refits), because the probe is
  fit on the very rows it labels and its in-sample output is otherwise a near-perfect predictor of
  the target — which collapses XGBoost onto a single split.
- **Bathroom layer:** `src/bathroom_detect.py` runs a cheap JSON-only Qwen pass per photo chunk →
  `listing_images.is_bathroom` (1 bathroom / 0 not / NULL never classified — a failed chunk or an
  unreadable photo leaves positions NULL; the classifier *raises* on all-dead chunks and malformed
  replies, so "no bathroom" is only ever a real verdict). `src/bathroom_probe.py` ridge-maps the
  pooled embeddings of the Qwen-confirmed photos to `listings.bath_model_score` (1-5; 0.0 =
  confirmed-absent or no evidence) — the 18th fusion-vector feature, and a gated hint in the
  vision prompt (withheld while `bathroom_probe.is_degenerate`). Qwen's labels are authoritative
  whenever every embedded photo carries one; otherwise the centroid fallback stays eligible.
  Seed/repair without LLM calls: `scripts/backfill_bathrooms.py --rescore` / `--clear-unsupported`.
- Verified: full pipeline passes end-to-end in fixtures mode on GPU (DINOv3 + Qwen
  vision + cold-start/XGBoost scoring); ntfy payload validated via local capture
  (Title header is ASCII `(x.xx/5)` — a `★` in the header breaks latin-1 encoding).
