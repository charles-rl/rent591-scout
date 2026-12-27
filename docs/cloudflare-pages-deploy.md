# Cloudflare Pages deploy runbook (viewer site)

How to republish the rent591 viewer when the user says "update the website",
"republish the viewer", "deploy the new listings", or similar. First deploy
2026-12-27 (deploy id `08cb6834`, wrangler 4.177.0).

**Live site:** https://rent591-viewer.pages.dev/
**Project:** `rent591-viewer` — Cloudflare Pages **Direct Upload** via Wrangler CLI, production branch `main`. No Git integration (and Direct Upload projects can't switch to one later — moot, the dataset must never go into Git).

## What gets deployed (and what never does)

The bundle is a static, **active-listings-only** snapshot of the viewer:

- `index.html`, `app.js`, `styles.css`, `listings.json` (active records only, `db_path` stripped, `count` updated)
- `data/images/<listing_id>/NN.webp` — only files referenced by those records; zip root = site root so `/data/images/...` srcs resolve unchanged

**Never deploy or commit:** `data/apartments.db` (191 MB — over the 25 MiB per-file cap anyway), raw `data/images/` (2.6 GiB), the zip, or anything under `data/pages-stage/`.

**Privacy:** the site is public and `listings.json` exposes `user_score`, `user_comments`, and exact addresses of active listings. If that becomes a concern, strip those fields in `scripts/build_pages_bundle.py` or put Cloudflare Access (Zero Trust) in front of the domain.

Known-benign: ~56 active listings have no photos at all (no image dir in the DB) — their cards render image-less. This is not a bug.

## Plan limits (Free tier, verified 2026-12-27 against Cloudflare docs)

| Limit | Value | Usage at first deploy |
|---|---|---|
| Files per site | 20,000 | 2,948 (15%) |
| File size | 25 MiB | max = `listings.json` 1.38 MiB |
| Dashboard drag-and-drop | **1,000 files max** | exceeded → **always use the Wrangler CLI** |
| Wrangler upload | folder only (zips not accepted) | — |

- `listings.json` grows ~3.7 KB/listing → the 25 MiB cap ≈ 7,000 active records.
- If the bundle ever approaches ~19,500 files, add a cutoff to `scripts/build_pages_bundle.py`: rank active listings by `days_on_market` ascending (NULLs last), then `predicted_score` descending, tie-break `listing_id`. Sizing simulation (2026-12-27): all 375 active = 2,948 files; even the full inventory would only need a `days_on_market <= 22` cutoff. `days_on_market` is derived at ingest by `src/database.py` `_backfill_days_on_market` (never negative; NULL = unparseable age text; it drifts with wall-clock age).

## Runbook

### 1. Rebuild the bundle (no credentials needed)

```bash
cd /home/mses101137/charles/rent591-scout
.venv/bin/python scripts/export_viewer.py        # DB (mode=ro) -> viewer/listings.json
.venv/bin/python scripts/build_pages_bundle.py $(date +%Y%m%d)
```

- Run `export_viewer.py` **in place at the repo root** — it resolves image paths against the repo root; a copied tree elsewhere silently drops all images. English titles go through the Strata text model (`VIEWER_LLM_URL`, default `http://127.0.0.1:8879`); a warm title cache means 0 LLM calls and seconds.
- `build_pages_bundle.py` writes `data/pages-stage/stage-YYYYMMDD/` + `rent591-viewer-YYYYMMDD.zip`, self-verifies (broken refs, file budget, max size) and **exits non-zero on any failure — treat exit ≠ 0 as STOP**. It prints a stats block (files / total MiB / max file / broken refs / listing count).
- Rebuild by default; both steps are cheap. To see what's live right now (no credentials): `curl -s https://rent591-viewer.pages.dev/listings.json | head -c 200` and compare `generated_at` with the local `viewer/listings.json`.

### 2. Credentials — the user types them; the agent NEVER does

**Hard rule:** the chat harness redacts credential-shaped strings in anything an
agent types. Retyping a token makes the command execute with the literal `***`,
and Cloudflare rejects it with `code 6111 Invalid format for Authorization header`
and `code 9106 Authentication failed` (observed 2026-12-27 on both wrangler and raw curl).
Never pass `CLOUDFLARE_API_TOKEN=*** into a command, never write it to a file,
never echo it. The agent's own shell has node/npx but no CF credentials — by design.

Ask the user to export the vars in a tmux session they are attached to
(create one if needed: `tmux new -s rent1`):

```bash
export CLOUDFLARE_ACCOUNT_ID='<from user>'
export CLOUDFLARE_API_TOKEN='***'
export PATH=<bin dir containing node/npx>:$PATH
```

The PATH line matters: interactive tmux shells here may lack node — find the bin
dir with `command -v node npm npx` in the agent shell (at first deploy it was
`/home/mses101137/.local/share/pi-node/current/bin`; re-check, it can move).
`npx --yes wrangler` shares the `~/.npm` cache, so it starts fast in any shell.

### 3. Deploy by driving the user's tmux pane

Pattern that worked: `tmux send-keys` the command, redirect all output to
`/tmp/cf_*.log`, poll the log from the agent shell, read the log file.
**Never `capture-pane` that session after the user typed credentials** — the
token would land in the transcript. Verify env with a names-only check:

```bash
tmux send-keys -t rent1 'env | grep -o "^CLOUDFLARE_[A-Z_]*" | sort > /tmp/cf_envcheck.txt; echo CHECK_DONE >> /tmp/cf_envcheck.txt' Enter
cat /tmp/cf_envcheck.txt    # expect both names + CHECK_DONE, nothing else

# substitute the real stamp; project already exists (create only if wrangler says it's missing)
tmux send-keys -t rent1 'cd /home/mses101137/charles/rent591-scout && npx --yes wrangler pages deploy data/pages-stage/stage-YYYYMMDD --project-name=rent591-viewer --branch=main > /tmp/cf_deploy.log 2>&1; echo "DEPLOY_EXIT=$?" >> /tmp/cf_deploy.log' Enter
for i in $(seq 1 150); do grep -q DEPLOY_EXIT /tmp/cf_deploy.log 2>/dev/null && break; sleep 4; done
tail -20 /tmp/cf_deploy.log    # expect "Uploaded 2948 files" + "Deployment complete!" + DEPLOY_EXIT=0
```

- The warning `Your working directory is a git repo and has uncommitted changes` is expected and harmless (bundle artifacts are gitignored); silence with `--commit-dirty=true` if desired.
- One-time project creation (already done 2026-12-27): `npx --yes wrangler pages project create rent591-viewer --production-branch=main`.

### 4. Verify (public URLs — no credentials needed)

```bash
curl -sI https://rent591-viewer.pages.dev/                                   # 200 text/html
curl -s  https://rent591-viewer.pages.dev/listings.json | head -c 200        # generated_at = today; count matches build output
IMG=$(.venv/bin/python -c "import json;d=json.load(open('data/pages-stage/stage-YYYYMMDD/listings.json'));print(next(im['src'] for r in d['listings'] for im in (r.get('images') or [])))")
curl -sI "https://rent591-viewer.pages.dev$IMG"                              # 200 image/webp
```

- A transient `522` on the first hit after a deploy = edge propagation; retry after a few seconds.
- The deployment-hash URL (`https://<id>.rent591-viewer.pages.dev`) can fail the TLS handshake for a few minutes — the production alias is canonical.

### 5. Hygiene (after every deploy)

- Suggest the user `unset CLOUDFLARE_API_TOKEN CLOUDFLARE_ACCOUNT_ID` in that shell (or close the session) — the token should only ever live in shell memory.
- `tmux clear-history -t rent1` wipes the credential lines from scrollback (done after the first deploy).
- `/tmp/cf_*.log` are safe to keep (wrangler never writes the token there).
- **No cron, systemd unit, watcher, or auto-deploy loop** — deploys are strictly one-shot per explicit user request.

## Fallback: user deploys from their own PC

If tmux/credentials aren't available, hand the user:

```powershell
scp <user>@<container>:/home/mses101137/charles/rent591-scout/data/pages-stage/rent591-viewer-YYYYMMDD.zip .
unzip rent591-viewer-YYYYMMDD.zip -d rent591-viewer   # zip root = site root
npx wrangler login                                     # interactive OAuth, once
npx wrangler pages deploy rent591-viewer --project-name=rent591-viewer
```

## Repo footprint

- `scripts/build_pages_bundle.py` — bundle builder (tracked, executable, ruff-clean).
- `.gitignore` — `/data/pages-stage/`, `*.zip`, `.wrangler/`, `viewer/listings.json`, `viewer/.title_cache.json`.
- `.wrangler/` — tiny wrangler cache (`cache/pages.json`) created in the repo cwd by `wrangler pages` commands; gitignored, contains no secrets.
- The whole flow is read-only against `data/apartments.db` (`mode=ro`); no DB writes, no schema changes.

## First-deploy record (baseline for comparison)

2026-12-27: 375 active listings (15 duplicates kept), 56 without photos, 2,948 files
(2,944 `.webp` + 4 assets), 298.5 MiB staged / 297.9 MiB zip, upload 12.43 s,
0 broken refs, deploy id `08cb6834`, wrangler 4.177.0.