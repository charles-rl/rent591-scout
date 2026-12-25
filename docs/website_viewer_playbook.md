# Local Static Viewer Playbook (`viewer/`)

A lightweight, read-only static web interface for browsing evaluated Rent591 listings locally. It reads exclusively from a pre-exported JSON snapshot and locally saved `.webp` images—no backend server, no live 591 requests, and zero coupling to the ML/ingestion pipeline.

## 1. Architecture, Runtime & Model Routing

* **Pure Static & Offline-First:** Runs via `python -m http.server --bind 127.0.0.1` (bound strictly to localhost, never `0.0.0.0`).
* **Read-Only Data Export:** A standalone export script reads `data/apartments.db` and writes a local, gitignored JSON snapshot (`viewer/listings.json`) referencing existing local `.webp` paths under `data/images/`.
* **Zero Coupling:** Never modifies SQLite, never triggers scraping/training, and adds no rating/write-back endpoints.
* **Privacy & Git Safety:** The exported JSON and images stay local and gitignored (`.gitignore`); only the HTML/JS/CSS viewer and export script are committed.
* **Local Model Routing (via Strata):**
  * **Image / Vision tasks:** Use **`Qwen3.8 flash next`** (via `strata`) for all image-based or viewing operations.
  * **Text tasks:** Use **`qwen4 35b`** (via `strata`) for all text-based operations, including generating short English titles and summaries during export.

## 2. Core User-Facing Features

### A. Filterable Card Grid

A clean, scannable grid where each apartment card displays:

* **Cover Photo** (first local `.webp` image, with a clean placeholder if missing).
* **Short English Title & Summary:** Concise English headline/blurb generated via `qwen4 35b` (strata) so listings can be scanned without reading Chinese.
* **Core Metrics:** Monthly rent (`NT$`), area (ping) & price per ping, floor level, and days on market.
* **Location:** District / neighborhood (translated to English).
* **Scores:** Overall predicted score (with a subtle badge indicating **AI / XGBoost** vs **LLM / Qwen**) and the rule-based heuristic score (`XX/100`).
* **Interactive Shortlist Toggle:** A quick **Star / Bookmark** button right on each card (stored client-side in `localStorage`).
* **Quick Filters, Search & Sorting:**
  * Toggle: *Active only* (hide closed listings) — **default on**
  * Toggle: *Hide duplicates*
  * Toggle: *Unrated only* — **default on**
  * Toggle: *Shortlisted only* (show starred apartments)
  * Toggle: *Exterior window* (vision-flagged room/unit window)
  * **Min & Max Price Sliders** (10,000–18,000 NTD range, filter by monthly rent)
  * **Pet Policy Dropdown** (Pets allowed / No pets / Conflict / Unknown) — **default: Pets allowed**
  * **District Filter Dropdown** (English district names)
  * **Text Search Box** (matches English title/summary, district, warnings, and notes)
  * Sort by: *Highest Score*, *Lowest Price*, *Lowest Price / Ping*, *Shortest Days Listed*, *Newest Ingested*
  * **Reset filters** button

### B. Detail Modal & Local Photo Gallery

Clicking any card opens a detail view containing:

* **Short English Title & Summary:** Clear English overview at the top of the modal.
* **Full Local `.webp` Gallery:** Displays all downloaded photos for that listing in order, with click-to-enlarge / keyboard arrow navigation.
* **Icon-Based Photo Labels:** Replace raw database flags (e.g., `is_bathroom == 1`) with clean visual icons + short English tooltips (e.g., a shower/bathtub icon overlaid on detected bathroom photos).
* **Icon-Based Feature & Risk Badges:** Convert raw `vision_flags` and penalty flags into scannable English badges with icons—never raw snake_case keys:
  * Exterior window (present vs. absent) — describes the room/unit, not the bathroom
  * Shower-sink combo faucet warning
  * Open wet-room / drainage risk warning
  * Dedicated kitchen sink
  * High electricity rate / manual trash / no pets / walk-up / rooftop / shared-laundry risk
  * Pet policy summary line (allowed / no pets / conflict, with a note when sources disagree)
* **Score Breakdown:** Human-readable summary of Visual Taste (`dino_visual_score`), LLM Rating (`qwen_score`), Bathroom Model (`bath_model_score`), and Heuristic Score (`heuristic_score`).
* **Warnings & Notes:** Clean English bullet list of key warnings and any saved personal/partner `user_comments`.
* **Shortlist Button:** Same browser-only **Star / Bookmark** toggle (`localStorage`) inside the modal for marking apartments to visit.
* **External Link:** A clear **"Open on 591"** button opening the original listing URL in a new tab.

### C. Lifecycle & Status Badges

Clear, color-coded visual badges on both cards and the detail modal:

* **Active / Closed** (clearly dims or tags expired listings)
* **Duplicate** (visually distinguishes DINOv3-flagged duplicates)
* **Rated / Unrated** (shows your saved `user_score` and `bathroom_score` when already rated)
* **Shortlisted** (visual star indicator synced with `localStorage`)

### D. English-First Localization (90%+ English)

Because the user is not fluent in Chinese, the UI should minimize raw Chinese text:

* All UI controls, filters, headings, warning labels, property kinds (e.g., *Independent Studio*, *Shared Studio*, *Whole Apartment*), floor labels (e.g., *B1*, *Rooftop Addition*, *4F*), and Taipei/New Taipei districts are rendered in English.
* Listing cards and modals lead with short **English titles and summaries** generated by `qwen4 35b` (via `strata`).
* Raw database identifiers (`is_bathroom`, `has_exterior_window`, `ELEC_EXTRA_HIGH_COST`) are never shown to the user.
* Original Chinese listing text (title/description) is **hidden by default** or tucked behind a collapsed *"Show original Chinese text"* toggle—not forced front-and-center.