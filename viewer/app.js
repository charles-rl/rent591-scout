/* Offline Rent591 Rental Viewer — static, offline, no build step, no dependencies.
 * Data source: viewer/listings.json produced by scripts/export_viewer.py.
 * Serve from the repo root:  python -m http.server --bind 127.0.0.1
 * then open http://127.0.0.1:8000/viewer/
 *
 * DOM mechanics follow the Modern Web Guidance "dynamic-sort" guide: cards are
 * built once into a pool and reordered with moveBefore (append fallback) —
 * never re-created via innerHTML; one debounced role="status" announcement.
 */
(() => {
  'use strict';

  const LS_KEY = 'rent591-viewer-shortlist';
  const TYPE_MS = 250; // search / price-slider debounce
  const ANNOUNCE_MS = 400;

  const $ = (sel) => document.querySelector(sel);

  const grid = $('#grid');
  const emptyEl = $('#empty');
  const errorEl = $('#load-error');
  const statusEl = $('#status');
  const countEl = $('#count');
  const generatedEl = $('#generated-at');
  const qEl = $('#q');
  const districtBar = $('#district-bar');
  const districtOptions = $('#district-options');
  const districtClear = $('#district-clear');
  const sortEl = $('#sort');
  const petsEl = $('#pets');
  const priceMinEl = $('#price-min');
  const priceMaxEl = $('#price-max');
  const pricePairEl = $('.price-pair');
  const priceOut = $('#price-out');
  // Live min/max readouts at the track's edges (visual only — the range
  // inputs' aria-valuetext stays the accessible value).
  const priceEdgeLo = $('#price-edge-lo');
  const priceEdgeHi = $('#price-edge-hi');
  const toggles = {
    activeOnly: $('#t-active'),
    hideDupes: $('#t-dupes'),
    unratedOnly: $('#t-unrated'),
    shortOnly: $('#t-short'),
    windowOnly: $('#t-window'),
  };

  // Defaults (playbook + user preference): active + unrated + duplicates
  // hidden + pets allowed.
  const DEFAULT_PETS = 'allowed';
  const DEFAULT_TOGGLES = { activeOnly: true, hideDupes: true, unratedOnly: true };

  const detailDlg = $('#detail');
  const detailTitle = $('#detail-title');
  const detailBody = $('#detail-body');
  const detailShort = $('#detail-short');
  const detail591 = $('#detail-591');

  const lbDlg = $('#lightbox');
  const lbImg = $('#lb-img');
  const lbCounter = $('#lb-counter');

  const nf = new Intl.NumberFormat('en-US');
  const SORT_LABEL = {
    score: 'highest score',
    price: 'lowest price',
    ppp: 'lowest price / ping',
    days: 'shortest days listed',
    newest: 'newest ingested',
  };
  const SRC_LABEL = { xgboost: 'AI (XGBoost)', qwen: 'LLM (Qwen)' };

  const SVG_NS = 'http://www.w3.org/2000/svg';

  // Icon geometry as element descriptors — built with createElementNS so no
  // innerHTML is ever used (XSS-safe by construction; shapes are static).
  const ICON_SHAPES = {
    cam: [
      ['rect', { x: 1.5, y: 4, width: 13, height: 9, rx: 1.5 }],
      ['circle', { cx: 8, cy: 8.5, r: 2.6 }],
      ['path', { d: 'M5.5 4l1-1.8h3l1 1.8' }],
    ],
    win: [
      ['rect', { x: 2.5, y: 2.5, width: 11, height: 11, rx: 1 }],
      ['path', { d: 'M8 2.5v11M2.5 8h11' }],
    ],
    drop: [['path', { d: 'M8 2.2s4.2 4.6 4.2 7.3a4.2 4.2 0 0 1-8.4 0C3.8 6.8 8 2.2 8 2.2z' }]],
    mix: [
      ['path', { d: 'M2.5 5.5h7M6 5.5V3.8a1.8 1.8 0 0 1 1.8-1.8h4' }],
      ['path', { d: 'M11.5 8.5s2.6 2.9 2.6 4.6a2.6 2.6 0 0 1-5.2 0c0-1.7 2.6-4.6 2.6-4.6z' }],
    ],
    sink: [
      ['rect', { x: 2.5, y: 6.5, width: 11, height: 7, rx: 1.5 }],
      ['path', { d: 'M8 6.5V4a1.5 1.5 0 0 1 3 0' }],
    ],
    star: [['path', { d: 'M12 2.6l2.9 5.9 6.5.9-4.7 4.6 1.1 6.5-5.8-3-5.8 3 1.1-6.5L2.6 9.4l6.5-.9z' }]],
    shower: [
      ['path', { d: 'M3 4.5h6a3 3 0 0 1 3 3v1' }],
      ['path', { d: 'M12 8.5V7a1.2 1.2 0 0 1 2.4 0v1.5' }],
      ['path', { d: 'M9 11.5v1M12 11.5v1M15 11.5v1M10.5 14v1M13.5 14v1' }],
    ],
    paw: [
      ['circle', { cx: 4.5, cy: 6.5, r: 1.5 }],
      ['circle', { cx: 8, cy: 4.2, r: 1.5 }],
      ['circle', { cx: 11.5, cy: 6.5, r: 1.5 }],
      ['path', { d: 'M4.8 12.8c0-2 1.7-3.3 3.6-3.3s3.6 1.3 3.6 3.3c0 1.2-1 1.9-2.1 1.9-.8 0-1.1.3-1.5.3s-.7-.3-1.5-.3c-1.1 0-2.1-.7-2.1-1.9z' }],
    ],
    bolt: [['path', { d: 'M9 1.5L3.5 9h4l-1 5.5L12 7H8l1-5.5z' }]],
    clock: [
      ['circle', { cx: 8, cy: 8, r: 5.5 }],
      ['path', { d: 'M8 5.2v3l2.1 1.2' }],
    ],
    stairs: [
      ['path', { d: 'M2 13h3V10h3V7h3V4h3' }],
    ],
    roof: [
      ['path', { d: 'M2 7.5L8 3l6 4.5' }],
      ['path', { d: 'M4.5 13V8h7v5M7 13V9.5'}],
    ],
    trash: [
      ['path', { d: 'M3 4.5h10M6 4.5V3h4v1.5M4.5 4.5l.6 8.5h5.8l.6-8.5' }],
    ],
    washer: [
      ['rect', { x: 2.5, y: 2.5, width: 11, height: 11, rx: 2 }],
      ['circle', { cx: 8, cy: 9, r: 3 }],
      ['path', { d: 'M4.5 5h1M7 5h1' }],
    ],
  };

  function svgNode(name, attrs) {
    const node = document.createElementNS(SVG_NS, name);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
    return node;
  }

  function buildSvg(shape, size) {
    const svg = svgNode('svg', {
      viewBox: shape === 'star' ? '0 0 24 24' : '0 0 16 16',
      width: size,
      height: size,
      fill: 'none',
      stroke: 'currentColor',
      'stroke-width': shape === 'star' ? 1.6 : 1.4,
      'stroke-linecap': 'round',
      'stroke-linejoin': 'round',
      'aria-hidden': 'true',
    });
    for (const [tag, attrs] of ICON_SHAPES[shape]) svg.append(svgNode(tag, attrs));
    return svg;
  }

  // Vision-flag badges (playbook UI B): icon + English text, never raw keys.
  // has_exterior_window describes the room/unit (see src/vision_llm.py prompt),
  // not the bathroom, so the label is "Exterior window", not "Bathroom window".
  const FLAG_BADGES = [
    { key: 'has_bathroom_img', on: (v) => v === true, text: 'Bathroom photo', kind: 'info', icon: 'cam' },
    { key: 'has_exterior_window', on: (v) => v === true, text: 'Exterior window', kind: 'info', icon: 'win' },
    { key: 'has_exterior_window', on: (v) => v === false, text: 'No exterior window', kind: 'warn', icon: 'win' },
    { key: 'shower_sink_combo', on: (v) => v === true, text: 'Combo shower/sink faucet', kind: 'warn', icon: 'mix' },
    { key: 'drainage_risk', on: (v) => v === true, text: 'Open drainage risk', kind: 'warn', icon: 'drop' },
    { key: 'has_kitchen_sink', on: (v) => v === true, text: 'Kitchen sink', kind: 'info', icon: 'sink' },
  ];

  // Penalty warning keys get scannable icon badges in the modal; the raw key
  // never reaches the DOM (only the translated English text does).
  const WARNING_ICONS = {
    NO_PETS: 'paw',
    HIGH_ELEC_FEE: 'bolt',
    ELEC_EXTRA_HIGH_COST: 'bolt',
    MANUAL_TRASH: 'trash',
    HIGH_WALKUP: 'stairs',
    ILLEGAL_ROOFTOP: 'roof',
    SHARED_WASHER: 'washer',
  };

  const PET_LABEL = {
    allowed: 'Pets allowed',
    not_allowed: 'No pets',
    conflict: 'Pet policy conflict',
    unknown: 'Pet policy unknown',
  };

  let listings = [];
  const byId = new Map(); // id -> record
  const pool = new Map(); // id -> <article> (built lazily, reused across filters)
  // District multi-select state: empty Set = all districts.
  const districtSel = new Set();
  // The 'All' chip's checkbox and the rendered option keys, kept at module
  // scope so syncAllChip() never re-queries the DOM.
  let districtAllInput = null;
  const districtKeys = [];
  let shortlist = loadShortlist();
  let detailId = null;
  let lbImages = [];
  let lbIndex = 0;
  let qTimer = 0;
  let pTimer = 0;
  let announceTimer = 0;

  // ---------------------------------------------------------------- helpers

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  }

  function icon(name) {
    const span = el('span');
    span.setAttribute('aria-hidden', 'true');
    span.append(buildSvg(name, 14));
    return span;
  }

  function fmtPrice(n) {
    return 'NT$ ' + nf.format(Math.round(n));
  }

  function fmt1(v) {
    return Number(v).toFixed(1);
  }

  function pct(v) {
    return v == null ? '—' : Math.round(v * 100) + '%';
  }

  function fmtDate(iso) {
    try {
      return new Date(iso).toLocaleString('en-GB', { dateStyle: 'medium', timeStyle: 'short' });
    } catch {
      return iso;
    }
  }

  function hasCJK(s) {
    return /[\u4e00-\u9fff]/.test(String(s || ''));
  }

  // ---------------------------------------------------------------- shortlist

  function loadShortlist() {
    try {
      const raw = JSON.parse(localStorage.getItem(LS_KEY) || '[]');
      return new Set(Array.isArray(raw) ? raw.map(String) : []);
    } catch {
      return new Set();
    }
  }

  function saveShortlist() {
    try {
      localStorage.setItem(LS_KEY, JSON.stringify([...shortlist]));
    } catch {
      /* storage unavailable (private mode / file:// quirks) — session-only */
    }
  }

  function isShort(id) {
    return shortlist.has(String(id));
  }

  function toggleShortlist(id) {
    const key = String(id);
    if (shortlist.has(key)) shortlist.delete(key);
    else shortlist.add(key);
    saveShortlist();
    syncShortUI(key);
    if (toggles.shortOnly.getAttribute('aria-pressed') === 'true') apply();
  }

  function syncShortUI(id) {
    const card = pool.get(id);
    if (card) syncStar(card, isShort(id));
    if (detailId === id) syncDetailShort();
  }

  function syncStar(card, on) {
    const btn = card.querySelector('.star-btn');
    if (!btn) return; // card not fully assembled yet — nothing to sync
    btn.setAttribute('aria-pressed', on ? 'true' : 'false');
    btn.setAttribute('aria-label', on ? 'Remove from shortlist' : 'Add to shortlist');
    const chip = card.querySelector('.chip-short');
    if (chip) chip.hidden = !on;
    card.classList.toggle('is-short', on);
  }

  function syncDetailShort() {
    const on = isShort(detailId);
    detailShort.setAttribute('aria-pressed', on ? 'true' : 'false');
    detailShort.textContent = on ? 'On shortlist — remove' : 'Add to shortlist';
  }

  // ---------------------------------------------------------------- cards

  function buildCard(rec) {
    const card = el('article', 'card');
    card.dataset.id = String(rec.id);
    if (!rec.active) card.classList.add('is-closed');

    // Media first (card guide): wrapper holds the cover image, photo count
    // and the star action overlaid on the photo.
    const media = el('div', 'card-media');
    if (rec.images && rec.images.length) {
      const img = el('img');
      img.src = rec.images[0].src;
      img.alt = 'Cover photo: ' + rec.title_en;
      img.width = 400;
      img.height = 300;
      img.loading = 'lazy';
      img.decoding = 'async';
      media.append(img);
      if (rec.images.length > 1) {
        media.append(el('span', 'photo-count', rec.images.length + ' photos'));
      }
    } else {
      media.append(el('div', 'no-photo', 'No photo'));
    }
    const star = el('button', 'icon-btn star-btn');
    star.type = 'button';
    star.dataset.act = 'star';
    star.append(buildSvg('star', 18));
    star.setAttribute('aria-label', 'Add to shortlist');
    media.append(star);
    card.append(media);

    const body = el('div', 'card-body');

    // Lifecycle chips (UI C) — text + icon, never color alone.
    const chips = el('div', 'chips');
    if (!rec.active) chips.append(el('span', 'chip chip-closed', 'Closed'));
    if (rec.duplicate) chips.append(el('span', 'chip chip-dup', 'Duplicate'));
    if (rec.rated) {
      const ratedText = rec.user_score != null ? 'You rated ' + fmt1(rec.user_score) + '/5' : 'Rated';
      chips.append(el('span', 'chip chip-rated', ratedText));
    } else {
      chips.append(el('span', 'chip', 'Unrated'));
    }
    if (rec.pet_policy === 'allowed') {
      chips.append(el('span', 'chip chip-pets', 'Pets allowed'));
    } else if (rec.pet_policy === 'conflict') {
      chips.append(el('span', 'chip chip-pets-conflict', 'Pet policy conflict'));
    }
    const shortChip = el('span', 'chip chip-short', 'Shortlisted');
    shortChip.hidden = !isShort(rec.id);
    chips.append(shortChip);
    body.append(chips);

    // Title + score pill side by side.
    const head = el('div', 'card-head');
    const titleBtn = el('button', 'card-title', rec.title_en);
    titleBtn.type = 'button';
    titleBtn.dataset.act = 'open';
    head.append(titleBtn);
    if (rec.predicted_score != null) {
      const pill = el('span', 'score-pill');
      pill.append(el('strong', null, fmt1(rec.predicted_score)), el('small', null, '/5'));
      const src = SRC_LABEL[rec.score_source];
      if (src) pill.title = 'Predicted score · ' + src;
      head.append(pill);
    } else {
      head.append(el('span', 'score-pill is-muted', '—'));
    }
    body.append(head);

    body.append(el('p', 'card-summary', rec.summary_en));

    // Price line: prominent rent, price/ping alongside.
    const priceLine = el('p', 'price-line');
    if (rec.price != null) {
      priceLine.append(el('span', 'price-main', fmtPrice(rec.price)));
      priceLine.append(el('span', null, '/mo'));
    } else {
      priceLine.append(el('span', 'price-main', 'Price n/a'));
    }
    if (rec.price_per_ping) {
      priceLine.append(el('span', 'price-sub', fmtPrice(rec.price_per_ping) + '/ping'));
    }
    body.append(priceLine);

    const facts = el('ul', 'facts');
    const addFact = (text, cls) => facts.append(el('li', cls, text));
    // Days listed first, emphasized (user ask): as :first-child it draws no
    // separator dot, so the .facts li:not(:first-child)::before logic holds.
    if (rec.days_on_market != null) {
      const d = Math.round(rec.days_on_market);
      addFact(d + (d === 1 ? ' day listed' : ' days listed'), 'fact-days');
    }
    if (rec.area_ping) addFact(nf.format(rec.area_ping) + ' ping');
    if (rec.floor_en) addFact(rec.floor_en);
    if (rec.deposit_en) addFact('Deposit ' + rec.deposit_en);
    if (facts.childElementCount) body.append(facts);

    const building = rec.building_en && !hasCJK(rec.building_en) ? rec.building_en : '';
    const place = [rec.district_en, rec.city_en].filter(Boolean).join(', ');
    const locLine = [place, rec.kind_en, building].filter(Boolean).join(' · ');
    if (locLine) body.append(el('p', 'card-loc', locLine));

    const score = el('p', 'card-score');
    const src = SRC_LABEL[rec.score_source];
    if (rec.predicted_score != null && src) score.append(el('span', 'chip chip-src', src));
    if (rec.heuristic_score != null) {
      score.append(el('span', 'heuristic-note', 'Heuristic ' + Math.round(rec.heuristic_score) + '/100'));
    }
    if (score.childElementCount) body.append(score);

    const foot = el('div', 'card-foot');
    if (rec.url) {
      const link = el('a', 'ext-link', 'Open on 591');
      link.href = rec.url;
      link.target = '_blank';
      link.rel = 'noopener';
      foot.append(link);
    }
    if (rec.updated_at) {
      foot.append(el('span', 'heuristic-note', 'Updated ' + fmtDate(rec.updated_at).split(',')[0]));
    }
    body.append(foot);

    card.append(body);
    syncStar(card, isShort(rec.id)); // star + shortlisted chip are in the tree now
    return card;
  }

  function cardFor(rec) {
    const id = String(rec.id);
    let card = pool.get(id);
    if (!card) {
      card = buildCard(rec);
      pool.set(id, card);
    }
    return card;
  }

  // ---------------------------------------------------------------- filtering

  function readFilters() {
    const pMin = Number(priceMinEl.value);
    const pMax = Number(priceMaxEl.value);
    return {
      q: qEl.value.trim().toLowerCase(),
      district: districtSel,
      sort: sortEl.value,
      pets: petsEl.value,
      minPrice: Math.min(pMin, pMax),
      maxPrice: Math.max(pMin, pMax),
      activeOnly: toggles.activeOnly.getAttribute('aria-pressed') === 'true',
      hideDupes: toggles.hideDupes.getAttribute('aria-pressed') === 'true',
      unratedOnly: toggles.unratedOnly.getAttribute('aria-pressed') === 'true',
      shortOnly: toggles.shortOnly.getAttribute('aria-pressed') === 'true',
      windowOnly: toggles.windowOnly.getAttribute('aria-pressed') === 'true',
    };
  }

  function haystack(rec) {
    return [
      rec.title_en,
      rec.summary_en,
      rec.district_en,
      rec.city_en,
      rec.kind_en,
      rec.building_en,
      (rec.tags_en || []).join(' '),
      (rec.facilities_en || []).join(' '),
      (rec.warnings || []).map((w) => w.text).join(' '),
      rec.user_comments || '',
    ]
      .join(' ')
      .toLowerCase();
  }

  function matches(rec, f) {
    if (f.activeOnly && !rec.active) return false;
    if (f.hideDupes && rec.duplicate) return false;
    if (f.unratedOnly && rec.rated) return false;
    if (f.shortOnly && !isShort(rec.id)) return false;
    if (f.windowOnly && !(rec.vision_flags && rec.vision_flags.has_exterior_window === true)) return false;
    if (f.pets && (rec.pet_policy || 'unknown') !== f.pets) return false;
    if (rec.price != null && (rec.price < f.minPrice || rec.price > f.maxPrice)) return false;
    if (f.district.size) {
      const d = rec.district_en || '';
      if (d === '' ? !f.district.has('__other__') : !f.district.has(d)) return false;
    }
    if (f.q && !haystack(rec).includes(f.q)) return false;
    return true;
  }

  function sortRecs(recs, mode) {
    const out = recs.slice();
    const byUpdated = (a, b) => String(b.updated_at || '').localeCompare(String(a.updated_at || ''));
    if (mode === 'price') {
      out.sort((a, b) => (a.price ?? Infinity) - (b.price ?? Infinity) || byUpdated(a, b));
    } else if (mode === 'ppp') {
      out.sort(
        (a, b) => (a.price_per_ping ?? Infinity) - (b.price_per_ping ?? Infinity) || byUpdated(a, b)
      );
    } else if (mode === 'days') {
      out.sort(
        (a, b) => (a.days_on_market ?? Infinity) - (b.days_on_market ?? Infinity) || byUpdated(a, b)
      );
    } else if (mode === 'newest') {
      out.sort(byUpdated);
    } else {
      out.sort(
        (a, b) =>
          (b.predicted_score ?? -1) - (a.predicted_score ?? -1) ||
          (b.heuristic_score ?? -1) - (a.heuristic_score ?? -1) ||
          byUpdated(a, b),
      );
    }
    return out;
  }

  // moveBefore reorders nodes already in the grid (dynamic-sort guide); it
  // throws for nodes that are not children yet, so fresh cards are appended
  // first. append() on an existing child moves it to the end, same effect.
  const place = (node) => {
    if (node.parentNode === grid && grid.moveBefore) grid.moveBefore(node, null);
    else grid.append(node);
  };

  function apply() {
    const f = readFilters();
    const shown = sortRecs(listings.filter((r) => matches(r, f)), f.sort);
    const keep = new Set(shown.map((r) => String(r.id)));
    for (const rec of shown) place(cardFor(rec));
    for (const [id, card] of pool) {
      if (!keep.has(id)) card.remove(); // stays referenced by pool for re-insert
    }
    emptyEl.hidden = shown.length !== 0;
    const text =
      nf.format(shown.length) + ' of ' + nf.format(listings.length) + ' rentals shown · sorted by ' +
      SORT_LABEL[f.sort];
    countEl.textContent = text;
    clearTimeout(announceTimer);
    announceTimer = setTimeout(() => {
      statusEl.textContent = text;
    }, ANNOUNCE_MS);
  }

  // ---------------------------------------------------------------- detail modal

  function detailSection(titleText) {
    const s = el('section', 'detail-section');
    s.append(el('h3', null, titleText));
    return s;
  }

  function openDetail(id) {
    const rec = byId.get(String(id));
    if (!rec) return;
    detailId = String(id);
    detailTitle.textContent = rec.title_en;
    detailBody.replaceChildren();

    if (rec.summary_en) detailBody.append(el('p', 'detail-lead', rec.summary_en));

    // Facts — days listed FIRST, emphasized with the same .fact-days pill as
    // the cards; then price, size, floor, deposit, kind, building, place.
    const facts = el('div', 'detail-facts');
    const factItems = []; // [text, className?]
    if (rec.days_on_market != null) {
      const d = Math.round(rec.days_on_market);
      factItems.push([d + (d === 1 ? ' day listed' : ' days listed'), 'fact-days']);
    }
    if (rec.price != null) factItems.push([fmtPrice(rec.price) + ' /mo']);
    if (rec.area_ping) factItems.push([nf.format(rec.area_ping) + ' ping']);
    if (rec.price_per_ping) factItems.push([fmtPrice(rec.price_per_ping) + ' /ping']);
    if (rec.floor_en) factItems.push([rec.floor_en]);
    if (rec.deposit_en) factItems.push(['Deposit ' + rec.deposit_en]);
    if (rec.kind_en) factItems.push([rec.kind_en]);
    if (rec.building_en && !hasCJK(rec.building_en)) factItems.push([rec.building_en]);
    const placeText = [rec.district_en, rec.city_en].filter(Boolean).join(', ');
    if (placeText) factItems.push([placeText]);
    for (const [t, cls] of factItems) facts.append(el('span', cls, t));
    if (factItems.length) {
      const sec = detailSection('Facts');
      sec.append(facts);
      detailBody.append(sec);
    }

    // Photo labels: icon + English text for classified bathroom photos.
    // Tri-state: bathroom === false means classified non-bathroom (no tag),
    // null means never classified (also no tag).
    if (rec.images && rec.images.length) {
      const sec = detailSection('Photos (' + rec.images.length + ')');
      const gal = el('div', 'gallery');
      rec.images.forEach((img, i) => {
        const fig = el('figure');
        const btn = el('button', 'photo-btn');
        btn.type = 'button';
        btn.setAttribute('aria-label', 'Enlarge photo ' + (i + 1) + ' of ' + rec.images.length);
        const node = el('img');
        node.src = img.src;
        node.alt = 'Photo ' + (i + 1) + ' of ' + rec.images.length + (img.bathroom ? ' (bathroom)' : '');
        node.loading = 'lazy';
        node.decoding = 'async';
        btn.append(node);
        if (img.bathroom === true) {
          const tag = el('span', 'photo-tag');
          tag.title = 'Bathroom photo (AI classified)';
          tag.append(buildSvg('shower', 14), el('span', null, 'Bathroom'));
          fig.append(tag);
        }
        btn.addEventListener('click', () => openLightbox(rec.images, i));
        fig.append(btn);
        gal.append(fig);
      });
      sec.append(gal);
      detailBody.append(sec);
    }

    // Photo-analysis badges (UI B): English text + icon, keys never rendered.
    if (rec.vision_flags && typeof rec.vision_flags === 'object') {
      const badges = el('ul', 'badges');
      let any = false;
      for (const b of FLAG_BADGES) {
        if (!b.on(rec.vision_flags[b.key])) continue;
        any = true;
        const li = el('li', 'badge' + (b.kind === 'warn' ? ' badge-warn' : ''));
        li.append(icon(b.icon), el('span', null, b.text));
        badges.append(li);
      }
      if (any) {
        const sec = detailSection('Photo analysis');
        sec.append(badges);
        detailBody.append(sec);
      }
    }

    // Warnings: English bullet text only — never the raw key. Known penalty
    // keys get an icon so risk classes are scannable; unknown free-text
    // warnings stay plain bullets.
    if (rec.warnings && rec.warnings.length) {
      const sec = detailSection('Warnings');
      const ul = el('ul', 'warn-list');
      for (const w of rec.warnings) {
        const li = el('li');
        const iconName = w.key && WARNING_ICONS[w.key];
        if (iconName) {
          li.className = 'warn-icon';
          li.append(icon(iconName), el('span', null, w.text));
        } else {
          li.textContent = w.text;
        }
        ul.append(li);
      }
      sec.append(ul);
      detailBody.append(sec);
    }

    if (rec.pet_policy && rec.pet_policy !== 'unknown') {
      const sec = detailSection('Pet policy');
      const p = el('p', 'pet-line');
      p.append(icon('paw'), el('span', null, PET_LABEL[rec.pet_policy] || rec.pet_policy));
      if (rec.pet_policy === 'conflict') {
        p.append(el('span', 'muted', ' — listing tags and warnings disagree; confirm with the landlord'));
      }
      sec.append(p);
      detailBody.append(sec);
    }

    // User notes (rating comments).
    if (rec.user_comments) {
      const sec = detailSection('Your notes');
      sec.append(el('p', 'notes', rec.user_comments));
      detailBody.append(sec);
    }

    // Score breakdown (UI B). 0-1 scores render as %, 1-5 as /5, heuristic /100.
    const sec = detailSection('Scores');
    const dl = el('dl', 'scores');
    const overallSrc = SRC_LABEL[rec.score_source];
    const overallText =
      rec.predicted_score != null
        ? fmt1(rec.predicted_score) + ' / 5' + (overallSrc ? ' · ' + overallSrc : '')
        : 'Unscored';
    const rows = [
      ['Overall', overallText],
      ['Visual taste', pct(rec.dino_visual_score)],
      ['LLM rating', pct(rec.qwen_score)],
      ['Bathroom model', rec.bath_model_score ? fmt1(rec.bath_model_score) + ' / 5' : '— (no evidence)'],
      ['Heuristic', rec.heuristic_score != null ? Math.round(rec.heuristic_score) + ' / 100' : '—'],
    ];
    if (rec.rated) {
      rows.push(['Your rating', rec.user_score != null ? fmt1(rec.user_score) + ' / 5' : '—']);
      rows.push(['Your bathroom score', rec.bathroom_score != null ? fmt1(rec.bathroom_score) + ' / 5' : '—']);
    }
    for (const [term, value] of rows) {
      dl.append(el('dt', null, term), el('dd', null, value));
    }
    sec.append(dl);
    detailBody.append(sec);

    // Collapsed original Chinese (UI D): hidden behind a native disclosure.
    const zhPairs = [
      ['Original title', rec.title_zh],
      ['Address', rec.address_zh],
      ['Floor', rec.floor_zh],
      ['Tags', (rec.tags_zh || []).join(', ')],
      ['Facilities', (rec.facilities_zh || []).join(', ')],
      ['Description', rec.description_zh],
    ].filter(([, v]) => v);
    if (zhPairs.length) {
      const det = el('details', 'zh');
      det.lang = 'zh-Hant';
      det.append(el('summary', null, 'Show original Chinese text'));
      const dl2 = el('dl');
      for (const [term, value] of zhPairs) dl2.append(el('dt', null, term), el('dd', null, value));
      det.append(dl2);
      detailBody.append(det);
    }

    detailShort.setAttribute('aria-pressed', isShort(detailId) ? 'true' : 'false');
    syncDetailShort();
    if (rec.url) {
      detail591.href = rec.url;
      detail591.hidden = false;
    } else {
      detail591.hidden = true;
    }
    detailDlg.showModal();
  }

  // ---------------------------------------------------------------- lightbox

  function openLightbox(images, index) {
    lbImages = images;
    lbIndex = index;
    renderLb();
    lbDlg.showModal();
  }

  function renderLb() {
    const img = lbImages[lbIndex];
    if (!img) return;
    lbImg.src = img.src;
    lbImg.alt =
      'Photo ' + (lbIndex + 1) + ' of ' + lbImages.length + (img.bathroom ? ' (bathroom)' : '');
    lbCounter.textContent = lbIndex + 1 + ' / ' + lbImages.length;
  }

  function lbStep(delta) {
    if (!lbImages.length) return;
    lbIndex = (lbIndex + delta + lbImages.length) % lbImages.length;
    renderLb();
  }

  // ---------------------------------------------------------------- toolbar

  // District filter bar: one checkbox per district, applied on every change.
  // An empty selection means all districts. The 'Select All' chip is not one
  // of the options — it sits in the bar right before the Clear button, as
  // Clear's companion, and is only built when at least one option exists.
  // Single writer for the All chip's checked state — checked ⟺ every
  // rendered option key is selected — called from every selection mutation
  // so the chip can never drift from districtSel.
  function syncAllChip() {
    if (districtAllInput) {
      districtAllInput.checked =
        districtKeys.length > 0 && districtSel.size === districtKeys.length;
    }
  }

  function districtItem(value, label) {
    const lab = el('label', 'district-item');
    const box = el('input');
    box.type = 'checkbox';
    box.value = value;
    box.addEventListener('change', () => {
      if (box.checked) districtSel.add(value);
      else districtSel.delete(value);
      syncAllChip();
      apply();
    });
    lab.append(box, el('span', null, label));
    return lab;
  }

  function buildDistrictBar() {
    const names = new Set();
    for (const r of listings) {
      if (r.district_en) names.add(r.district_en);
    }
    const frag = document.createDocumentFragment();
    // 'Select All' chip: not every option checked → check all of them; every
    // option checked → uncheck all (same end state as Clear). districtSel
    // and the checkboxes always agree, so the Set size is the "all
    // checked?" test. Inserted into the bar right before the Clear button —
    // outside #district-options — so the option-sync loops never see it.
    // Built only when at least one option exists — with zero options the
    // chip would render inert (nothing to select), and syncAllChip()'s
    // districtAllInput guard keeps every caller safe while it stays null.
    if (names.size) {
      const allLab = el('label', 'district-item');
      const allBox = el('input');
      allBox.type = 'checkbox';
      allBox.value = '__all__';
      // Accessible name must contain the visible text (WCAG 2.5.3).
      allBox.setAttribute('aria-label', 'Select All districts');
      allBox.addEventListener('change', () => {
        const selectAll = districtSel.size !== districtKeys.length;
        districtSel.clear();
        if (selectAll) {
          for (const k of districtKeys) districtSel.add(k);
        }
        // The chip lives outside #district-options, so this loop never sees
        // it; syncAllChip() below owns its checked state.
        for (const box of districtOptions.querySelectorAll('input[type="checkbox"]')) {
          box.checked = selectAll;
        }
        syncAllChip();
        apply();
      });
      allLab.append(allBox, el('span', null, 'Select All'));
      districtBar.insertBefore(allLab, districtClear);
      districtAllInput = allBox;
    }
    for (const n of [...names].sort((a, b) => a.localeCompare(b))) {
      districtKeys.push(n);
      frag.append(districtItem(n, n));
    }
    districtOptions.append(frag);
  }

  function clearDistrictSelection() {
    districtSel.clear();
    for (const box of districtOptions.querySelectorAll('input[type="checkbox"]')) box.checked = false;
    syncAllChip();
  }

  function buildPriceRange() {
    let hi = -Infinity;
    for (const r of listings) {
      if (r.price != null) hi = Math.max(hi, r.price);
    }
    if (!Number.isFinite(hi)) return;
    const step = 500;
    const min = 10000;
    const max = Math.max(18000, Math.ceil(hi / step) * step);
    for (const input of [priceMinEl, priceMaxEl]) {
      input.min = String(min);
      input.max = String(max);
    }
    priceMinEl.value = String(min);
    priceMaxEl.value = String(max);
    updatePriceOut();
  }

  function updatePriceOut() {
    let lo = Number(priceMinEl.value);
    let hi = Number(priceMaxEl.value);
    if (lo > hi) [lo, hi] = [hi, lo];
    const min = Number(priceMinEl.min);
    const max = Number(priceMaxEl.max);
    // One shared track: paint the selected span between the two thumbs.
    const span = max > min ? max - min : 1;
    pricePairEl.style.setProperty('--fill-lo', ((lo - min) / span) * 100 + '%');
    pricePairEl.style.setProperty('--fill-hi', ((hi - min) / span) * 100 + '%');
    // Edge readouts mirror the same lo/hi as the fill; fmtPrice keeps the
    // thousand-separator pattern the cards and detail use.
    priceEdgeLo.textContent = fmtPrice(lo);
    priceEdgeHi.textContent = fmtPrice(hi);
    if (lo <= min && hi >= max) {
      priceOut.textContent = 'Any';
    } else if (lo <= min) {
      priceOut.textContent = 'Up to ' + fmtPrice(hi);
    } else if (hi >= max) {
      priceOut.textContent = fmtPrice(lo) + ' and up';
    } else {
      priceOut.textContent = fmtPrice(lo) + ' – ' + fmtPrice(hi);
    }
    priceMinEl.setAttribute('aria-valuetext', fmtPrice(Number(priceMinEl.value)));
    priceMaxEl.setAttribute('aria-valuetext', fmtPrice(Number(priceMaxEl.value)));
  }

  function resetFilters() {
    qEl.value = '';
    clearDistrictSelection();
    sortEl.value = 'score';
    petsEl.value = DEFAULT_PETS;
    priceMinEl.value = priceMinEl.min;
    priceMaxEl.value = priceMaxEl.max;
    updatePriceOut();
    for (const [name, btn] of Object.entries(toggles)) {
      btn.setAttribute('aria-pressed', DEFAULT_TOGGLES[name] ? 'true' : 'false');
    }
    apply();
  }

  // Light-dismiss fallback for engines without <dialog closedBy> (dialog
  // guide): pointerdown AND pointerup outside the dialog box closes it.
  function addLightDismissFallback(dialog) {
    if ('closedBy' in HTMLDialogElement.prototype) return;
    const outside = (e) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let downOutside = false;
    dialog.addEventListener('pointerdown', (e) => {
      downOutside = outside(e);
    });
    dialog.addEventListener('pointerup', (e) => {
      if (downOutside && outside(e)) dialog.close();
      downOutside = false;
    });
  }

  // ---------------------------------------------------------------- wiring

  grid.addEventListener('click', (e) => {
    const act = e.target.closest('[data-act]');
    if (act) {
      const card = act.closest('.card');
      if (!card) return;
      if (act.dataset.act === 'star') toggleShortlist(card.dataset.id);
      else if (act.dataset.act === 'open') openDetail(card.dataset.id);
      return;
    }
    // Pointer convenience: clicking anywhere else on the card opens the
    // detail modal; real links/buttons keep their native behavior.
    if (e.target.closest('a')) return;
    const card = e.target.closest('.card');
    if (card) openDetail(card.dataset.id);
  });

  qEl.addEventListener('input', () => {
    clearTimeout(qTimer);
    qTimer = setTimeout(apply, TYPE_MS);
  });

  function syncPriceSliders(changed) {
    // Keep the two handlers from crossing over each other: when min crosses
    // max, push the other handle to match.
    const lo = Number(priceMinEl.value);
    const hi = Number(priceMaxEl.value);
    if (lo > hi) {
      if (changed === priceMinEl) priceMaxEl.value = String(lo);
      else priceMinEl.value = String(hi);
    }
    // One shared track: keep the handle being dragged above its twin so it
    // stays visible and grabbable while the two values coincide.
    priceMinEl.classList.toggle('is-dragging', changed === priceMinEl);
    priceMaxEl.classList.toggle('is-dragging', changed === priceMaxEl);
    updatePriceOut();
  }

  priceMinEl.addEventListener('input', () => {
    syncPriceSliders(priceMinEl);
    clearTimeout(pTimer);
    pTimer = setTimeout(apply, TYPE_MS);
  });

  priceMaxEl.addEventListener('input', () => {
    syncPriceSliders(priceMaxEl);
    clearTimeout(pTimer);
    pTimer = setTimeout(apply, TYPE_MS);
  });

  // Bar-local Clear: unchecks every district checkbox and re-renders — it
  // resets only this filter, never the rest of the toolbar (that is what
  // the Reset filters button is for).
  districtClear.addEventListener('click', () => {
    clearDistrictSelection();
    apply();
  });

  sortEl.addEventListener('change', apply);
  petsEl.addEventListener('change', apply);

  for (const btn of Object.values(toggles)) {
    btn.addEventListener('click', () => {
      btn.setAttribute('aria-pressed', btn.getAttribute('aria-pressed') === 'true' ? 'false' : 'true');
      apply();
    });
  }

  $('#t-reset').addEventListener('click', resetFilters);

  $('#detail-close').addEventListener('click', () => detailDlg.close());
  detailDlg.addEventListener('close', () => {
    detailId = null;
  });
  detailShort.addEventListener('click', () => {
    if (detailId) toggleShortlist(detailId);
  });

  $('#lb-close').addEventListener('click', () => lbDlg.close());
  $('#lb-prev').addEventListener('click', () => lbStep(-1));
  $('#lb-next').addEventListener('click', () => lbStep(1));
  lbDlg.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowRight') {
      e.preventDefault();
      lbStep(1);
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      lbStep(-1);
    }
  });

  addLightDismissFallback(detailDlg);
  addLightDismissFallback(lbDlg);

  // Escape closes exactly ONE dialog — the topmost. Relying on the UA's
  // cancel event alone let a single keypress cascade through nested modal
  // dialogs, so we take over: preventDefault suppresses the UA cancel on
  // every open dialog, and we close only the topmost ourselves.
  document.addEventListener(
    'keydown',
    (e) => {
      if (e.key !== 'Escape') return;
      if (lbDlg.open) {
        e.preventDefault();
        e.stopPropagation();
        lbDlg.close();
      } else if (detailDlg.open) {
        e.preventDefault();
        e.stopPropagation();
        detailDlg.close();
      }
    },
    true,
  );

  // ---------------------------------------------------------------- init

  // updated_at is SQLite CURRENT_TIMESTAMP: a UTC wall-clock string with a
  // space separator. Browsers parse 'YYYY-MM-DD HH:MM:SS' (no Z) as LOCAL
  // time, so normalize to ISO-8601 UTC before parsing.
  function parseUtcStamp(s) {
    const ms = Date.parse(String(s).replace(' ', 'T') + 'Z');
    return Number.isFinite(ms) ? ms : null;
  }

  // One pass at init (never inside apply()): the chip shows the newest
  // updated_at across all records — the last time data was ingested — via
  // fmtDate, which renders in the browser's local timezone. With no
  // parseable date the chip stays hidden (never a wrong or empty date).
  function setLatestUpdateChip(recs) {
    let latest = null;
    for (const r of recs) {
      const ms = parseUtcStamp(r.updated_at);
      if (ms != null && (latest == null || ms > latest)) latest = ms;
    }
    if (latest == null) {
      generatedEl.hidden = true;
      return;
    }
    generatedEl.textContent = 'Latest Apartment Update ' + fmtDate(new Date(latest).toISOString());
    generatedEl.prepend(icon('clock'));
    generatedEl.hidden = false;
  }

  async function init() {
    let data;
    try {
      const res = await fetch('listings.json');
      if (!res.ok) throw new Error('HTTP ' + res.status);
      data = await res.json();
    } catch (err) {
      errorEl.hidden = false;
      errorEl.textContent =
        'Could not load listings.json (' + err.message + '). Run: .venv/bin/python scripts/export_viewer.py';
      return;
    }
    listings = Array.isArray(data.listings) ? data.listings : [];
    for (const r of listings) byId.set(String(r.id), r);
    setLatestUpdateChip(listings);
    buildDistrictBar();
    buildPriceRange();
    petsEl.value = DEFAULT_PETS;
    for (const [name, btn] of Object.entries(toggles)) {
      btn.setAttribute('aria-pressed', DEFAULT_TOGGLES[name] ? 'true' : 'false');
    }
    apply();
  }

  init();
})();