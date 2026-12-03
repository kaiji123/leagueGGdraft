'use strict';
/* DraftLab front end: draft board, champion pool, recommendations and the decision network. */

const $ = (s, el = document) => el.querySelector(s);
const SVGNS = 'http://www.w3.org/2000/svg';
const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
const signed = (x) => `${x >= 0 ? '+' : '−'}${Math.abs(x * 100).toFixed(1)}%`;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

const S = {
  meta: null,
  champ: new Map(),       // id -> champion info
  icons: new Map(),       // id -> image url
  itemIcons: new Map(),   // normalized item name -> image url
  order: [],              // [{type, side}] x 20
  slots: null,            // side -> type -> [draft step indices]
  renderedActions: [],    // last board state, used to animate only changed picks/bans
  teams: { blue: '', red: '' },
  actions: [],            // champion ids in draft order
  alts: {},               // step -> candidates shown when that step was decided
  wp: {},                 // number of actions -> blue win prob after them
  locked: [],             // Fearless: champions picked in earlier games of the series
  seriesGames: [],        // Fearless: earlier games [{actions, teams}]
  fearless: true,
  method: 'bayes',
  width: 5,
  depth: 2,
  role: -1,
  search: '',
  sort: 'rec',
  analysis: null,
  analysisKey: null,
  mapMarks: {},
  mapMarkPinned: null,
  replay: null,
  undo: [],
  reqId: 0,
};

/* ------------------------------------------------------------------ helpers */
function el(tag, attrs = {}, html) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  if (html !== undefined) e.innerHTML = html;
  return e;
}
function svg(tag, attrs = {}) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}
function iconHTML(id) {
  const url = S.icons.get(id);
  const c = S.champ.get(id);
  if (url) return `<img src="${url}" alt="${esc(c ? c.name : '')}" loading="lazy">`;
  return esc(c ? c.name.slice(0, 2) : '?');
}
const nameOf = (id) => (S.champ.get(id) || { name: '?' }).name;
const teamName = (id) => (S.meta.teams.find((t) => t.id === id) || {}).name;
const sideLabel = (s) => (s === 'blue' ? 'Blue' : 'Red');
const stateKey = () => `${S.actions.join(',')}|${S.method}|${S.teams.blue}|${S.teams.red}|${S.locked.join(',')}|${S.fearless}`;
const finiteMapCoordinate = (value) => typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 100;
const MAP_MARK_PROMPT = 'Hover or focus a map mark for details; click or press Enter to keep it selected. Use the list to inspect overlapping marks.';
function mapTimeLabel(seconds) {
  if (typeof seconds !== 'number' || !Number.isFinite(seconds) || seconds < 0) return '—';
  const total = Math.round(seconds);
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`;
}
function stepLabel(i) {
  const o = S.order[i];
  const n = S.slots[o.side][o.type].indexOf(i) + 1;
  return `${o.side === 'blue' ? 'B' : 'R'} ${o.type === 'ban' ? 'BAN' : 'PICK'} ${n}`;
}
function animateChangedSlot(slot, step, champ, previous) {
  if (!champ) { slot.classList.remove('just-filled'); return; }
  if (previous[step] === champ) return;
  slot.classList.remove('just-filled');
  void slot.offsetWidth;
  slot.classList.add('just-filled');
}
function unavailable() {
  return new Set([...S.actions, ...(S.fearless ? S.locked : [])]);
}
function picksOf(actions) {
  return actions.filter((_, i) => S.order[i] && S.order[i].type === 'pick');
}
function snapshot() {
  S.undo.push(structuredClone({
    actions: S.actions, alts: S.alts, wp: S.wp, locked: S.locked, seriesGames: S.seriesGames, teams: S.teams,
  }));
  if (S.undo.length > 200) S.undo.shift();
}
function onTrack() {
  const r = S.replay;
  return r && S.actions.every((c, i) => r.actual[i] === c);
}

/* ------------------------------------------------------------------ boot */
async function boot() {
  const meta = await (await fetch('/api/meta')).json();
  S.meta = meta;
  if (!meta.methods[S.method] || !meta.methods[S.method].available) S.method = 'stats';
  S.order = meta.order;
  S.slots = { blue: { ban: [], pick: [] }, red: { ban: [], pick: [] } };
  meta.order.forEach((o, i) => S.slots[o.side][o.type].push(i));
  for (const c of meta.champions) S.champ.set(c.id, c);
  $('#data-info').textContent = `${meta.info.games} pro games · ${meta.info.from} → ${meta.info.to}`;

  setupControls();
  refresh();
  loadIcons().then(() => { renderBoard(); renderGrid(); renderAnalysis(); });
  loadItemIcons().then(() => renderItemTimings());
}

async function loadIcons() {
  const norm = (s) => s.toLowerCase().replace(/[^a-z0-9]/g, '');
  try {
    const versions = await (await fetch('https://ddragon.leagueoflegends.com/api/versions.json')).json();
    const v = versions[0];
    const data = await (await fetch(`https://ddragon.leagueoflegends.com/cdn/${v}/data/en_US/champion.json`)).json();
    const by = new Map();
    for (const c of Object.values(data.data)) {
      const url = `https://ddragon.leagueoflegends.com/cdn/${v}/img/champion/${c.image.full}`;
      by.set(norm(c.name), url);
      by.set(norm(c.id), url);
    }
    for (const c of S.meta.champions) {
      const u = by.get(norm(c.name));
      if (u) S.icons.set(c.id, u);
    }
  } catch (e) {
    console.warn('Champion icons unavailable (offline?)', e);
  }
}

function normalizeItemName(name) {
  return String(name || '').toLowerCase().replace(/[^a-z0-9]/g, '');
}

function buildItemIconMap(items, version) {
  const candidates = new Map();
  const versionPath = encodeURIComponent(String(version || ''));
  if (!versionPath) return new Map();
  for (const item of Object.values(items || {})) {
    const key = normalizeItemName(item?.name);
    const full = item?.image?.full;
    if (!key || typeof full !== 'string' || !/^[a-z0-9_.-]+$/i.test(full)) continue;
    const url = `https://ddragon.leagueoflegends.com/cdn/${versionPath}/img/item/${encodeURIComponent(full)}`;
    if (!candidates.has(key)) candidates.set(key, new Set());
    candidates.get(key).add(url);
  }
  return new Map([...candidates].filter(([, urls]) => urls.size === 1).map(([key, urls]) => [key, [...urls][0]]));
}

async function loadItemIcons() {
  try {
    const versions = await (await fetch('https://ddragon.leagueoflegends.com/api/versions.json')).json();
    const version = Array.isArray(versions) ? versions[0] : null;
    if (typeof version !== 'string' || !version) throw new Error('No Data Dragon version available');
    const catalog = await (await fetch(`https://ddragon.leagueoflegends.com/cdn/${encodeURIComponent(version)}/data/en_US/item.json`)).json();
    S.itemIcons = buildItemIconMap(catalog?.data, version);
  } catch (e) {
    console.warn('Item icons unavailable (offline?)', e);
  }
}

/* ------------------------------------------------------------------ controls */
function setupControls() {
  const msel = $('#method');
  for (const [key, m] of Object.entries(S.meta.methods)) {
    if (key.startsWith('_')) continue;
    const o = el('option', { value: key }, esc(m.name) + (m.available ? '' : ' (not trained)'));
    if (!m.available) { o.disabled = true; o.title = m.reason; }
    msel.append(o);
  }
  msel.value = S.method;
  msel.addEventListener('change', () => { S.method = msel.value; analyze(); });
  $('#map-role').addEventListener('change', renderMapEvents);
  $('#map-view').addEventListener('change', renderMapEvents);
  $('#map-group').addEventListener('change', renderMapEvents);
  setupMapMarkInteractions();

  for (const side of ['blue', 'red']) {
    const sel = $(`.team-select[data-side="${side}"]`);
    sel.append(el('option', { value: '' }, `Any ${side} team`));
    for (const t of S.meta.teams) sel.append(el('option', { value: t.id }, `${esc(t.name)} (${t.games})`));
    sel.addEventListener('change', () => { snapshot(); S.teams[side] = sel.value; refresh(); });
  }

  const rf = $('#role-filter');
  ['All', ...S.meta.roles].forEach((r, i) => {
    const b = el('button', { type: 'button', class: i === 0 ? 'on' : '' }, r === 'Support' ? 'Sup' : r === 'Jungle' ? 'Jgl' : r);
    b.addEventListener('click', () => {
      S.role = i - 1;
      rf.querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b));
      renderGrid();
    });
    rf.append(b);
  });
  $('#search').addEventListener('input', (e) => { S.search = e.target.value.trim().toLowerCase(); renderGrid(); });
  $('#search').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      const first = $('#champ-grid .champ:not(.off)');
      if (first) first.click();
    }
  });
  $('#sort').addEventListener('change', (e) => { S.sort = e.target.value; renderGrid(); });

  $('#btn-undo').addEventListener('click', undo);
  $('#btn-reset').addEventListener('click', () => {
    snapshot();
    Object.assign(S, { actions: [], alts: {}, wp: {}, locked: [], seriesGames: [], replay: null });
    refresh();
  });
  document.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'z' && document.activeElement.tagName !== 'INPUT') { e.preventDefault(); undo(); }
  });

  $('#fearless').addEventListener('change', (e) => { S.fearless = e.target.checked; refresh(); });
  $('#btn-next-game').addEventListener('click', nextGame);
  $('#btn-swap').addEventListener('click', () => {
    snapshot();
    S.teams = { blue: S.teams.red, red: S.teams.blue };
    refresh();
  });

  for (const [id, key] of [['width', 'width'], ['depth', 'depth']]) {
    const inp = $(`#${id}`);
    inp.addEventListener('input', () => { S[key] = +inp.value; $(`#${id}-v`).textContent = inp.value; analyze(); });
  }

  $('#btn-load').addEventListener('click', openLoadDialog);
  $('#series-search').addEventListener('input', renderSeriesList);
  $('#btn-lab').addEventListener('click', openLab);
  $('#rp-next').addEventListener('click', replayNext);
  $('#rp-end').addEventListener('click', async () => { while (onTrack() && S.actions.length < 20) await replayNext(); });
  $('#rp-close').addEventListener('click', () => { S.replay = null; refresh(); });
}

function undo() {
  const prev = S.undo.pop();
  if (!prev) return;
  Object.assign(S, prev);
  refresh();
}

/* ------------------------------------------------------------------ draft actions */
function rememberAlternatives() {
  const a = S.analysis;
  if (a && S.analysisKey === stateKey() && a.step === S.actions.length) {
    S.alts[a.step] = a.candidates.slice(0, 6);
    S.wp[a.step] = a.winProb;
  }
}

function scoreReplay(champ) {
  const r = S.replay;
  const a = S.analysis;
  if (!r || !onTrack() || r.actual[S.actions.length] !== champ) return;
  if (!a || S.analysisKey !== stateKey()) return;
  const rank = a.candidates.findIndex((c) => c.champ === champ);
  r.n += 1;
  if (rank === 0) r.top1 += 1;
  if (rank >= 0 && rank < 5) r.top5 += 1;
}

function commit(champ) {
  if (S.actions.length >= 20 || unavailable().has(champ)) return Promise.resolve();
  snapshot();
  scoreReplay(champ);
  rememberAlternatives();
  S.actions = [...S.actions, champ];
  return refresh();
}

function commitPath(path) {
  // path: list of tree nodes from the root's child down to the clicked node
  snapshot();
  rememberAlternatives();
  let parent = S.analysis.tree;
  for (const node of path) {
    const step = S.actions.length;
    if (!S.alts[step]) S.alts[step] = parent.children.map((c) => ({ ...c, children: undefined }));
    S.wp[step] = parent.winProb;
    scoreReplay(node.champ);
    S.actions = [...S.actions, node.champ];
    parent = node;
  }
  return refresh();
}

function branch(step, champ) {
  snapshot();
  S.actions = [...S.actions.slice(0, step), champ];
  for (const k of Object.keys(S.alts)) if (+k > step) delete S.alts[k];
  for (const k of Object.keys(S.wp)) if (+k > step) delete S.wp[k];
  return refresh();
}

function nextGame() {
  if (S.actions.length < 20) return;
  snapshot();
  S.seriesGames = [...S.seriesGames, { actions: S.actions, teams: { ...S.teams } }];
  S.locked = [...new Set([...S.locked, ...picksOf(S.actions)])];
  Object.assign(S, { actions: [], alts: {}, wp: {}, replay: null });
  refresh();
}

/* ------------------------------------------------------------------ analysis */
function refresh() {
  renderBoard();
  renderGrid();
  renderSeries();
  renderReplay();
  renderItemTimings();
  return analyze();
}

async function analyze() {
  const id = ++S.reqId;
  const key = stateKey();
  renderItemTimings();
  renderMapEvents();
  const body = {
    actions: S.actions, teams: S.teams, locked: S.fearless ? S.locked : [],
    width: S.width, depth: S.depth, method: S.method,
  };
  try {
    const res = await fetch('/api/analyze', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
    const j = await res.json();
    if (id !== S.reqId) return;
    if (j.error) throw new Error(j.error);
    S.analysis = j;
    S.analysisKey = key;
    S.wp[j.step] = j.winProb;
    renderAnalysis();
  } catch (e) {
    if (id === S.reqId) $('#wb-note').textContent = `⚠ ${e.message}`;
  }
}

function renderAnalysis() {
  if (!S.analysis) return;
  renderBoard();
  renderWinbar();
  renderRecs();
  renderGrid();
  renderNetwork();
  renderReplay();
  renderItemTimings();
  renderMapEvents();
}

function renderItemTimings() {
  const section = $('#item-timings');
  const a = S.analysis;
  if (!a || S.actions.length !== 20 || S.analysisKey !== stateKey() || a.step !== 20) {
    section.classList.add('hidden');
    return;
  }
  const data = a.itemTimings;
  section.classList.remove('hidden');
  const note = $('#item-timings-note');
  const list = $('#item-matchups');
  const model = data?.model;
  const modelStatus = $('#item-model-status');
  const modelMetrics = $('#item-model-metrics');
  const finite = (n) => typeof n === 'number' && Number.isFinite(n);
  const count = (n) => Number.isSafeInteger(n) && n >= 0 ? String(n) : '—';
  const validProbability = (n) => finite(n) && n >= 0 && n <= 1;
  const probability = (n) => validProbability(n) ? pct(n, 1) : '—';
  modelStatus.textContent = model?.available
    ? (model.message || 'Conditional item model available.')
    : (model?.message || 'Conditional item model is unavailable.');
  const metrics = [];
  const loss = (n) => finite(n) && n >= 0 ? n.toFixed(4) : null;
  const modelLoss = loss(model?.test_log_loss);
  const baselineLoss = loss(model?.baseline_log_loss);
  const noTimingLoss = loss(model?.no_timing_log_loss);
  if (modelLoss !== null) metrics.push(`Model log loss: ${modelLoss}`);
  if (baselineLoss !== null) metrics.push(`Baseline log loss: ${baselineLoss}`);
  if (noTimingLoss !== null) metrics.push(`No-timing log loss: ${noTimingLoss}`);
  if (count(model?.test_games) !== '—') metrics.push(`Test games: ${count(model.test_games)}`);
  const comparisons = [];
  if (modelLoss !== null) {
    for (const [label, value, formatted] of [['baseline', model?.baseline_log_loss, baselineLoss], ['no-timing model', model?.no_timing_log_loss, noTimingLoss]]) {
      if (formatted !== null) comparisons.push(`${model.test_log_loss < value ? 'better than' : model.test_log_loss > value ? 'worse than' : 'equal to'} ${label}`);
    }
  }
  modelMetrics.textContent = metrics.length
    ? `Held-out observed purchases, weighted equally by game and side · ${metrics.join(' · ')}. Lower log loss is better${comparisons.length ? `; model is ${comparisons.join(' and ')}` : ''}. Tiny differences may not be meaningful.`
    : '';
  if (!data || !data.available) {
    note.textContent = data?.message || 'Historical item timings are not available.';
    list.innerHTML = '';
    return;
  }
  note.textContent = 'Up to four most frequent item types per champion; median time is calculated from the first recorded purchase clock in each game. Purchase games and outcome games may differ.';
  const timeLabel = (seconds) => {
    if (!finite(seconds) || seconds < 0) return '—';
    const total = Math.round(seconds);
    return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`;
  };
  const rateTile = (label, value, detail, kind) => {
    const rate = validProbability(value);
    const fill = rate ? ` style="--rate:${(value * 100).toFixed(1)}%"` : '';
    return `<div class="item-rate ${kind}${rate ? '' : ' unavailable'}">
      <span class="item-rate-label">${label}</span><strong>${probability(value)}</strong>
      <span class="item-rate-track"${fill}><i></i></span><small>${detail}</small>
    </div>`;
  };
  const itemIcon = (name) => {
    const label = String(name ?? 'Unknown item');
    const url = S.itemIcons.get(normalizeItemName(label));
    return `<span class="item-icon" aria-hidden="true"><span class="item-icon-fallback">◈</span>${url ? `<img src="${esc(url)}" alt="" loading="lazy">` : ''}</span>`;
  };
  const sideCard = (side, champ, stats) => {
    stats = stats || {};
    const source = stats.source === 'matchup' ? `Exact matchup · ${count(stats.games)} games`
      : stats.source === 'champion_role' ? `Champion/role/side fallback · ${count(stats.games)} games`
        : 'No matched history';
    const itemList = Array.isArray(stats.items) ? stats.items : [];
    const items = itemList.length
      ? `<ul>${itemList.map((item) => {
        const name = item?.name ?? 'Unknown item';
        const historical = `${count(item?.wins)} wins / ${count(item?.outcome_games)} games`;
        const hasEstimate = model?.available && validProbability(item?.ml_win_probability);
        const conditional = hasEstimate ? 'At median purchase time'
          : model?.available ? 'Estimate unavailable · sparse history' : 'Model unavailable';
        return `<li class="item-entry">
          <div class="item-row">${itemIcon(name)}<span class="item-name">${esc(name)}</span><b>${timeLabel(item?.median_seconds)}</b></div>
          <small class="item-purchases">Purchased in ${count(item?.games)} / ${count(stats.games)} matched games</small>
          <div class="item-rates">
            ${rateTile('Historical win rate', item?.observed_win_rate, historical, 'historical')}
            ${rateTile('ML conditional estimate', model?.available ? item?.ml_win_probability : null, conditional, 'conditional')}
          </div>
        </li>`;
      }).join('')}</ul>`
      : `<p class="item-no-data">${Number.isSafeInteger(stats.games) && stats.games > 0 ? `No timed purchases in ${count(stats.games)} matched games.` : 'No matched historical games.'}</p>`;
    return `<div class="item-side ${side}"><div class="item-side-head"><b>${champ ? esc(nameOf(champ)) : 'Role unassigned'}</b><span>${source}</span></div>${items}</div>`;
  };
  list.innerHTML = (Array.isArray(data.matchups) ? data.matchups : []).map((matchup) => `
    <article class="item-matchup">
      <h3>${esc(matchup.role)}</h3>
      <div class="item-lane"><span>${matchup.blue_champ ? esc(nameOf(matchup.blue_champ)) : '—'}</span><i>vs</i><span>${matchup.red_champ ? esc(nameOf(matchup.red_champ)) : '—'}</span></div>
      ${sideCard('blue', matchup.blue_champ, matchup.blue)}
      ${sideCard('red', matchup.red_champ, matchup.red)}
    </article>`).join('');
  list.querySelectorAll('.item-icon img').forEach((image) => {
    const icon = image.closest('.item-icon');
    const loaded = () => icon?.classList.add('loaded');
    image.addEventListener('load', loaded, { once: true });
    image.addEventListener('error', () => image.remove(), { once: true });
    if (image.complete && image.naturalWidth > 0) loaded();
  });
}

/* Map coordinates are 0–100 with blue base bottom-left (y grows upward). */
function mapZone(x, y) {
  const near = (cx, cy, r) => Math.hypot(x - cx, y - cy) < r;
  if (near(67, 30, 8)) return 'Dragon pit';
  if (near(33, 70, 8)) return 'Baron pit';
  if (x < 26 && y < 26) return 'Blue base';
  if (x > 74 && y > 74) return 'Red base';
  if (x < 15 || y > 85) return x + y < 100 ? 'Top lane (blue half)' : 'Top lane (red half)';
  if (y < 15 || x > 85) return x + y < 100 ? 'Bot lane (blue half)' : 'Bot lane (red half)';
  if (Math.abs(x - y) < 9) return x + y < 100 ? 'Mid lane (blue half)' : 'Mid lane (red half)';
  if (Math.abs(x + y - 100) < 9) return y > x ? 'Top river' : 'Bot river';
  return `${x + y < 100 ? 'Blue' : 'Red'} jungle, ${y > x ? 'top side' : 'bot side'}`;
}

const MAP_TYPE = {
  historical: { name: 'Lane kills', one: 'kill', many: 'kills' },
  gank: { name: 'Early jungler kills', one: 'jungler kill', many: 'jungler kills' },
};
const MAP_SIDE_COLOR = { blue: '#4da3ff', red: '#ff5964' };

// Small symbol per event type, centred on 0,0: kills = diamond with a cross, jungler kills = claw triangle.
function mapGlyph(kind, size, fill) {
  const s = size;
  if (kind === 'gank') {
    return `<path class="map-glyph" d="M0 ${-s} L${s * 0.95} ${s * 0.75} L${-s * 0.95} ${s * 0.75} Z" fill="${fill}"/>
      <path class="map-glyph-ink" d="M${-s * 0.35} ${-s * 0.05} L${-s * 0.15} ${s * 0.5} M0 ${-s * 0.2} L0 ${s * 0.5} M${s * 0.35} ${-s * 0.05} L${s * 0.15} ${s * 0.5}"/>`;
  }
  return `<path class="map-glyph" d="M0 ${-s} L${s} 0 L0 ${s} L${-s} 0 Z" fill="${fill}"/>
    <path class="map-glyph-ink" d="M${-s * 0.38} ${-s * 0.38} L${s * 0.38} ${s * 0.38} M${s * 0.38} ${-s * 0.38} L${-s * 0.38} ${s * 0.38}"/>`;
}

// Greedy clustering in SVG units: biggest bins seed groups, nearby bins join the closest group.
function clusterMapPoints(points, radius) {
  const groups = [];
  for (const p of [...points].sort((a, b) => b.count - a.count)) {
    let best = null;
    let bestDistance = Infinity;
    for (const g of groups) {
      const d = Math.hypot(g.px - p.px, g.py - p.py);
      if (d <= radius && d < bestDistance) { best = g; bestDistance = d; }
    }
    if (!best) { groups.push({ px: p.px, py: p.py, total: p.count, points: [p] }); continue; }
    const total = best.total + p.count;
    best.px = (best.px * best.total + p.px * p.count) / total;
    best.py = (best.py * best.total + p.py * p.count) / total;
    best.total = total;
    best.points.push(p);
  }
  return groups.sort((a, b) => b.total - a.total);
}

function mapGroupSummary(mark) {
  const bySide = { blue: [], red: [] };
  for (const p of mark.points) bySide[p.side].push(p);
  return ['blue', 'red'].map((side) => {
    const rows = bySide[side];
    const total = rows.reduce((n, p) => n + p.count, 0);
    if (!total) return null;
    const parts = new Map();
    for (const p of rows) {
      const key = mark.kind === 'gank' ? `on ${p.victimRole}` : `${p.role} (${p.champion})`;
      parts.set(key, (parts.get(key) || 0) + p.count);
    }
    const detail = [...parts].sort((a, b) => b[1] - a[1]).map(([k, n]) => `${k} ${n}`).join(', ');
    const who = mark.kind === 'gank' ? `jungler ${rows[0].champion}` : 'kills';
    return { side, total, text: `${sideLabel(side)} ${who}: ${total} · ${detail}` };
  }).filter(Boolean);
}

function mapGroupDescription(mark, pinned) {
  const type = MAP_TYPE[mark.kind];
  const lines = mapGroupSummary(mark).map((row) => row.text);
  const sources = new Map();
  for (const p of mark.points) {
    const label = p.source === 'matchup' ? `exact matchup, ${p.games} games`
      : p.source === 'champion_role' ? `champion/role fallback, ${p.games} games` : 'no matched history';
    sources.set(`${sideLabel(p.side)} ${p.role}`, label);
  }
  const head = mark.points.length > 1
    ? `${type.name} · ${mark.zone}: ${mark.total} ${type.many} grouped from ${mark.points.length} nearby spots`
    : `${type.name} · ${mark.zone}: ${mark.total} ${mark.total === 1 ? type.one : type.many} at this spot`;
  return `${pinned ? 'Selected' : 'Preview'} · ${head}\n${lines.join('\n')}\nHistory: ${[...sources].map(([k, v]) => `${k} (${v})`).join('; ')}\nHistorical aggregates of victim positions at the kill event, not future kill probabilities or gank routes.`;
}

function mapMarkDescription(mark, pinned = false) {
  if (mark.group) return mapGroupDescription(mark, pinned);
  const side = sideLabel(mark.side);
  const gameCount = (value) => Number.isSafeInteger(value) && value >= 0 ? value : 'unknown';
  const source = mark.source === 'matchup'
    ? `Exact champion-vs-champion matchup (${gameCount(mark.games)} games)`
    : mark.source === 'champion_role'
      ? `Champion/role/side fallback (${gameCount(mark.games)} games; opponents vary across this sample)`
      : 'No matched matchup history';
  const mappedSample = `${gameCount(mark.locationGames)} games with mapped positions`;
  const matchup = `${mark.blueChampion} vs ${mark.redChampion}`;
  const markDetails = mark.kind === 'hotspot'
    ? `Hotspot region ${mark.column + 1}, ${mark.row + 1} of 5: ${mark.count} of ${mark.total} mapped direct role-matchup kills (${Math.round(mark.share * 100)}%).`
    : mark.kind === 'gank'
      ? `500-unit bin near ${mark.x}, ${mark.y}: ${mark.count} early jungler kills on an enemy ${mark.victimRole} player.`
      : `500-unit map bin centered near ${mark.x}, ${mark.y} on the relative 0–100 grid: ${mark.count} mapped direct role-matchup kills.`;
  const kind = mark.kind === 'hotspot' ? 'Estimated historical-frequency hotspot'
    : mark.kind === 'gank' ? 'Early jungler kill snapshot (gank proxy)' : 'Historical kill location';
  return `${pinned ? 'Selected' : 'Preview'} · ${kind} · ${side} side\nRole: ${mark.role} · Selected draft matchup: ${matchup}\n${side} champion: ${mark.sideChampion}\nHistory source: ${source}\nLocation coverage: ${mappedSample}${mark.kind === 'gank' ? ' across all enemy laner roles' : ''}\n${markDetails}\nThese are historical aggregates, not future kill probabilities. Positions are victim event-state snapshots, not exact kill coordinates, routes or gank attempts.`;
}

function mapMarkLabel(mark) {
  if (mark.kind === 'hotspot' && mark.entries) {
    return `Kill hotspot in ${mark.zone}: ${mark.entries.map((e) => `${e.champion} ${e.role} ${Math.round(e.share * 100)}%`).join(', ')}`;
  }
  if (mark.group) {
    const type = MAP_TYPE[mark.kind];
    const sides = mapGroupSummary(mark).map((row) => `${sideLabel(row.side)} ${row.total}`).join(', ');
    return `${type.name} in ${mark.zone}: ${mark.total} ${mark.total === 1 ? type.one : type.many} (${sides})`;
  }
  const place = mark.kind === 'hotspot'
    ? `region ${mark.column + 1}, ${mark.row + 1}, ${Math.round(mark.share * 100)}%`
    : `500-unit bin centered near ${mark.x}, ${mark.y}`;
  const kind = mark.kind === 'hotspot' ? 'estimated hotspot'
    : mark.kind === 'gank' ? `early jungler kill on ${mark.victimRole}` : 'historical kill location';
  return `${sideLabel(mark.side)} ${kind} for ${mark.role}, ${place}, ${mark.count} ${mark.count === 1 ? 'kill' : 'kills'}`;
}

function mapSourceTag(source, games) {
  if (source === 'matchup') return `<span class="mp-tag exact" title="Games where exactly these two champions met in this role">Exact matchup · ${games} games</span>`;
  if (source === 'champion_role') return `<span class="mp-tag fallback" title="Too few games of this exact matchup, so this uses all of the champion's games in this role and side; opponents vary">Champion history · ${games} games</span>`;
  return '<span class="mp-tag none">No history</span>';
}

function mapChampChip(champId, name, side, dim = false) {
  return `<span class="mp-champ ${side}${dim ? ' dim' : ''}"><span class="mp-icon">${champId ? iconHTML(champId) : ''}</span><span>${esc(name)}</span></span>`;
}

function mapPopupHTML(mark, pinned) {
  const glyphKind = mark.kind === 'hotspot' ? null : mark.kind;
  const glyph = glyphKind ? `<svg viewBox="-12 -12 24 24" class="mp-glyph" aria-hidden="true">${mapGlyph(glyphKind, 10, '#f0b44c')}</svg>` : '<i class="mp-heat"></i>';
  const title = mark.kind === 'hotspot' ? 'Kill hotspot' : MAP_TYPE[mark.kind].name;
  const zone = mark.zone || mapZone(mark.column * 20 + 10, mark.row * 20 + 10);
  const head = `<header class="mp-head">${glyph}<div><b>${esc(title)}</b><small>${esc(zone)}</small></div>${pinned ? '<button type="button" class="mp-close" aria-label="Close">×</button>' : ''}</header>`;
  if (mark.kind === 'hotspot') {
    const rows = mark.entries.map((e) => {
      const pct = Math.round(e.share * 100);
      return `<li class="mp-row ${e.side}">${mapChampChip(e.champId, e.champion, e.side)}
        <span class="mp-sub">${esc(e.role)}</span>
        <span class="mp-count"><i style="width:${pct}%"></i><b>${pct}%</b></span>
        <small class="mp-detail">${e.count} of ${e.total} kills · ${e.source === 'matchup' ? `exact matchup, ${e.games} games` : `champion history, ${e.games} games`}</small></li>`;
    }).join('');
    return `${head}
      <p class="mp-lead">Share of each champion's kills that happened in this area</p>
      <ul class="mp-rows">${rows}</ul>
      <footer><span class="mp-note">Past games, not a forecast</span></footer>`;
  }
  // grouped kills: one row per champion (side + role), biggest first
  const rows = new Map();
  for (const point of mark.points) {
    const key = `${point.side}|${point.role}`;
    const row = rows.get(key) || { ...point, count: 0, victims: new Map() };
    row.count += point.count;
    row.victims.set(point.victimRole, (row.victims.get(point.victimRole) || 0) + point.count);
    rows.set(key, row);
  }
  const sorted = [...rows.values()].sort((a, b) => b.count - a.count);
  const max = sorted[0]?.count || 1;
  const shown = sorted.slice(0, 6);
  const rowHTML = shown.map((row) => {
    const sub = mark.kind === 'gank'
      ? [...row.victims].sort((a, b) => b[1] - a[1]).map(([role, n]) => `${role} ${n}`).join(' · ')
      : row.role;
    return `<li class="mp-row ${row.side}">${mapChampChip(row.champId, row.champion, row.side)}
      <span class="mp-sub">${esc(sub)}</span>
      <span class="mp-count"><i style="width:${Math.round((row.count / max) * 100)}%"></i><b>${row.count}</b></span></li>`;
  }).join('');
  const more = sorted.length > shown.length ? `<li class="mp-more">+${sorted.length - shown.length} more</li>` : '';
  const blue = mark.points.filter((p) => p.side === 'blue').reduce((n, p) => n + p.count, 0);
  const red = mark.total - blue;
  const unit = mark.total === 1 ? MAP_TYPE[mark.kind].one : MAP_TYPE[mark.kind].many;
  return `${head}
    <div class="mp-big"><strong>${mark.total}</strong><span>${unit}${mark.points.length > 1 ? `<small>${mark.points.length} nearby spots combined</small>` : ''}</span></div>
    <div class="mp-split"><i class="blue" style="flex:${blue}">${blue ? `Blue ${blue}` : ''}</i><i class="red" style="flex:${red}">${red ? `Red ${red}` : ''}</i></div>
    <ul class="mp-rows">${rowHTML}${more}</ul>
    <footer><span class="mp-note">${mark.kind === 'gank' ? 'Jungler kills on laners before 15:00 · ' : ''}Past games, not a forecast</span></footer>`;
}

function positionMapPopup(id) {
  const popup = $('#map-popup');
  const stage = $('#map-stage');
  const target = $(`#map-kill-points [data-map-mark="${id}"]`);
  if (!target) return;
  const box = target.getBoundingClientRect();
  const frame = stage.getBoundingClientRect();
  const width = popup.offsetWidth;
  const height = popup.offsetHeight;
  const gap = 10;
  let left = box.right - frame.left + gap;
  if (left + width > frame.width) left = box.left - frame.left - width - gap;
  if (left < 0) left = Math.max(0, Math.min(frame.width - width, box.left - frame.left + box.width / 2 - width / 2));
  let top = box.top - frame.top + box.height / 2 - height / 2;
  top = Math.max(4, Math.min(frame.height - height - 4, top));
  popup.style.left = `${Math.round(left)}px`;
  popup.style.top = `${Math.round(top)}px`;
}

function hideMapPopup() {
  const popup = $('#map-popup');
  popup.classList.add('hidden');
  popup.innerHTML = '';
  popup.dataset.state = '';
}

function showMapMarkDetails(id, pinned = false) {
  const mark = S.mapMarks[id];
  if (!mark) return;
  const popup = $('#map-popup');
  const state = `${id}|${pinned}`;
  if (popup.dataset.state === state && !popup.classList.contains('hidden')) return;
  popup.dataset.state = state;
  popup.innerHTML = mapPopupHTML(mark, pinned);
  popup.classList.remove('hidden');
  popup.classList.toggle('is-pinned', pinned);
  popup.querySelectorAll('.mp-icon img').forEach((img) => img.addEventListener('error', () => img.remove(), { once: true }));
  positionMapPopup(id);
  $('#map-mark-details').textContent = mapMarkLabel(mark);
}

function updateMapMarkSelection(id) {
  const panel = $('#map-event-map-panel');
  for (const mark of panel.querySelectorAll('[data-map-mark]')) {
    mark.setAttribute('aria-pressed', mark.dataset.mapMark === id ? 'true' : 'false');
  }
}

function clearMapMarkSelection() {
  S.mapMarkPinned = null;
  updateMapMarkSelection(null);
  hideMapPopup();
  $('#map-mark-details').textContent = '';
}

function setupMapMarkInteractions() {
  const panel = $('#map-event-map-panel');
  const findMark = (target) => target?.closest?.('[data-map-mark]');
  const relatedMarkId = (target) => findMark(target)?.dataset.mapMark;
  const restoreDetails = () => {
    if (S.mapMarkPinned && S.mapMarks[S.mapMarkPinned]) showMapMarkDetails(S.mapMarkPinned, true);
    else hideMapPopup();
  };
  const pinMark = (id) => {
    if (!S.mapMarks[id]) return;
    S.mapMarkPinned = id;
    updateMapMarkSelection(id);
    showMapMarkDetails(id, true);
  };

  panel.addEventListener('pointerover', (event) => {
    const mark = findMark(event.target);
    if (!mark || relatedMarkId(event.relatedTarget) === mark.dataset.mapMark) return;
    showMapMarkDetails(mark.dataset.mapMark);
  });
  panel.addEventListener('pointerout', (event) => {
    const mark = findMark(event.target);
    if (!mark || relatedMarkId(event.relatedTarget) === mark.dataset.mapMark) return;
    restoreDetails();
  });
  panel.addEventListener('focusin', (event) => {
    const mark = findMark(event.target);
    if (mark) showMapMarkDetails(mark.dataset.mapMark);
  });
  panel.addEventListener('focusout', (event) => {
    if (findMark(event.target)) restoreDetails();
  });
  panel.addEventListener('click', (event) => {
    if (event.target.closest('.mp-close')) { clearMapMarkSelection(); return; }
    if (event.target.closest('#map-popup')) return;
    const mark = findMark(event.target);
    if (mark) pinMark(mark.dataset.mapMark);
    else if (event.target.closest('#map-event-svg')) clearMapMarkSelection();
  });
  panel.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') {
      clearMapMarkSelection();
      return;
    }
    const mark = findMark(event.target);
    if (mark && mark.tagName?.toLowerCase() !== 'button' && (event.key === 'Enter' || event.key === ' ')) {
      event.preventDefault();
      pinMark(mark.dataset.mapMark);
    }
  });
}

function renderMapMarkList(markers) {
  const list = $('#map-mark-list');
  list.innerHTML = markers.map((mark) => {
    if (mark.group) {
      const type = MAP_TYPE[mark.kind];
      const sides = mapGroupSummary(mark).map((row) => `<i class="${row.side}">${row.total}</i>`).join('');
      return `<button type="button" class="map-mark-option group ${mark.side}" data-map-mark="${mark.id}" aria-pressed="false" aria-label="${esc(mapMarkLabel(mark))}">
        <span class="map-mark-sides">${sides}</span><span>${esc(mark.zone)}${mark.points.length > 1 ? ` · ${mark.points.length} spots` : ''}</span><b>${mark.total} ${mark.total === 1 ? type.one : type.many}</b>
      </button>`;
    }
    const side = sideLabel(mark.side);
    if (mark.kind === 'hotspot') {
      const who = mark.entries.map((e) => `<span class="mini-icon ${e.side}" title="${esc(e.champion)} · ${esc(e.role)}">${e.champId ? iconHTML(e.champId) : ''}</span>`).join('');
      return `<button type="button" class="map-mark-option group ${mark.side}" data-map-mark="${mark.id}" aria-pressed="false" aria-label="${esc(mapMarkLabel(mark))}">
        <span class="map-mark-sides">${who}</span><span>${esc(mark.zone)}</span><b>${Math.round(mark.share * 100)}%</b>
      </button>`;
    }
    const summary = mark.kind === 'hotspot'
      ? `Region ${mark.column + 1}, ${mark.row + 1} · ${Math.round(mark.share * 100)}%`
      : `${mark.kind === 'gank' ? `${mark.victimRole} · ` : ''}500-unit bin ${mark.x}, ${mark.y}`;
    return `<button type="button" class="map-mark-option ${mark.side}" data-map-mark="${mark.id}" aria-pressed="false" aria-label="${esc(mapMarkLabel(mark))}">
      <span class="map-mark-side">${esc(side)}</span><span>${esc(mark.role)} · ${esc(summary)}</span><b>${mark.count} ${mark.count === 1 ? 'kill' : 'kills'}</b>
    </button>`;
  }).join('');
  hideMapPopup();
}

function clearMapMarkDisplay() {
  S.mapMarks = {};
  S.mapMarkPinned = null;
  $('#map-kill-points').innerHTML = '';
  $('#map-mark-list').innerHTML = '';
  $('#map-objectives').innerHTML = '';
  hideMapPopup();
  $('#map-mark-details').textContent = '';
}

function renderMapEvents() {
  const section = $('#map-events');
  const a = S.analysis;
  clearMapMarkDisplay();
  if (!a || S.actions.length !== 20 || S.analysisKey !== stateKey() || a.step !== 20) {
    section.classList.add('hidden');
    $('#map-location-note').textContent = '';
    $('#map-event-matchups').innerHTML = '';
    return;
  }
  const data = a.mapEvents;
  const note = $('#map-events-note');
  const list = $('#map-event-matchups');
  const mapRole = $('#map-role');
  const mapPanel = $('#map-event-map-panel');
  const mapSvg = $('#map-event-svg');
  const mapView = $('#map-view');
  const points = $('#map-kill-points');
  const locationNote = $('#map-location-note');
  section.classList.remove('hidden');
  const clearMap = () => {
    mapRole.innerHTML = '';
    points.innerHTML = '';
    locationNote.textContent = '';
  };
  if (!data) {
    note.classList.add('map-events-note-outdated');
    note.innerHTML = 'This is an older server and does not return map-event data. In a terminal at the project root, run <code>PORT=18981 .venv/bin/python server.py</code>, then open <a href="http://127.0.0.1:18981">http://127.0.0.1:18981</a> and complete the draft again. If that port is in use, choose another unused port.';
    mapPanel.classList.add('hidden');
    clearMap();
    list.innerHTML = '';
    return;
  }
  note.classList.remove('map-events-note-outdated');
  if (!data.available) {
    note.textContent = data.message || 'Historical map events are not available.';
    mapPanel.classList.add('hidden');
    clearMap();
    list.innerHTML = '';
    return;
  }
  if (!data.complete) {
    note.textContent = data.message || 'Complete all 20 draft actions to see historical map events.';
    mapPanel.classList.add('hidden');
    clearMap();
    list.innerHTML = '';
    return;
  }
  note.textContent = 'Exact opposing-champion role matchup history is used when it has at least five games; otherwise the card labels its champion/role/side fallback. Missing clocks and unmatched players are excluded, not treated as zero.';
  mapPanel.classList.remove('hidden');
  mapSvg.classList.toggle('hidden', data.map_locations_available !== true);
  const matchups = Array.isArray(data.matchups) ? data.matchups : [];
  const previousRole = mapRole.value;
  mapRole.innerHTML = '<option value="all">All roles</option>' + matchups.filter((matchup) => Number.isSafeInteger(matchup.role_index)
    && matchup.role_index >= 0 && matchup.role_index < 5)
    .map((matchup) => `<option value="${matchup.role_index}">${esc(matchup.role)}</option>`).join('');
  const validMatchups = matchups.filter((matchup) => Number.isSafeInteger(matchup.role_index)
    && matchup.role_index >= 0 && matchup.role_index < 5);
  const selectedRole = previousRole && previousRole !== 'all'
    && validMatchups.some((matchup) => String(matchup.role_index) === previousRole) ? previousRole : 'all';
  const selectedMatchups = selectedRole === 'all' ? validMatchups
    : validMatchups.filter((matchup) => String(matchup.role_index) === selectedRole);
  const objectiveMatchup = selectedRole === 'all'
    ? validMatchups.find((matchup) => matchup.role_index === 1) || validMatchups[0]
    : selectedMatchups[0];
  if (objectiveMatchup) {
    const objectiveSide = (side) => {
      const stats = objectiveMatchup[side] || {};
      const source = stats.source === 'matchup' ? 'exact matchup' : stats.source === 'champion_role'
        ? 'champion/role/side fallback; opponents vary' : 'no matched history';
      const metric = (key, name) => {
        const n = stats[`first_${key}_games`];
        const seconds = stats[`first_${key}_seconds`];
        if (key === 'baron' && data.baron_events_available !== true) {
          return `<div><span>${name}</span><strong>—</strong><small>Rebuild map cache and restart server</small></div>`;
        }
        if (!Number.isSafeInteger(n) || n < 1 || mapTimeLabel(seconds) === '—') {
          return `<div><span>${name}</span><strong>—</strong><small>No timed observations</small></div>`;
        }
        const p25 = mapTimeLabel(stats[`first_${key}_p25_seconds`]);
        const p75 = mapTimeLabel(stats[`first_${key}_p75_seconds`]);
        const range = n >= 4 && p25 !== '—' && p75 !== '—' ? ` · middle 50% ${p25}–${p75}` : '';
        return `<div><span>${name}</span><strong>${mapTimeLabel(seconds)}</strong><small>Median · ${n} timed ${n === 1 ? 'game' : 'games'}${range}</small></div>`;
      };
      return `<div class="map-objective-side ${side}"><b>${sideLabel(side)} history</b><small>${source}</small><div class="map-objective-metrics">${metric('dragon', 'First elemental dragon')}${metric('baron', 'First Baron')}</div></div>`;
    };
    $('#map-objectives').innerHTML = `<p>Historical objective timing · ${esc(objectiveMatchup.role)}${selectedRole === 'all' ? ' (select a role to change)' : ''}</p><div class="map-objective-sides">${objectiveSide('blue')}${objectiveSide('red')}</div><small>Median first timed recorded event for either side; an earlier untimed event may be missed. Side samples may differ and exclude missing events; this is not a validated future prediction.</small>`;
  }
  if (!selectedMatchups.length) {
    points.innerHTML = '';
    locationNote.textContent = 'No role-matched historical games are available for this draft.';
    renderMapMarkList([]);
  } else {
    mapRole.value = selectedRole;
    const view = mapView.value || 'history';
    if (data.map_locations_available !== true || (view === 'gank' && data.jungle_locations_available !== true)) {
      points.innerHTML = '';
      locationNote.textContent = data.message || 'Kill locations are not in this cache. Rebuild with .venv/bin/python pipeline/extract_map_events.py, restart the server, and refresh.';
    } else {
      const markers = [];
      const pointMarkup = [];
      const rawPoints = [];
      const rawHotspots = [];
      const coverageNotes = [];
      const coverageRows = [];
      const displayedMatchups = view === 'gank' ? validMatchups.filter((matchup) => matchup.role_index === 1) : selectedMatchups;
      for (const selected of displayedMatchups) {
      const locationKey = view === 'gank' ? 'jungle_kill_locations' : 'map_locations';
      const gamesKey = view === 'gank' ? 'jungle_location_games' : 'location_games';
      const locationRows = (side) => (Array.isArray(selected[side]?.[locationKey]) ? selected[side][locationKey] : [])
        .filter((location) => finiteMapCoordinate(location?.x) && finiteMapCoordinate(location?.y)
          && Number.isSafeInteger(location.count) && location.count > 0
          && (view !== 'gank' || (Number.isSafeInteger(location.victim_role) && [0, 2, 3, 4].includes(location.victim_role)
            && (selectedRole === 'all' || selectedRole === '1' || String(location.victim_role) === selectedRole))));
      const sideLabel = (side) => side === 'blue' ? 'Blue' : 'Red';
      const mappedGames = (side) => Number.isSafeInteger(selected[side]?.[gamesKey]) && selected[side][gamesKey] >= 0
        ? selected[side][gamesKey] : null;
      const regionCounts = (side) => {
        const regions = new Map();
        for (const location of locationRows(side)) {
          const column = Math.min(4, Math.floor(location.x / 20));
          const row = Math.min(4, Math.floor(location.y / 20));
          const key = `${column}:${row}`;
          const region = regions.get(key) || { column, row, count: 0 };
          region.count += location.count;
          regions.set(key, region);
        }
        return [...regions.values()].sort((first, second) => second.count - first.count
          || first.row - second.row || first.column - second.column);
      };
      const sample = (side) => {
        const regions = regionCounts(side);
        const kills = regions.reduce((total, region) => total + region.count, 0);
        return { regions, kills, games: mappedGames(side) };
      };
      const samples = { blue: sample('blue'), red: sample('red') };
      const mappedKills = samples.blue.kills + samples.red.kills;
      const addMarker = (mark) => {
        const id = `map-mark-${markers.length + 1}`;
        const record = {
          id,
          role: selected.role || 'Role unassigned',
          blueChampId: selected.blue_champ, redChampId: selected.red_champ,
          blueChampion: selected.blue_champ ? nameOf(selected.blue_champ) : 'Role unassigned',
          redChampion: selected.red_champ ? nameOf(selected.red_champ) : 'Role unassigned',
          sideChampion: selected[mark.side]?.champion || (mark.side === 'blue'
            ? (selected.blue_champ ? nameOf(selected.blue_champ) : 'Role unassigned')
            : (selected.red_champ ? nameOf(selected.red_champ) : 'Role unassigned')),
          source: selected[mark.side]?.source || 'none',
          games: selected[mark.side]?.games,
          locationGames: selected[mark.side]?.[gamesKey],
          ...mark,
          id,
        };
        markers.push(record);
        S.mapMarks[id] = record;
        return record;
      };
      const legendGlyph = (kind, side) => `<svg viewBox="-10 -10 20 20" aria-hidden="true">${mapGlyph(kind, 8, MAP_SIDE_COLOR[side])}</svg>`;
      $('#map-legend').innerHTML = view === 'estimate'
        ? '<span><i class="heat blue"></i>Blue hotspot</span><span><i class="heat red"></i>Red hotspot</span>'
        : `<span>${legendGlyph(view === 'gank' ? 'gank' : 'historical', 'blue')}Blue</span><span>${legendGlyph(view === 'gank' ? 'gank' : 'historical', 'red')}Red</span><span><svg viewBox="-10 -10 20 20" aria-hidden="true"><circle r="8" class="legend-ring"/></svg>Group (ring = blue/red share)</span>`;
      if (view === 'estimate') {
        const hotspotRows = ['blue', 'red'].flatMap((side) => {
          const result = samples[side];
          if (result.kills < 5 || result.games === null || result.games < 3) return [];
          return result.regions.slice(0, 3).map((region) => ({
            side, ...region, share: region.count / result.kills, games: result.games, total: result.kills,
          }));
        });
        for (const hotspot of hotspotRows) {
          const champId = selected[`${hotspot.side}_champ`];
          rawHotspots.push({ ...hotspot, role: selected.role || 'Role unassigned', champId,
            champion: champId ? nameOf(champId) : 'Role unassigned', source: selected[hotspot.side]?.source || 'none',
            games: selected[hotspot.side]?.games, locationGames: selected[hotspot.side]?.[gamesKey] });
        }
        const coverage = ['blue', 'red'].map((side) => {
          const result = samples[side];
          const games = result.games === null ? 'unknown game count' : `${result.games} games`;
          const ready = result.kills >= 5 && result.games !== null && result.games >= 3;
          return `${sideLabel(side)}: ${ready ? `${result.kills} mapped kills across ${games}` : `insufficient coverage (${result.kills} mapped kills across ${games}; needs 5 kills across 3 games)`}`;
        }).join(' · ');
        coverageNotes.push(`${selected.role}: ${coverage}`);
        coverageRows.push({ role: selected.role, blue: samples.blue, red: samples.red });
      } else {
        for (const side of ['blue', 'red']) {
          const champion = selected[side]?.champion
            || (selected[`${side}_champ`] ? nameOf(selected[`${side}_champ`]) : 'Role unassigned');
          for (const location of locationRows(side)) {
            rawPoints.push({
              side, role: selected.role || 'Role unassigned', champion, champId: selected[`${side}_champ`], count: location.count,
              x: location.x, y: location.y, px: location.x * 10, py: (100 - location.y) * 10,
              victimRole: validMatchups.find((matchup) => matchup.role_index === location.victim_role)?.role || 'laner',
              source: selected[side]?.source || 'none', games: selected[side]?.games,
            });
          }
        }
        coverageRows.push({ role: selected.role, blue: samples.blue, red: samples.red });
        coverageNotes.push(`${selected.role}: ${mappedKills} mapped kills · Blue ${samples.blue.kills} across ${samples.blue.games ?? 'unknown'} games; Red ${samples.red.kills} across ${samples.red.games ?? 'unknown'} games`);
      }
      }
      if (view === 'estimate') {
        const regions = new Map();
        for (const hotspot of rawHotspots) {
          const key = `${hotspot.column}:${hotspot.row}`;
          if (!regions.has(key)) regions.set(key, []);
          regions.get(key).push(hotspot);
        }
        for (const entries of regions.values()) {
          entries.sort((a, b) => b.share - a.share);
          const top = entries[0];
          const id = `map-mark-${markers.length + 1}`;
          const mark = { id, kind: 'hotspot', view, side: top.side, entries, column: top.column, row: top.row,
            share: top.share, count: entries.reduce((n, e) => n + e.count, 0), role: top.role,
            zone: mapZone(top.column * 20 + 10, top.row * 20 + 10) };
          markers.push(mark);
          S.mapMarks[id] = mark;
          const x = (top.column * 20 + 10) * 10;
          const y = (100 - (top.row * 20 + 10)) * 10;
          const radius = Math.round(34 + Math.max(...entries.map((e) => e.share)) * 55 + (entries.length - 1) * 6);
          const blueShare = entries.filter((e) => e.side === 'blue').length / entries.length;
          const extra = entries.length > 1
            ? `<circle class="map-count-badge" cx="${x + radius * 0.72}" cy="${y - radius * 0.72}" r="15"/><text class="map-count-text" x="${x + radius * 0.72}" y="${y - radius * 0.72}">${entries.length}</text>` : '';
          pointMarkup.push(`<g class="map-hotspot ${top.side} map-mark" data-map-mark="${id}" role="button" tabindex="0" aria-pressed="false" aria-label="${esc(mapMarkLabel(mark))}">
            <circle class="map-hotspot-glow" cx="${x}" cy="${y}" r="${radius * 1.35}" fill="url(#heat-${blueShare >= 0.5 ? 'blue' : 'red'})"/>
            <circle class="map-hotspot-area ${top.side}" cx="${x}" cy="${y}" r="${radius}"/>
            <text class="map-hotspot-label" x="${x}" y="${y}">${Math.round(top.share * 100)}%</text>
            <text class="map-hotspot-sub" x="${x}" y="${y + 26}">${esc(mark.zone)}</text>${extra}
          </g>`);
        }
      }
      if (view !== 'estimate') {
        const kind = view === 'gank' ? 'gank' : 'historical';
        const radius = Number($('#map-group').value) || 0;
        const registerGroup = (mark) => {
          const id = `map-mark-${markers.length + 1}`;
          const record = { ...mark, id, role: mark.points[0]?.role || 'Role unassigned' };
          markers.push(record);
          S.mapMarks[id] = record;
          return record;
        };
        const MIN_GROUP = 4;
        const groups = clusterMapPoints(rawPoints, radius).flatMap((group) => (group.total >= MIN_GROUP || group.points.length === 1
          ? [group] : group.points.map((point) => ({ px: point.px, py: point.py, total: point.count, points: [point] }))));
        for (const group of groups) {
          const x = group.px / 10;
          const y = 100 - group.py / 10;
          const blue = group.points.filter((p) => p.side === 'blue').reduce((n, p) => n + p.count, 0);
          const side = blue * 2 >= group.total ? 'blue' : 'red';
          const mark = registerGroup({ kind, view, group: true, side, points: group.points, total: group.total,
            count: group.total, x: Math.round(x), y: Math.round(y), zone: mapZone(x, y) });
          const cx = group.px.toFixed(1);
          const cy = group.py.toFixed(1);
          const head = `<g class="map-mark map-group-mark ${kind}" data-map-mark="${mark.id}" role="button" tabindex="0" aria-pressed="false" aria-label="${esc(mapMarkLabel(mark))}">`;
          if (group.points.length === 1) {
            const size = Math.min(32, (kind === 'gank' ? 21 : 17) + Math.sqrt(group.total) * 3);
            const badge = group.total > 1
              ? `<circle class="map-count-badge" cx="${size * 0.9}" cy="${-size * 0.9}" r="15"/><text class="map-count-text" x="${size * 0.9}" y="${-size * 0.9}">${group.total}</text>` : '';
            pointMarkup.push(`${head}<g transform="translate(${cx} ${cy})">${mapGlyph(kind, size, MAP_SIDE_COLOR[side])}${badge}</g></g>`);
            continue;
          }
          // Combined mark: donut ring split blue/red, total in the middle, type symbol as a badge.
          const r = Math.min(70, 26 + Math.sqrt(group.total) * 6);
          const circumference = 2 * Math.PI * r;
          const blueArc = (blue / group.total) * circumference;
          pointMarkup.push(`${head}<g transform="translate(${cx} ${cy})">
            <circle class="map-group-halo" r="${r + 10}"/>
            <circle class="map-group-core" r="${r}"/>
            <circle class="map-group-ring" r="${r}" stroke="${MAP_SIDE_COLOR.red}"/>
            <circle class="map-group-ring" r="${r}" stroke="${MAP_SIDE_COLOR.blue}" stroke-dasharray="${blueArc.toFixed(1)} ${circumference.toFixed(1)}" transform="rotate(-90)"/>
            <text class="map-group-count" y="1" style="font-size:${Math.round(Math.min(40, 22 + r * 0.22))}px">${group.total}</text>
            <g transform="translate(${(r * 0.78).toFixed(1)} ${(-r * 0.78).toFixed(1)})">${mapGlyph(kind, 15, '#f0b44c')}</g>
          </g></g>`);
        }
      }
      points.innerHTML = pointMarkup.join('');
      const enough = (sample) => sample.kills >= 5 && sample.games !== null && sample.games >= 3;
      const chip = (side, sample) => `<i class="${side}${enough(sample) ? '' : ' low'}" title="${sideLabel(side)}: ${sample.kills} kills with positions in ${sample.games ?? '?'} games${enough(sample) ? '' : ' (too little data: needs 5 kills in 3 games)'}">${sample.kills}</i>`;
      const caveat = view === 'gank'
        ? 'Kills by junglers on enemy laners before 15:00. Positions are where the victim was, not gank routes or attempts. Role filter = victim role.'
        : view === 'estimate'
          ? 'Areas with the largest share of each side\'s kills, needing at least 5 kills in 3 games. Shares of recorded positions, not a validated probability.'
          : 'Where the victim was at the kill, in 500-unit map bins. Not exact coordinates or gank routes; missing positions are left out.';
      const sampleNote = selectedRole === 'all' && validMatchups.length > 1 ? ' Role samples may overlap.' : '';
      locationNote.innerHTML = coverageRows.length
        ? `<div class="cov-chips"><span class="cov-label">Kills in data</span>${coverageRows.map((row) => `<span class="cov-chip"><b>${esc(row.role)}</b>${chip('blue', row.blue)}${chip('red', row.red)}</span>`).join('')}<span class="cov-info" tabindex="0" title="${esc(caveat + sampleNote)}">ⓘ</span></div>`
        : '<div class="cov-chips"><span class="cov-label">No jungler history for this draft</span></div>';
      renderMapMarkList(markers);
    }
  }
  const finite = (n) => typeof n === 'number' && Number.isFinite(n);
  const count = (n) => Number.isSafeInteger(n) && n >= 0 ? String(n) : '—';
  const timeLabel = mapTimeLabel;
  const perGame = (n) => finite(n) && n >= 0 ? n.toFixed(2) : '—';
  const sideCard = (side, champion, stats, roleIndex) => {
    stats = stats || {};
    const source = stats.source === 'matchup' ? `Exact matchup · ${count(stats.games)} games`
      : stats.source === 'champion_role' ? `Champion/role/side fallback · ${count(stats.games)} games`
        : 'No matched history';
    const lane = Number.isSafeInteger(stats.kill_games) && stats.kill_games > 0
      ? `<div class="map-event-metric"><span>Direct lane kills / deaths</span><strong>${count(stats.lane_kills)} / ${count(stats.lane_deaths)}</strong><small>${perGame(stats.lane_kills_per_game)} / ${perGame(stats.lane_deaths_per_game)} per game · ${count(stats.kill_games)} attributable-kill games</small></div>`
      : '<div class="map-event-metric unavailable"><span>Direct lane kills / deaths</span><strong>— / —</strong><small>No attributable kill telemetry</small></div>';
    const dragon = Number.isSafeInteger(stats.first_dragon_games) && stats.first_dragon_games > 0
      ? `<div class="map-event-metric"><span>First elemental dragon</span><strong>${timeLabel(stats.first_dragon_seconds)}</strong><small>Median · ${count(stats.first_dragon_games)} timed games; ${side} secured it in ${count(stats.first_dragon_secured_games)}</small></div>`
      : '<div class="map-event-metric unavailable"><span>First elemental dragon</span><strong>—</strong><small>No timed dragon observations</small></div>';
    const baron = data.baron_events_available !== true
      ? '<div class="map-event-metric unavailable"><span>First Baron</span><strong>—</strong><small>Rebuild map cache and restart server</small></div>'
      : Number.isSafeInteger(stats.first_baron_games) && stats.first_baron_games > 0
        ? `<div class="map-event-metric"><span>First Baron</span><strong>${timeLabel(stats.first_baron_seconds)}</strong><small>Median · ${count(stats.first_baron_games)} timed games; ${side} secured it in ${count(stats.first_baron_secured_games)}</small></div>`
        : '<div class="map-event-metric unavailable"><span>First Baron</span><strong>—</strong><small>No timed Baron observations</small></div>';
    const jungle = roleIndex === 1
      ? (Number.isSafeInteger(stats.jungle_laner_kill_games) && stats.jungle_laner_kill_games > 0
        ? `<div class="map-event-metric"><span>First jungle kill on an enemy laner (&lt;15:00)</span><strong>${timeLabel(stats.first_jungle_laner_kill_seconds)}</strong><small>Median · ${count(stats.jungle_laner_kill_games)} recorded kills; success probability unavailable</small></div>`
        : '<div class="map-event-metric unavailable"><span>First jungle kill on an enemy laner (&lt;15:00)</span><strong>—</strong><small>No timed kill proxy; this does not mean no gank occurred</small></div>')
      : '';
    return `<div class="map-event-side ${side}"><div class="map-event-side-head"><b>${champion ? esc(nameOf(champion)) : 'Role unassigned'}</b><span>${source}</span></div>${lane}${dragon}${baron}${jungle}</div>`;
  };
  list.innerHTML = matchups.map((matchup) => `
    <article class="map-event-matchup">
      <h3>${esc(matchup.role)}</h3>
      <div class="map-event-lane"><span>${matchup.blue_champ ? esc(nameOf(matchup.blue_champ)) : '—'}</span><i>vs</i><span>${matchup.red_champ ? esc(nameOf(matchup.red_champ)) : '—'}</span></div>
      ${sideCard('blue', matchup.blue_champ, matchup.blue, matchup.role_index)}
      ${sideCard('red', matchup.red_champ, matchup.red, matchup.role_index)}
    </article>`).join('');
}

/* ------------------------------------------------------------------ board */
function renderBoard() {
  const step = S.actions.length;
  const previous = S.renderedActions;
  const roles = (S.analysis && S.analysisKey === stateKey()) ? S.analysis.roles : { blue: {}, red: {} };
  for (const side of ['blue', 'red']) {
    $(`.team-select[data-side="${side}"]`).value = S.teams[side] || '';
    const bans = $(`.bans[data-side="${side}"]`);
    for (const i of S.slots[side].ban) {
      const c = S.actions[i];
      let d = bans.querySelector(`[data-step="${i}"]`);
      if (!d) { d = el('div', { 'data-step': i }); bans.append(d); }
      const animating = c && previous[i] === c && d.classList.contains('just-filled');
      d.className = `ban-slot${c ? ' filled' : ''}${i === step ? ' slot-active' : ''}${animating ? ' just-filled' : ''}`;
      d.title = c ? `${nameOf(c)} (ban)` : stepLabel(i);
      d.innerHTML = c ? iconHTML(c) : '';
      animateChangedSlot(d, i, c, previous);
    }
    const picks = $(`.picks[data-side="${side}"]`);
    for (const i of S.slots[side].pick) {
      const c = S.actions[i];
      const r = c ? roles[side][c] : undefined;
      let sub = c ? (r !== undefined ? S.meta.roles[r] : '') : stepLabel(i);
      if (c && S.replay && onTrack() && r !== undefined) {
        const pl = S.replay.game.players[side];
        if (pl && pl[r]) sub += ` · ${esc(pl[r])}`;
      }
      let slot = picks.querySelector(`[data-step="${i}"]`);
      if (!slot) { slot = el('div', { 'data-step': i }); picks.append(slot); }
      const animating = c && previous[i] === c && slot.classList.contains('just-filled');
      slot.className = `pick-slot${i === step ? ' slot-active' : ''}${animating ? ' just-filled' : ''}`;
      slot.innerHTML =
        `<div class="portrait">${c ? iconHTML(c) : ''}</div>
         <div class="meta"><span class="cname">${c ? esc(nameOf(c)) : '<span class="muted">—</span>'}</span><span class="sub">${sub}</span></div>`;
      animateChangedSlot(slot, i, c, previous);
    }
  }
  S.renderedActions = [...S.actions];
  const ph = $('#phase');
  const dots = S.order.map((o, i) => `<i class="${o.side} ${o.type === 'ban' ? 'ban' : ''} ${i === step ? 'now' : ''}" title="${stepLabel(i)}" style="${i < step ? '' : 'opacity:.25'}"></i>`).join('');
  if (step < 20) {
    const o = S.order[step];
    const team = teamName(S.teams[o.side]);
    ph.innerHTML = `<span>Step ${step + 1}/20 <span class="tag ${o.side}">${stepLabel(step)}</span>
      <span class="muted">${team ? esc(team) + ' to ' + o.type : sideLabel(o.side) + ' side to ' + o.type}</span></span><span class="steps">${dots}</span>`;
  } else {
    let res = '';
    if (S.replay && onTrack()) {
      const w = S.replay.game.winner;
      res = w ? ` · <span class="tag ${w}">${esc(S.replay.game[w].name)} won</span>` : '';
    }
    ph.innerHTML = `<span>Draft complete${res}</span><span class="steps">${dots}</span>`;
  }
  $('#btn-undo').disabled = S.undo.length === 0;
}

function renderWinbar() {
  const a = S.analysis;
  const p = a.winProb;
  $('#wb-blue').style.width = pct(p, 1);
  $('#wb-blue-label').textContent = `${teamName(S.teams.blue) || 'Blue'} ${pct(p, 1)}`;
  $('#wb-red-label').textContent = `${pct(1 - p, 1)} ${teamName(S.teams.red) || 'Red'}`;
  const m = S.meta.methods[S.method];
  const ci = $('#wb-ci');
  let note = `${m.name}`;
  if (a.interval) {
    const [lo, hi] = a.interval;
    ci.style.left = pct(lo, 2);
    ci.style.width = pct(hi - lo, 2);
    ci.classList.remove('hidden');
    note += ` · 90% credible interval ${pct(lo)}–${pct(hi)}`;
  } else {
    ci.classList.add('hidden');
  }
  $('#wb-note').textContent = note;
}

/* ------------------------------------------------------------------ pool */
function renderGrid() {
  const grid = $('#champ-grid');
  const off = unavailable();
  const locked = new Set(S.fearless ? S.locked : []);
  const a = S.analysis && S.analysisKey === stateKey() ? S.analysis : null;
  const rank = new Map();
  if (a) a.candidates.forEach((c, i) => rank.set(c.champ, i));
  const proNext = S.replay && onTrack() ? S.replay.actual[S.actions.length] : null;
  let list = S.meta.champions.filter((c) =>
    (!S.search || c.name.toLowerCase().includes(S.search)) && (S.role < 0 || c.roles[S.role] >= 0.2));
  const presence = (c) => c.pickRate + c.banRate;
  if (S.sort === 'name') list.sort((x, y) => x.name.localeCompare(y.name));
  else if (S.sort === 'presence') list.sort((x, y) => presence(y) - presence(x));
  else list.sort((x, y) => (rank.has(x.id) ? rank.get(x.id) : 99) - (rank.has(y.id) ? rank.get(y.id) : 99) || presence(y) - presence(x));
  grid.innerHTML = '';
  const done = S.actions.length >= 20;
  for (const c of list) {
    const isOff = off.has(c.id) || done;
    const r = rank.get(c.id);
    const b = el('button', {
      type: 'button', class: `champ${isOff ? ' off' : ''}${c.id === proNext ? ' pro' : ''}`,
      title: `${c.name} · presence ${pct(presence(c))} · win ${pct(c.winRate)}${locked.has(c.id) ? ' · locked by Fearless' : ''}`,
    }, `<div class="icon">${iconHTML(c.id)}</div><div class="nm">${esc(c.name)}</div>
        ${r !== undefined && r < 10 && !isOff ? `<span class="rank">${r + 1}</span>` : ''}
        ${locked.has(c.id) ? '<span class="lock">🔒</span>' : ''}`);
    if (!isOff) b.addEventListener('click', () => commit(c.id));
    grid.append(b);
  }
}

function renderRecs() {
  const ol = $('#rec-list');
  ol.innerHTML = '';
  const a = S.analysis;
  if (!a.candidates.length) {
    ol.append(el('li', { class: 'muted small' }, 'Draft complete. Undo, explore a branch in the network, or lock this game and start the next.'));
    return;
  }
  const max = a.candidates[0].prior;
  const proNext = S.replay && onTrack() ? S.replay.actual[a.step] : null;
  for (const c of a.candidates.slice(0, 8)) {
    const li = el('li', { class: `rec${c.champ === proNext ? ' pro' : ''}`, title: c.why.join('\n') },
      `<div class="icon">${iconHTML(c.champ)}</div>
       <div><div class="nm">${esc(c.name)}${c.role !== null && c.role !== undefined ? ` <span class="muted small">${S.meta.roles[c.role]}</span>` : ''}</div>
         <div class="why">${esc(c.why.slice(1).join(' · ') || c.why[0] || '')}</div>
         <div class="bar" style="width:${Math.max(4, (c.prior / max) * 100)}%"></div></div>
       <div class="nums">${pct(c.prior, 1)}<br><span class="${c.impact >= 0 ? 'pos' : 'neg'}">${signed(c.impact)}</span></div>`);
    li.addEventListener('click', () => commit(c.champ));
    li.addEventListener('mousemove', (e) => showTip(e, tipHTML(c, a.step, null)));
    li.addEventListener('mouseleave', hideTip);
    ol.append(li);
  }
}

/* ------------------------------------------------------------------ network */
function renderNetwork() {
  const a = S.analysis;
  const root = a.tree;
  const step = S.actions.length;
  const COL = 120;
  const X0 = 64;
  const x = (col) => X0 + col * COL;
  const proPath = S.replay && onTrack() ? S.replay.actual : null;

  // future layout: leaves spaced evenly, parents centred on their children
  const leaves = [];
  (function walk(n) { if (!n.children || !n.children.length) leaves.push(n); else n.children.forEach(walk); })(root);
  const futureLeaves = root.children.length ? leaves.length : 0;
  const gap = futureLeaves > 0 ? Math.max(30, Math.min(62, 1100 / futureLeaves)) : 62;
  const roomy = gap >= 56; // enough space for a likelihood line above each leaf
  const H = Math.max(400, futureLeaves * gap + 80);
  const midY = H / 2 + 8;
  let li = 0;
  const top = midY - ((futureLeaves - 1) * gap) / 2;
  (function place(n, lvl) {
    n._lvl = lvl;
    if (!n.children || !n.children.length) { n._y = top + li++ * gap; return; }
    n.children.forEach((c) => place(c, lvl + 1));
    n._y = n.children.reduce((s, c) => s + c._y, 0) / n.children.length;
  })(root, 0);

  const cols = step + 1 + (step < 20 ? S.depth : 0);
  const W = x(cols) + 30;
  const s = $('#network');
  s.innerHTML = '';
  s.setAttribute('width', W);
  s.setAttribute('height', H);

  const defs = svg('defs');
  for (const r of [10, 12, 14, 16, 18, 20, 22]) {
    const cp = svg('clipPath', { id: `clip${r}` });
    cp.append(svg('circle', { cx: 0, cy: 0, r: r - 1.5 }));
    defs.append(cp);
  }
  const gray = svg('filter', { id: 'gray' });
  gray.append(svg('feColorMatrix', { type: 'saturate', values: '0' }));
  defs.append(gray);
  s.append(defs);

  // column headers + "now" band
  const gEdges = svg('g');
  const gNodes = svg('g');
  for (let col = 1; col < cols; col++) {
    const k = col - 1;
    if (k >= 20) break;
    if (col === step + 1) s.append(svg('rect', { class: 'colband', x: x(col) - COL / 2, y: 0, width: COL * Math.min(S.depth, 20 - step), height: H }));
    const t = svg('text', { class: 'col', x: x(col), y: 14, 'text-anchor': 'middle' });
    t.textContent = stepLabel(k) + (col === step + 1 ? '  ← next' : '');
    s.append(t);
  }
  s.append(gEdges, gNodes);

  const color = (side) => (side === 'blue' ? 'var(--blue)' : 'var(--red)');
  const edge = (x1, y1, x2, y2, attrs) => {
    const mx = (x1 + x2) / 2;
    gEdges.append(svg('path', { class: 'edge', d: `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}`, ...attrs }));
  };
  const node = (cx, cy, r, info, opts = {}) => {
    const g = svg('g', { class: `node${opts.alt ? ' alt' : ''}`, transform: `translate(${cx},${cy})` });
    const isBan = info.type === 'ban';
    if (opts.pro) g.append(svg('circle', { r: r + 5, fill: 'none', stroke: 'var(--gold)', 'stroke-width': 2.5 }));
    g.append(svg('circle', {
      class: 'ring', r, stroke: color(info.side), 'stroke-width': opts.chosen ? 3.5 : 2.5,
      'stroke-dasharray': isBan ? '4 3' : 'none',
    }));
    const url = S.icons.get(info.champ);
    if (url) {
      const img = svg('image', { href: url, x: -r, y: -r, width: 2 * r, height: 2 * r, 'clip-path': `url(#clip${r})` });
      if (isBan) img.setAttribute('filter', 'url(#gray)');
      g.append(img);
    } else {
      const t = svg('text', { 'text-anchor': 'middle', dy: 4 });
      t.textContent = nameOf(info.champ).slice(0, 2);
      g.append(t);
    }
    if (isBan) g.append(svg('line', { x1: -r * 0.7, y1: r * 0.7, x2: r * 0.7, y2: -r * 0.7, stroke: 'var(--red)', 'stroke-width': 2.5 }));
    const label = svg('text', { 'text-anchor': 'middle', y: r + 12 });
    label.textContent = nameOf(info.champ);
    g.append(label);
    if (opts.sub) {
      const sub = svg('text', { class: 'sub', 'text-anchor': 'middle', y: opts.subBelow ? r + 24 : -r - 5 });
      sub.textContent = opts.sub;
      g.append(sub);
    }
    if (opts.onclick) g.addEventListener('click', opts.onclick);
    if (opts.tip) {
      g.addEventListener('mousemove', (e) => showTip(e, opts.tip));
      g.addEventListener('mouseleave', hideTip);
    }
    gNodes.append(g);
    return g;
  };

  // start node
  const start = svg('g', { transform: `translate(${x(0)},${midY})` });
  start.append(svg('circle', { r: 9, fill: 'var(--panel-2)', stroke: 'var(--muted)', 'stroke-width': 2 }));
  const st = svg('text', { 'text-anchor': 'middle', y: 24, class: 'sub' });
  st.textContent = 'start';
  start.append(st);
  gNodes.append(start);

  // past decisions with the alternatives that were on the table
  for (let k = 0; k < step; k++) {
    const o = S.order[k];
    const chosen = S.actions[k];
    const alts = (S.alts[k] || []).filter((c) => c.champ !== chosen).slice(0, 4);
    const offs = [-1, 1, -2, 2];
    alts.forEach((c, i) => {
      const y = midY + offs[i] * 66;
      edge(x(k), midY, x(k + 1), y, { stroke: color(o.side), 'stroke-width': 1.3, 'stroke-dasharray': '3 4', opacity: 0.45 });
      node(x(k + 1), y, 12, { champ: c.champ, side: o.side, type: o.type }, {
        alt: true, sub: pct(c.prior), subBelow: offs[i] > 0,
        onclick: () => branch(k, c.champ),
        tip: tipHTML(c, k, null, 'Alternative at this step · click to explore this branch'),
      });
    });
    edge(x(k), midY, x(k + 1), midY, { stroke: color(o.side), 'stroke-width': 3, opacity: 0.9 });
    const chosenInfo = (S.alts[k] || []).find((c) => c.champ === chosen);
    const after = S.wp[k + 1];
    const isLast = k === step - 1;
    node(x(k + 1), midY, isLast ? 20 : 16, { champ: chosen, side: o.side, type: o.type }, {
      chosen: true,
      pro: S.replay && S.replay.actual[k] === chosen && onTrack(),
      sub: after !== undefined ? `B ${pct(after)}` : '',
      subBelow: true,
      tip: chosenInfo ? tipHTML(chosenInfo, k, after, 'Chosen') :
        `<h4>${esc(nameOf(chosen))}</h4><div class="muted">${stepLabel(k)} · chosen</div>` +
        (after !== undefined ? `<div class="kv">Blue win chance after <b>${pct(after, 1)}</b></div>` : ''),
    });
  }

  // future tree
  const radius = [20, 18, 14, 11];
  (function draw(parent, px, py, path) {
    (parent.children || []).forEach((c) => {
      const col = c.step + 1;
      const cx = x(col);
      const cy = c._y;
      const r = radius[Math.min(c._lvl, 3)];
      edge(px, py, cx, cy, { stroke: color(c.side), 'stroke-width': 1 + 9 * c.prior, opacity: 0.55 });
      const p2 = [...path, c];
      const isPro = proPath && p2.every((n) => proPath[n.step] === n.champ);
      const isLeaf = !c.children || !c.children.length;
      node(cx, cy, r, c, {
        pro: isPro,
        sub: !isLeaf || roomy ? `${pct(c.prior)} · B ${pct(c.expected)}` : '',
        onclick: () => commitPath(p2),
        tip: tipHTML(c, c.step, c.winProb, isPro ? "Pro's real choice" : 'Click to play this line', c.expected),
      });
      draw(c, cx, cy, p2);
    });
  })(root, x(step), midY, []);

  const sc = $('#network-scroll');
  sc.scrollLeft = Math.max(0, x(step) - 260);
}

/* ------------------------------------------------------------------ tooltip */
function tipHTML(c, step, after, note, expected) {
  const o = S.order[step];
  const role = c.role !== null && c.role !== undefined ? ` · ${S.meta.roles[c.role]}` : '';
  const impactLabel = o.type === 'ban' ? 'Denies opponent' : 'Win-chance impact';
  return `<h4>${esc(c.name || nameOf(c.champ))}</h4>
    <div class="muted">${stepLabel(step)}${role}${note ? ' · ' + esc(note) : ''}</div>
    <div class="kv">Likely (pro choice) <b>${pct(c.prior, 1)}</b></div>
    ${c.impact !== undefined ? `<div class="kv">${impactLabel} <b class="${c.impact >= 0 ? 'pos' : 'neg'}">${signed(c.impact)}</b></div>` : ''}
    ${after !== undefined && after !== null ? `<div class="kv">Blue win chance after <b>${pct(after, 1)}</b></div>` : ''}
    ${expected !== undefined ? `<div class="kv">Expected after look-ahead <b>${pct(expected, 1)}</b></div>` : ''}
    ${c.why && c.why.length ? `<ul>${c.why.map((w) => `<li>${esc(w)}</li>`).join('')}</ul>` : ''}`;
}
function showTip(e, html) {
  const t = $('#tooltip');
  t.innerHTML = html;
  t.classList.remove('hidden');
  const w = t.offsetWidth;
  const h = t.offsetHeight;
  let left = e.clientX + 14;
  let top = e.clientY + 14;
  if (left + w > window.innerWidth - 8) left = e.clientX - w - 14;
  if (top + h > window.innerHeight - 8) top = e.clientY - h - 14;
  t.style.left = `${left}px`;
  t.style.top = `${top}px`;
}
function hideTip() { $('#tooltip').classList.add('hidden'); }

/* ------------------------------------------------------------------ series (Fearless) */
function renderSeries() {
  const box = $('#series-games');
  box.innerHTML = '';
  S.seriesGames.forEach((g, i) => box.append(el('span', { class: 'series-chip', title: picksOf(g.actions).map(nameOf).join(', ') }, `G${i + 1} <span class="locked">🔒${picksOf(g.actions).length}</span>`)));
  box.append(el('span', { class: 'series-chip current' }, `G${S.seriesGames.length + 1}${S.locked.length && S.fearless ? ` · ${S.locked.length} locked` : ''}`));
  $('#btn-next-game').disabled = S.actions.length < 20 || !!S.replay;
  $('#fearless').checked = S.fearless;
}

/* ------------------------------------------------------------------ replay pro games */
let SERIES_CACHE = null;
function openLoadDialog() {
  renderSeriesList();
  $('#dlg-load').showModal();
  $('#series-search').focus();
}
function renderSeriesList() {
  const q = $('#series-search').value.trim().toLowerCase();
  const list = $('#series-list');
  list.innerHTML = '';
  const items = S.meta.series.filter((s) => !q || `${s.teams.join(' ')} ${s.event} ${s.stage}`.toLowerCase().includes(q)).slice(0, 80);
  for (const s of items) {
    const div = el('div', { class: 'series-item' },
      `<div class="t">${s.teams.map(esc).join(' vs ')}</div><div class="e">${esc(s.event)} · ${esc(s.stage)} · ${s.date}</div>`);
    const g = el('div', { class: 'g' });
    for (let i = 0; i < s.games; i++) {
      g.append(el('button', { type: 'button', class: 'small', onclick: () => startReplay(s.id, i) }, `Game ${i + 1}`));
    }
    div.append(g);
    list.append(div);
  }
  if (!items.length) list.append(el('div', { class: 'muted' }, 'No series match.'));
}
async function startReplay(seriesId, gi) {
  $('#dlg-load').close();
  if (!SERIES_CACHE || SERIES_CACHE.id !== seriesId) SERIES_CACHE = await (await fetch(`/api/series?id=${encodeURIComponent(seriesId)}`)).json();
  const sd = SERIES_CACHE;
  const g = sd.games[gi];
  snapshot();
  const earlier = sd.games.slice(0, gi);
  const locked = [...new Set(earlier.flatMap((x) => picksOf(x.actions)))];
  // Not every league plays Fearless: if this game reuses an earlier pick, switch the locks off.
  const conflict = g.actions.some((c) => locked.includes(c));
  Object.assign(S, {
    teams: { blue: g.blue.id, red: g.red.id }, actions: [], alts: {}, wp: {},
    seriesGames: earlier.map((x) => ({ actions: x.actions, teams: { blue: x.blue.id, red: x.red.id } })),
    locked, fearless: !conflict,
    replay: { series: sd, gi, game: g, actual: g.actions, n: 0, top1: 0, top5: 0, conflict },
  });
  refresh();
}
function replayNext() {
  if (!onTrack() || S.actions.length >= 20) return Promise.resolve();
  const champ = S.replay.actual[S.actions.length];
  if (S.analysisKey !== stateKey()) return analyze().then(() => commit(champ));
  return commit(champ);
}
function renderReplay() {
  const bar = $('#replay-bar');
  const r = S.replay;
  if (!r) { bar.classList.add('hidden'); return; }
  bar.classList.remove('hidden');
  const g = r.game;
  $('#replay-title').innerHTML = `Replaying ${esc(g.event)} · ${esc(g.stage)} · ${g.date} · Game ${g.game_number}:
    <span style="color:var(--blue)">${esc(g.blue.name)}</span> vs <span style="color:var(--red)">${esc(g.red.name)}</span> · patch ${esc(g.patch)}
    ${r.conflict ? '<span class="muted small">(not a Fearless series: locks off)</span>' : ''}`;
  const track = onTrack();
  $('#rp-next').disabled = !track || S.actions.length >= 20;
  $('#rp-end').disabled = !track || S.actions.length >= 20;
  $('#replay-score').textContent = (track ? '' : 'Off the pro line (your branch) · ') +
    (r.n ? `Pro's choice in model top-5: ${r.top5}/${r.n} · top-1: ${r.top1}/${r.n}` : 'Step through and see if the model predicts the pros');
}

/* ------------------------------------------------------------------ model lab */
function openLab() {
  const ms = S.meta.methods;
  const rows = Object.entries(ms).filter(([key]) => !key.startsWith('_')).map(([key, status]) => ({
    key, status, name: status.name || key,
    metrics: status.metrics && typeof status.metrics === 'object' ? status.metrics : {},
    available: status.available === true,
  }));
  const baseline = ms._baseline && typeof ms._baseline === 'object' ? ms._baseline : null;
  if (baseline) rows.push({
    key: '_baseline', status: baseline, name: baseline.name || 'Blue-side rate only',
    metrics: baseline, available: false,
  });
  const finite = (n) => typeof n === 'number' && Number.isFinite(n);
  const value = (row, metric) => {
    if (metric === 'partial_log_loss') return row.metrics.partial?.log_loss;
    if (metric.startsWith('prefix_')) return row.metrics.partial?.by_prefix?.[metric.slice(7)]?.log_loss;
    return row.metrics[metric];
  };
  const columns = [
    ['log_loss', 'Complete LL', 'min'], ['accuracy', 'Accuracy', 'max'], ['brier', 'Brier', 'min'], ['auc', 'AUC', 'max'],
    ['partial_log_loss', 'Pooled partial LL', 'min'],
    ...['2', '4', '6', '8'].map((prefix) => [`prefix_${prefix}`, `${prefix}-pick LL`, 'min']),
  ];
  const format = (metric, score) => {
    if (!finite(score)) return '—';
    if (metric === 'accuracy') return pct(score, 1);
    return score.toFixed(metric === 'auc' ? 3 : 4);
  };
  const metricBest = {};
  for (const [metric, , direction] of columns) {
    const scores = rows.map((row) => value(row, metric)).filter(finite);
    metricBest[metric] = scores.length ? (direction === 'min' ? Math.min(...scores) : Math.max(...scores)) : null;
  }
  const leaders = (metric) => {
    const scores = rows.map((row) => ({ row, score: value(row, metric) })).filter(({ score }) => finite(score));
    if (!scores.length) return { score: null, rows: [] };
    const bestScore = Math.min(...scores.map(({ score }) => score));
    return { score: bestScore, rows: scores.filter(({ score }) => score === bestScore).map(({ row }) => row) };
  };
  const leaderLabel = (row) => `${esc(row.name)}${row.key === '_baseline' ? ' · reference' : row.available ? '' : ' · model unavailable'}`;
  const leaderCard = (title, metric, summary) => {
    const result = leaders(metric);
    const baselineScore = baseline ? value(rows.find((row) => row.key === '_baseline'), metric) : null;
    const comparison = result.score !== null && finite(baselineScore)
      ? (result.score < baselineScore ? `${(baselineScore - result.score).toFixed(4)} lower than baseline`
        : result.score > baselineScore ? `${(result.score - baselineScore).toFixed(4)} higher than baseline` : 'equal to baseline')
      : 'baseline comparison unavailable';
    const names = result.rows.length ? result.rows.map(leaderLabel).join(' · ') : 'No evaluated score available';
    return `<article class="lab-leader"><span>${title}</span><strong>${result.score === null ? '—' : result.score.toFixed(4)}</strong>
      <b>${names}</b><small>${summary} · ${comparison}</small></article>`;
  };
  const protocol = ms._protocol;
  const testGames = Number.isSafeInteger(protocol?.test) && protocol.test >= 0 ? protocol.test : null;
  const dates = protocol?.test_from && protocol?.test_to ? `${esc(protocol.test_from)}–${esc(protocol.test_to)}` : '';
  const scoreSample = testGames === null ? '' : `${testGames} held-out games${dates ? ` · ${dates}` : ''}`;
  $('#lab-leaders').innerHTML = [
    leaderCard('Complete draft · 10 picks', 'log_loss', scoreSample || 'Held-out complete-draft log loss'),
    leaderCard('Partial draft · pooled 2/4/6/8 picks', 'partial_log_loss', scoreSample ? `${scoreSample} · four forecasts per game` : 'Pooled partial-draft log loss'),
  ].join('');

  const trained = Number.isSafeInteger(protocol?.train) ? protocol.train : null;
  const validation = Number.isSafeInteger(protocol?.validation) ? protocol.validation : null;
  $('#lab-protocol').textContent = testGames !== null
    ? `Chronological holdout: ${testGames} newest games${dates ? ` (${protocol.test_from} to ${protocol.test_to})` : ''}; ${trained ?? '—'} earlier training and ${validation ?? '—'} validation games. Test results are reported for comparison, not for tuning.`
    : 'No benchmark results are available. Run .venv/bin/python pipeline/train_models.py to evaluate and train the methods.';
  $('#lab-evaluation-note').textContent = 'The date-based split is by game, so games from the same series or calendar day may fall on opposite sides of a boundary. Scores describe this single holdout; tiny differences and close rankings may not generalize. Evaluated candidates are trained on the earlier train+validation data, then the app artifacts are refit on all games, so a selectable model is not the held-out fit.';

  rows.sort((a, b) => {
    const aScore = value(a, 'log_loss');
    const bScore = value(b, 'log_loss');
    if (finite(aScore) && finite(bScore)) return aScore - bScore || a.name.localeCompare(b.name);
    if (finite(aScore)) return -1;
    if (finite(bScore)) return 1;
    return a.name.localeCompare(b.name);
  });
  const rank = (row) => {
    const score = value(row, 'log_loss');
    return finite(score) ? 1 + rows.filter((other) => {
      const otherScore = value(other, 'log_loss');
      return finite(otherScore) && otherScore < score;
    }).length : null;
  };
  const t = $('#lab-table');
  t.innerHTML = `<thead><tr><th scope="col">Rank</th><th scope="col">Method</th>${columns.map(([, label]) => `<th scope="col" class="num">${label}</th>`).join('')}<th scope="col">Availability / action</th></tr></thead>`;
  const body = document.createElement('tbody');
  for (const row of rows) {
    const { key, status, metrics } = row;
    const tr = el('tr', { class: key === S.method ? 'sel' : '' });
    const place = rank(row);
    tr.innerHTML = `<td class="lab-rank">${place === null ? '—' : `#${place}`}</td>` +
      `<td><b>${esc(row.name)}</b><div class="about">${esc(status.about || '')}${metrics.params ? `<br>validation settings: ${esc(JSON.stringify(metrics.params))}` : ''}${!finite(metrics.log_loss) && !finite(metrics.partial?.log_loss) ? '<br>No held-out scores' : ''}</div></td>` +
      columns.map(([metric]) => {
        const score = value(row, metric);
        const best = metricBest[metric];
        return `<td class="num ${finite(score) && score === best ? 'best' : ''}">${format(metric, score)}</td>`;
      }).join('');
    const action = el('td', { class: 'lab-action' });
    if (key === '_baseline') {
      action.textContent = 'Evaluation reference';
    } else {
      const use = el('button', { type: 'button', class: 'small' }, key === S.method ? 'In use' : row.available ? 'Use' : 'Unavailable');
      use.disabled = !row.available || key === S.method;
      if (!row.available && status.reason) use.title = status.reason;
      use.addEventListener('click', () => { S.method = key; $('#method').value = key; $('#dlg-lab').close(); analyze(); });
      action.append(use);
      if (!row.available && status.reason) action.append(el('small', { class: 'about' }, esc(status.reason)));
    }
    tr.append(action);
    body.append(tr);
  }
  t.append(body);
  $('#dlg-lab').showModal();
}

boot();
