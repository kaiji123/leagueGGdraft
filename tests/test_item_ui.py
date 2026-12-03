import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required for the frontend harness")
def test_item_icon_lookup_and_completed_draft_rendering():
    app = (Path(__file__).resolve().parents[1] / "web" / "app.js").read_text(encoding="utf-8")
    app = app.removesuffix("boot();\n")
    harness = r"""
const vm = require('node:vm');
const assert = require('node:assert/strict');
const nodes = new Map();
const makeNode = () => ({textContent: '', innerHTML: '', classList: {
  values: new Set(['hidden']), add(value) { this.values.add(value); },
  remove(value) { this.values.delete(value); }, contains(value) { return this.values.has(value); },
}});
for (const selector of ['#item-timings', '#item-timings-note', '#item-matchups',
  '#item-model-status', '#item-model-metrics']) nodes.set(selector, makeNode());
const document = {querySelector: (selector) => nodes.get(selector)};
const sandbox = {document, console, Map, Set, URLSearchParams};
const source = process.env.DRAFTLAB_APP + `\nglobalThis.testApi = {S, buildItemIconMap, renderItemTimings, normalizeItemName, stateKey};`;
vm.createContext(sandbox);
vm.runInContext(source, sandbox);
const {S, buildItemIconMap, renderItemTimings, normalizeItemName, stateKey} = sandbox.testApi;

const icons = buildItemIconMap({
  a: {name: "Doran's Ring", image: {full: '1056.png'}},
  b: {name: 'Odd Relic', image: {full: '2001.png'}},
  c: {name: 'Odd Relic', image: {full: '2002.png'}},
}, '15.1.1');
assert.equal(icons.get(normalizeItemName('Doran’s Ring')), 'https://ddragon.leagueoflegends.com/cdn/15.1.1/img/item/1056.png');
assert.equal(icons.has(normalizeItemName('Odd Relic')), false, 'ambiguous catalog names must not pick an arbitrary icon');

S.actions = Array.from({length: 20}, (_, i) => `champ-${i}`);
S.champ.set('champ-0', {name: 'Garen'});
S.itemIcons = icons;
S.analysis = {step: 20, itemTimings: {available: true, model: {available: true}, matchups: [{
  role: 'Top', blue_champ: 'champ-0', red_champ: null,
  blue: {source: 'matchup', games: 12, items: [
    {name: "Doran's Ring", games: 10, wins: 6, outcome_games: 10, observed_win_rate: 0.6, ml_win_probability: 0.57, median_seconds: 300},
    {name: '<img src=x onerror=alert(1)>', games: 1, wins: 0, outcome_games: 0, observed_win_rate: null, ml_win_probability: null, median_seconds: null},
  ]},
  red: {source: 'none', games: 0, items: []},
}]}};
S.analysisKey = stateKey();
const list = nodes.get('#item-matchups');
let errorHandler;
let removed = false;
const fakeImage = {complete: false, naturalWidth: 0, closest: () => ({classList: {add() {}}}),
  addEventListener(name, handler) { if (name === 'error') errorHandler = handler; }, remove() { removed = true; }};
list.querySelectorAll = () => [fakeImage];
renderItemTimings();
assert.equal(nodes.get('#item-timings').classList.contains('hidden'), false);
assert.match(list.innerHTML, /Historical win rate/);
assert.match(list.innerHTML, /ML conditional estimate/);
assert.match(list.innerHTML, /60\.0%/);
assert.match(list.innerHTML, /57\.0%/);
assert.match(list.innerHTML, /Estimate unavailable · sparse history/);
assert.match(list.innerHTML, /1056\.png/);
assert.match(list.innerHTML, /item-icon-fallback/);
assert.match(list.innerHTML, /&lt;img src=x onerror=alert\(1\)&gt;/);
assert.doesNotMatch(list.innerHTML, /<img src=x onerror=/);
errorHandler();
assert.equal(removed, true, 'broken external icons should be removed while their placeholder remains');

S.analysis.itemTimings.model.available = false;
S.analysis.itemTimings.matchups[0].blue.items[0].ml_win_probability = 0.9;
renderItemTimings();
assert.match(list.innerHTML, /Model unavailable/);
assert.match(list.innerHTML, /<strong>—<\/strong>/, 'unavailable models must not show stale estimates');

S.analysis.itemTimings.available = false;
S.analysis.itemTimings.message = 'No local timing cache';
renderItemTimings();
assert.equal(list.innerHTML, '');
assert.equal(nodes.get('#item-timings-note').textContent, 'No local timing cache');

S.analysisKey = 'stale-draft';
list.innerHTML = 'previous draft';
renderItemTimings();
assert.equal(nodes.get('#item-timings').classList.contains('hidden'), true);
assert.equal(list.innerHTML, 'previous draft', 'stale draft results remain hidden and are not redrawn');
"""
    result = subprocess.run(
        [shutil.which("node"), "-e", harness],
        cwd=Path(__file__).resolve().parents[1],
        env={**__import__("os").environ, "DRAFTLAB_APP": app},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr