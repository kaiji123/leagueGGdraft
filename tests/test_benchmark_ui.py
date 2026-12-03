import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required for the frontend harness")
def test_model_lab_ranks_complete_and_partial_results_and_keeps_selection_safe():
    app = (Path(__file__).resolve().parents[1] / "web" / "app.js").read_text(encoding="utf-8")
    app = app.removesuffix("boot();\n")
    harness = r"""
const vm = require('node:vm');
const assert = require('node:assert/strict');
class FakeNode {
  constructor() {
    this.innerHTML = '';
    this.textContent = '';
    this.children = [];
    this.listeners = {};
    this.disabled = false;
    this.classList = {values: new Set(), add(v) { this.values.add(v); }, remove(v) { this.values.delete(v); }};
  }
  append(...nodes) { this.children.push(...nodes); }
  addEventListener(name, fn) { this.listeners[name] = fn; }
  setAttribute(name, value) { this[name] = value; }
  showModal() { this.opened = true; }
  close() { this.closed = true; }
}
const selectors = ['#lab-table', '#lab-leaders', '#lab-protocol', '#lab-evaluation-note', '#dlg-lab', '#method'];
const nodes = new Map(selectors.map((selector) => [selector, new FakeNode()]));
const document = {querySelector: (selector) => nodes.get(selector), createElement: () => new FakeNode()};
const sandbox = {document, console, Map, Set, URLSearchParams};
const source = process.env.DRAFTLAB_APP + `\nglobalThis.testApi = {S, openLab};`;
vm.createContext(sandbox);
vm.runInContext(source, sandbox);
vm.runInContext('analyze = () => { globalThis.didAnalyze = true; };', sandbox);
const {S, openLab} = sandbox.testApi;
const prefix = (score) => ({log_loss: score});
const method = (name, complete, partial, available = true, reason = '') => ({
  name, about: 'Synthetic benchmark', available, reason,
  metrics: {log_loss: complete, accuracy: 0.5, brier: 0.25, auc: 0.5,
    partial: {log_loss: partial, by_prefix: {'2': prefix(partial), '4': prefix(partial), '6': prefix(partial), '8': prefix(partial)}}},
});
const baseline = (complete, partial) => ({name: 'Blue-side baseline', log_loss: complete,
  accuracy: 0.5, brier: 0.25, auc: 0.5, partial: {log_loss: partial,
    by_prefix: {'2': prefix(partial), '4': prefix(partial), '6': prefix(partial), '8': prefix(partial)}}});
const protocol = {_protocol: {train: 100, validation: 25, test: 30, test_from: '2026-01-01', test_to: '2026-02-01'}};
const reset = (methods) => {
  for (const selector of selectors) nodes.set(selector, new FakeNode());
  S.method = 'stats';
  S.meta = {methods: {...methods, ...protocol}};
};

reset({
  stats: method('Baseline statistics', 0.7077, 0.6998),
  logreg: method('Logistic regression', 0.6929, 0.6930),
  bayes: method('Bayesian logistic', 0.6928, 0.6930, false, 'missing model artifact'),
  draftlr: method('Prefix logistic', 0.7018, 0.6982),
  _baseline: baseline(0.6940, 0.6940),
});
openLab();
let leaders = nodes.get('#lab-leaders').innerHTML;
assert.match(leaders, /Complete draft · 10 picks/);
assert.match(leaders, /Bayesian logistic · model unavailable/,
  'an unavailable but evaluated method still leads the held-out ranking');
assert.match(leaders, /0\.6928/);
assert.match(leaders, /Logistic regression · Bayesian logistic · model unavailable/,
  'exact ties in pooled partial log loss are both named');
assert.match(leaders, /0\.6930/);
assert.match(nodes.get('#lab-protocol').textContent, /30 newest games.*2026-01-01 to 2026-02-01/);
assert.match(nodes.get('#lab-evaluation-note').textContent, /calendar day may fall/);
let table = nodes.get('#lab-table');
assert.match(table.innerHTML, /Pooled partial LL/);
assert.match(table.innerHTML, /2-pick LL/);
assert.match(table.innerHTML, /Availability \/ action/);
let body = table.children[0];
assert.match(body.children[0].innerHTML, /Bayesian logistic/);
assert.match(body.children[0].innerHTML, /#1/);
assert.ok(body.children.some((row) => row.innerHTML.includes('Blue-side baseline')),
  'the side-rate baseline appears in the ranked comparison');
const bayesRow = body.children.find((row) => row.innerHTML.includes('Bayesian logistic'));
const bayesAction = bayesRow.children[0].children[0];
assert.equal(bayesAction.disabled, true);
assert.equal(bayesAction.innerHTML, 'Unavailable');
const logisticRow = body.children.find((row) => row.innerHTML.includes('Logistic regression'));
const logisticAction = logisticRow.children[0].children[0];
assert.equal(logisticAction.disabled, false);
logisticAction.listeners.click();
assert.equal(S.method, 'logreg');
assert.equal(nodes.get('#method').value, 'logreg');
assert.equal(nodes.get('#dlg-lab').closed, true);
assert.equal(sandbox.didAnalyze, true);

reset({
  stats: method('Statistics', 0.70, 0.72),
  logreg: method('Logistic <img src=x>', 0.68, 0.69),
  tree: method('Tree', 0.68, 0.69),
  missing: {name: 'Unscored model', available: false, metrics: {log_loss: Infinity, partial: {log_loss: NaN}}},
  _baseline: baseline(0.67, 0.70),
});
openLab();
leaders = nodes.get('#lab-leaders').innerHTML;
assert.match(leaders, /Logistic &lt;img src=x&gt; · Tree/,
  'ties are retained and method labels are escaped');
assert.match(leaders, /Blue-side baseline · reference/,
  'the baseline wins when its finite score is lowest');
assert.match(leaders, /0\.0100 lower than baseline/);
table = nodes.get('#lab-table');
body = table.children[0];
const unsafeRow = body.children.find((row) => row.innerHTML.includes('Logistic &lt;img'));
assert.ok(unsafeRow, 'untrusted method names are escaped in table rows');
const missingRow = body.children.find((row) => row.innerHTML.includes('Unscored model'));
assert.match(missingRow.innerHTML, /No held-out scores/);
assert.match(missingRow.innerHTML, /<td class="num ">—<\/td>/);

reset({
  empty: {name: 'No metrics', available: false, reason: 'not trained', metrics: null},
  _baseline: null,
});
delete S.meta.methods._protocol;
openLab();
assert.match(nodes.get('#lab-leaders').innerHTML, /No evaluated score available/);
assert.match(nodes.get('#lab-protocol').textContent, /No benchmark results are available/);
"""
    result = subprocess.run(
        [shutil.which("node"), "-e", harness],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "DRAFTLAB_APP": app},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr