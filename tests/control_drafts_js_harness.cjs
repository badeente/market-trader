/* Execute the actual served script against a minimal DOM, without a listener. */
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
class Element {
  constructor() { this.value = ''; this.textContent = ''; this.disabled = true; this.hidden = false; this.listeners = {}; this.children = []; this.href = ''; }
  addEventListener(event, callback) { this.listeners[event] = callback; }
  appendChild(element) { this.children.push(element); if (!this.value) this.value = element.value; }
  replaceChildren(...elements) { this.children = elements; }
  setAttribute(name, value) { this[name] = value; }
}
(async () => {
  const ids = ['draft-form', 'draft-parent', 'draft-name', 'draft-hypothesis', 'change-field',
               'change-value', 'reference-value', 'value-help', 'draft-submit', 'draft-status', 'preview-link'];
  const elements = Object.fromEntries(ids.map(id => [id, new Element()]));
  elements['draft-parent'].value = 'synthetic-parent';
  elements['change-field'].value = 'model.learning_rate';
  const token = {content: 'test-csrf-token'};
  let captured = null;
  const document = {getElementById: id => elements[id], createElement: () => new Element(),
                    querySelector: () => token};
  const fetch = async (url, options) => {
    if (!options || !options.method) return {ok: true, json: async () => input.parents};
    captured = options;
    assert.equal(url, '/control/api/v1/drafts');
    assert.equal(options.method, 'POST');
    return {ok: true, json: async () => input.draft};
  };
  await vm.runInNewContext(input.script, {document, fetch, console, JSON, Number, Error, AbortSignal}, {timeout: 2000});
  assert.equal(elements['draft-submit'].disabled, false);
  elements['draft-name'].value = 'JS variant';
  elements['draft-hypothesis'].value = 'Normalized comma value';
  elements['change-value'].value = input.raw;
  let prevented = false;
  await elements['draft-form'].listeners.submit({preventDefault() { prevented = true; }});
  assert.equal(prevented, true);
  assert.equal(elements['draft-submit'].disabled, false);
  process.stdout.write(JSON.stringify({request: captured, link: elements['preview-link'].href,
                                       status: elements['draft-status'].textContent}));
})().catch(error => { console.error(error); process.exitCode = 1; });
