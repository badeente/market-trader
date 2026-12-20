'use strict';
(async () => {
  const byId = id => document.getElementById(id);
  const form = byId('draft-form');
  if (!form) return;
  const parentInput = byId('draft-parent');
  const fieldInput = byId('change-field');
  const valueInput = byId('change-value');
  const submit = byId('draft-submit');
  const status = byId('draft-status');
  const link = byId('preview-link');
  let parents = [];
  let sending = false;
  const selected = () => parents.find(parent => parent.public_id === parentInput.value);
  const showReference = () => {
    const parent = selected();
    if (!parent) return;
    const field = fieldInput.value;
    const rule = parent.allowed_changes[field];
    byId('reference-value').textContent = JSON.stringify(parent.settings[field]);
    byId('value-help').textContent = rule.choices
      ? 'Zulässige Auswahl: ' + JSON.stringify(rule.choices)
      : 'Zulässiger Bereich: ' + rule.min + ' bis ' + rule.max + '. Dezimalkomma oder Dezimalpunkt, keine Tausendertrennzeichen.';
    valueInput.value = '';
  };
  const normalize = (raw, rule) => {
    const text = raw.trim();
    if (rule.type === 'decimal_string') {
      if (!/^-?(?:0|[1-9][0-9]*)(?:[.,][0-9]+)?$/.test(text)) throw new Error('Eindeutigen Dezimalwert ohne Tausendertrennzeichen eingeben.');
      const parts = text.replace(',', '.').split('.');
      const fraction = (parts[1] || '').replace(/0+$/, '');
      return parts[0] + (fraction ? '.' + fraction : '');
    }
    if (rule.type === 'integer_list_choice') {
      const value = JSON.parse(text);
      if (!Array.isArray(value) || !value.every(Number.isSafeInteger) || !rule.choices.some(choice => JSON.stringify(choice) === JSON.stringify(value))) throw new Error('Eine der angegebenen Schichtlisten verwenden.');
      return value;
    }
    if (!/^[0-9]+$/.test(text)) throw new Error('Eine ganze Zahl eingeben.');
    const value = Number(text);
    if (!Number.isSafeInteger(value)) throw new Error('Ungültige ganze Zahl.');
    return value;
  };
  form.addEventListener('submit', async event => {
    event.preventDefault(); // Never native form POST / URL-encoded bodies.
    if (sending) return;
    sending = true;
    submit.disabled = true;
    link.hidden = true;
    status.textContent = 'Entwurf wird geprüft und gespeichert …';
    try {
      const parent = selected();
      if (!parent) throw new Error('Keine freigegebene Referenz vorhanden.');
      const field = fieldInput.value;
      const value = normalize(valueInput.value, parent.allowed_changes[field]);
      const response = await fetch('/control/api/v1/drafts', {
        method: 'POST', credentials: 'same-origin', signal: AbortSignal.timeout(15000),
        headers: {'Content-Type': 'application/json', 'X-CSRFToken': document.querySelector('meta[name="csrf-token"]').content},
        body: JSON.stringify({parent_id: parent.public_id, name: byId('draft-name').value,
          hypothesis: byId('draft-hypothesis').value, changes: {[field]: value}})
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error ? result.error.message : 'Entwurf nicht verfügbar.');
      if (!result.data || !/^draft-[0-9a-f]{32}$/.test(result.data.draft_id)) throw new Error('Ungültige Vorschauantwort.');
      link.href = '/control/drafts/' + result.data.draft_id;
      link.hidden = false;
      status.textContent = 'Entwurf gespeichert. Vorschau öffnen; 15 Minuten gültig. Kein Training gestartet.';
    } catch (error) {
      status.textContent = 'Nicht gespeichert oder Antwort unklar: ' + error.message + ' Keine automatische Wiederholung; ein Entwurf startet niemals Training.';
    } finally {
      sending = false;
      submit.disabled = !parents.length;
    }
  });
  parentInput.addEventListener('change', showReference);
  fieldInput.addEventListener('change', showReference);
  try {
    const response = await fetch('/control/api/v1/parents');
    const result = await response.json();
    if (!response.ok) throw new Error(result.error ? result.error.message : 'Referenz nicht verfügbar.');
    parents = result.data;
    showReference();
    submit.disabled = !parents.length;
    status.textContent = parents.length ? 'Bereit. Genau einen Referenzwert ändern.' : 'Keine freigegebene Referenz vorhanden.';
  } catch (error) {
    status.textContent = 'Formular nicht verfügbar: ' + error.message;
  }
})();
