'use strict';
(async () => {
  const byId = id => document.getElementById(id);
  if (!byId('jobs-list')) return;
  const preview = byId('job-preview');
  const start = byId('job-submit');
  const ack = byId('job-ack');
  const retry = byId('job-retry');
  const status = byId('job-status');
  const list = byId('jobs-list');
  const next = byId('jobs-next');
  const prefix = 'ap93-submission:';
  const last = 'ap93-last-submission';
  let busy = false;
  let blocked = false;
  let retained = null;
  let cursor = 0;
  let nextCursor = null;
  let polls = 0;
  let timer = null;
  let inflight = 0; // refreshes currently awaiting a response
  let suspended = false; // polling stopped only because the page was hidden
  const csrfMessage = 'Sitzung abgelaufen oder Cookie fehlt. Seite neu laden (nicht neu starten): der gespeicherte Schlüssel bleibt erhalten, ein bereits gestarteter Auftrag bleibt bestehen.';
  let sequence = 0; // newest refresh wins; older responses never render
  const terminal = new Set(['completed', 'failed', 'cancelled', 'timed_out', 'interrupted', 'unresolved', 'rejected']);
  const valid = value => value && typeof value === 'object' && value.acknowledged === true &&
    /^draft-[0-9a-f]{32}$/.test(value.draft_id) && /^sha256:[0-9a-f]{64}$/.test(value.review_sha256) &&
    /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/.test(value.idempotency_key);
  const controls = () => {
    if (start) start.disabled = busy || blocked || !ack.checked;
    retry.disabled = busy || blocked || !retained;
  };
  const key = () => {
    // getRandomValues is available on private HTTP; randomUUID may require HTTPS.
    const bytes = crypto.getRandomValues(new Uint8Array(16));
    bytes[6] = (bytes[6] & 15) | 64; bytes[8] = (bytes[8] & 63) | 128;
    const hex = Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('');
    return [hex.slice(0,8),hex.slice(8,12),hex.slice(12,16),hex.slice(16,20),hex.slice(20)].join('-');
  };
  const request = async (url, body) => {
    const options = {credentials: 'same-origin', signal: AbortSignal.timeout(15000)};
    if (body !== undefined) Object.assign(options, {method: 'POST',
      headers: {'Content-Type': 'application/json', 'X-CSRFToken': document.querySelector('meta[name="csrf-token"]').content},
      body: JSON.stringify(body)});
    const response = await fetch(url, options);
    const value = await response.json();
    if (!response.ok) {
      const failure = new Error(value.error ? value.error.message : 'Anfrage nicht verfügbar.');
      failure.code = value.error && typeof value.error.code === 'string' ? value.error.code : null;
      if (response.status === 403 && failure.code === 'csrf_failed') failure.message = csrfMessage; // fixed sanitized text
      throw failure;
    }
    return value.data;
  };
  const refresh = async () => {
    if (timer !== null) { clearTimeout(timer); timer = null; }
    const mine = ++sequence;
    suspended = false; inflight++;
    try {
      const page = await request('/control/api/v1/jobs?limit=25&cursor=' + cursor);
      if (mine !== sequence) return; // superseded while in flight
      if (!page || !Array.isArray(page.items) || page.items.length > 25) throw new Error('Ungültige Statusantwort.');
      list.replaceChildren();
      let active = false;
      // AP9.7: readable cards, grouped active -> completed -> collapsed cancelled.
      // Invalid/missing timestamps yield null (never epoch 0): the sort comparator
      // uses its own zero fallback; display only renders successfully parsed dates.
      const stamp = value => { const t = Date.parse(value); return Number.isFinite(t) ? t : null; };
      const newer = (a, b) => (stamp(b.created_at) ?? 0) - (stamp(a.created_at) ?? 0);
      const buckets = { front: [], done: [], cancelled: [] };
      for (const job of page.items) {
        if (!job) continue;
        if (job.status === 'cancelled') buckets.cancelled.push(job);
        else if (job.status === 'completed') buckets.done.push(job);
        else buckets.front.push(job);
      }
      buckets.front.sort(newer);
      buckets.done.sort(newer);
      const card = job => {
        const item = document.createElement('li');
        item.className = 'ap97-card';
        // Internal identity: the full job id stays on the item's own text property
        // (read by the AP9.3 stale-response regression) and as a data attribute;
        // the visible card shows the hypothesis in <details> instead of the id.
        item.textContent = String(job.job_id || job.submission_id || '');
        item.dataset.jobId = String(job.job_id || job.submission_id || '');
        const jobId = /^job-[0-9a-f]{32}$/.test(String(job.job_id)) ? String(job.job_id) : '';
        if (jobId && ['queued', 'running'].includes(job.status)) {
          active = true;
          const cancel = document.createElement('button'); cancel.type = 'button'; cancel.textContent = 'Abbruch anfordern';
          cancel.addEventListener('click', async () => {
            cancel.disabled = true;
            try {
              const result = await request('/control/api/v1/jobs/' + job.job_id + '/cancel', {});
              status.textContent = result.status === 'cancelled' ? 'Wartender Auftrag abgebrochen.' : 'Abbruch angefordert; tatsächlichen Zustand prüfen.';
              await refresh();
            } catch (error) {
              if (error.code === 'csrf_failed') { status.textContent = error.message; }
              else status.textContent = 'Abbruchantwort unklar. Status prüfen; ' + error.message;
              // Re-enable the explicit cancel action after any unclear response;
              // never retry, refresh or re-key automatically. Caps/guards above
              // (poll bound, sequence token, csrf handling) stay unchanged.
              cancel.disabled = false;
            }
          });
          item.appendChild(cancel); // first actionable child; visual order via CSS
        }
        if (!terminal.has(job.status)) active = true;
        const name = document.createElement('strong'); name.className = 'ap97-name';
        const rawName = typeof job.name === 'string' ? job.name.trim() : '';
        name.textContent = rawName ? rawName : (jobId ? 'job-…' + jobId.slice(-4) : String(job.submission_id || 'Unbekannter Auftrag'));
        item.appendChild(name);
        const badge = document.createElement('span');
        const known = ['completed', 'running', 'queued', 'cancelled', 'failed', 'rejected', 'unresolved'].includes(job.status);
        badge.className = 'ap97-badge' + (known ? ' ap97-badge-' + job.status : '');
        badge.textContent = String(job.status == null ? 'unbekannt' : job.status) + (job.cancel_requested ? ' · Abbruch angefordert' : '');
        item.appendChild(badge);
        if (Array.isArray(job.changes) && job.changes.length === 1 && job.changes[0]
            && typeof job.changes[0].field === 'string' && job.changes[0].field) {
          const shown = value => Array.isArray(value) ? value.join(', ') : String(value);
          const change = document.createElement('p'); change.className = 'ap97-meta';
          change.textContent = job.changes[0].field + ' ' + shown(job.changes[0].left) + ' → ' + shown(job.changes[0].right);
          item.appendChild(change);
        }
        const moments = [];
        const created = stamp(job.created_at);
        if (created !== null) {
          moments.push(new Date(created).toLocaleString('de-DE', { dateStyle: 'short', timeStyle: 'short' }));
        }
        if (typeof job.elapsed_seconds === 'number' && Number.isFinite(job.elapsed_seconds) && job.elapsed_seconds >= 0) {
          const total = Math.floor(job.elapsed_seconds);
          moments.push(Math.floor(total / 60) + ':' + String(total % 60).padStart(2, '0') + ' min');
        }
        if (moments.length) {
          const meta = document.createElement('p'); meta.className = 'ap97-meta';
          meta.textContent = moments.join(' · ');
          item.appendChild(meta);
        }
        if (jobId && job.status === 'completed' && job.result &&
            job.result.comparison_url === '/control/api/v1/jobs/' + jobId + '/result') {
          const result = document.createElement('a');
          result.href = '/control/jobs?result=' + jobId;
          result.textContent = 'Ergebnis ansehen';
          item.appendChild(result);
        }
        const hypo = typeof job.hypothesis === 'string' ? job.hypothesis.trim() : '';
        if (hypo) {
          const details = document.createElement('details'); details.className = 'ap97-details';
          const summary = document.createElement('summary'); summary.textContent = 'Details';
          const hp = document.createElement('p'); hp.className = 'ap97-hypothesis'; hp.textContent = hypo;
          details.appendChild(summary); details.appendChild(hp);
          item.appendChild(details);
        }
        // Real DOM: detach the redundant anchor text node; stub DOMs keep the property.
        if (typeof item.removeChild === 'function' && item.firstChild) item.removeChild(item.firstChild);
        return item;
      };
      for (const job of buckets.front) list.appendChild(card(job));
      for (const job of buckets.done) list.appendChild(card(job));
      if (buckets.cancelled.length) {
        const group = document.createElement('details'); group.className = 'ap97-cancelled';
        const summary = document.createElement('summary'); summary.textContent = 'Abgebrochen (' + buckets.cancelled.length + ')';
        group.appendChild(summary);
        for (const job of buckets.cancelled) group.appendChild(card(job));
        list.appendChild(group);
      }
      nextCursor = Number.isSafeInteger(page.next_cursor) && page.next_cursor <= 1000 ? page.next_cursor : null;
      next.disabled = nextCursor === null;
      // At most ten minutes per explicit page session; no parallel polls/retries.
      if (active && ++polls < 120) { if (document.hidden) suspended = true; else timer = setTimeout(refresh, 5000); }
    } catch (error) { if (mine === sequence) status.textContent = 'Status nicht verfügbar; manuell neu laden. ' + error.message; }
    finally { inflight--; }
  };
  const send = async payload => {
    if (busy || blocked || !valid(payload)) return;
    busy = true; controls();
    try {
      const result = await request('/control/api/v1/jobs', payload);
      status.textContent = 'Gespeicherter Auftrag: ' + String(result.job_id || result.submission_id) + ' · ' + String(result.status);
      await refresh();
    } catch (error) {
      if (error.code === 'draft_already_submitted') {
        // Server-authoritative one-submission-per-draft guard; fixed text only.
        blocked = true;
        status.textContent = 'Dieser Entwurf wurde bereits eingereicht. Bestehende Aufträge unter /control/jobs prüfen; kein erneuter Start.';
      } else if (error.code === 'submission_rejected') {
        // Terminal server rejection: nothing was started, the key is spent.
        try { if (localStorage.getItem(last) === JSON.stringify(payload)) localStorage.removeItem(last); localStorage.removeItem(prefix + payload.draft_id); } catch (ignored) { blocked = true; }
        retained = null; ack.checked = false;
        status.textContent = 'Einreichung abgewiesen; nichts wurde gestartet. Für einen neuen Versuch erneut bestätigen.';
      } else if (error.code === 'csrf_failed') {
        status.textContent = error.message; // key stays stored; no automatic retry
      } else {
        status.textContent = 'Antwort unklar oder abgewiesen. Schlüssel bleibt erhalten; nur gespeicherte Einreichung erneut abfragen. ' + error.message;
      }
    } finally { busy = false; controls(); }
  };
  const readStored = () => {
    const stored = localStorage.getItem(preview ? prefix + preview.dataset.draft : last);
    if (!stored) return null;
    if (stored.length > 4096) throw new Error('Ungültiger gespeicherter Schlüssel.');
    const parsed = JSON.parse(stored);
    if (!valid(parsed) || (preview && (parsed.draft_id !== preview.dataset.draft || parsed.review_sha256 !== preview.dataset.review))) throw new Error('Gespeicherte Einreichung passt nicht zur Vorschau.');
    return parsed;
  };
  try { retained = readStored(); } catch (error) { blocked = true; status.textContent = 'Start gesperrt: Speicher/Schlüssel unklar. Bestehende Aufträge prüfen. ' + error.message; }
  if (preview) {
    ack.addEventListener('change', controls);
    start.addEventListener('click', async () => {
      if (!ack.checked || busy || blocked) return;
      if (!retained) {
        try {
          // Another tab may have created the key since page load: re-read first.
          retained = readStored();
          if (retained) { controls(); await send(retained); return; }
          const payload = {draft_id: preview.dataset.draft, review_sha256: preview.dataset.review, acknowledged: true, idempotency_key: key()};
          const bytes = JSON.stringify(payload);
          localStorage.setItem(prefix + payload.draft_id, bytes);
          localStorage.setItem(last, bytes);
          if (localStorage.getItem(prefix + payload.draft_id) !== bytes || localStorage.getItem(last) !== bytes) throw new Error('Speicherung nicht bestätigt.');
          retained = payload;
        } catch (error) { blocked = true; status.textContent = 'Kein Start: Schlüssel konnte nicht dauerhaft gespeichert werden. ' + error.message; controls(); return; }
      }
      await send(retained);
    });
  }
  retry.addEventListener('click', () => send(retained));
  byId('jobs-refresh').addEventListener('click', async () => { polls = 0; await refresh(); });
  next.addEventListener('click', async () => { if (nextCursor !== null) { cursor = nextCursor; polls = 0; await refresh(); } });
  document.addEventListener('visibilitychange', () => {
    // Resume bounded polling once; poll counter intentionally not reset.
    if (!document.hidden && suspended && inflight === 0 && polls < 120) refresh();
  });
  controls();
  await refresh();
})();
