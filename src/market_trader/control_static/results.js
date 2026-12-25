'use strict';
// AP9.4: one selected, verified comparison; no arbitrary URLs or parallel render races.
(() => {
  const root = document.getElementById('ap94-results');
  if (!root) return;
  const svgNS = 'http://www.w3.org/2000/svg';
  const validId = id => typeof id === 'string' && /^job-[0-9a-f]{32}$/.test(id);
  const pathFor = id => '/control/api/v1/jobs/' + id + '/result';
  const node = (tag, cls, value) => {
    const item = document.createElement(tag);
    if (cls) item.className = cls;
    if (value !== undefined && value !== null) item.textContent = String(value);
    return item;
  };
  const format = value => {
    if (value === undefined || value === null || value === '') return '–';
    if (typeof value === 'object') return JSON.stringify(value);
    const text = String(value);
    return /^[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$/.test(text) ? text.replace('.', ',') : text;
  };
  const date = value => typeof value === 'string' ? value.slice(0, 10) : '–';
  const api = async path => {
    const response = await fetch(path, {credentials: 'same-origin', signal: AbortSignal.timeout(15000)});
    const body = await response.json();
    if (!response.ok) throw new Error(body && body.error && typeof body.error.message === 'string'
      ? body.error.message : 'Anfrage nicht verfügbar.');
    if (!body || !body.data || typeof body.data !== 'object') throw new Error('Ungültige Ergebnisantwort.');
    return body.data;
  };
  const table = (headers, rows) => {
    const wrapper = node('div', 'ap94-table-wrap');
    wrapper.tabIndex = 0;
    wrapper.setAttribute('aria-label', headers.join(', ') + ' – horizontal scrollbar');
    const result = node('table', 'ap94-table');
    const header = node('tr');
    for (const label of headers) {
      const th = node('th', null, label); th.setAttribute('scope', 'col'); header.appendChild(th);
    }
    result.appendChild(header);
    for (const row of rows) {
      const tr = node('tr');
      for (const value of row) tr.appendChild(node('td', null, format(value)));
      result.appendChild(tr);
    }
    wrapper.appendChild(result);
    return wrapper;
  };
  // AP94-L2: difference tables keep the producer's missing markers distinct
  // from explicit JSON null. table() applies format() once to every cell, so
  // normal values pass through untouched; only missing/null get fixed labels.
  // Safe textContent only; no innerHTML, no URLs.
  const diffCell = (value, missing) => {
    if (missing) return 'Feld fehlt';
    if (value === null) return 'null';
    return value;
  };
  const differences = (label, rows) => {
    const section = node('details', 'ap94-diffs');
    section.appendChild(node('summary', null, label + ' (' + rows.length + ')'));
    if (rows.length) section.appendChild(table(['Feld', 'Referenz', 'Variante'], rows.map(r => [r.field, diffCell(r.left, r.left_missing), diffCell(r.right, r.right_missing)])));
    else section.appendChild(node('p', null, 'Keine Unterschiede.'));
    return section;
  };
  const chart = (kind, title, supplied, unit, timeAxis) => {
    const section = node('section', 'ap94-chart');
    section.appendChild(node('h4', null, title));
    const series = supplied.map(s => ({...s, points: s.values.filter(p => p[0] !== null).map(p => {
      const x = timeAxis ? Date.parse(p[0]) : Number(p[0]), y = Number(p[1]);
      if (!Number.isFinite(x) || !Number.isFinite(y)) throw new Error('Kurvenwerte sind nicht darstellbar.');
      return [x, y];
    })}));
    const points = series.flatMap(s => s.points);
    if (!points.length) { section.appendChild(node('p', null, 'Keine datierten Kurvenpunkte verfügbar.')); return section; }
    const xmin = Math.min(...points.map(p => p[0])), xmax = Math.max(...points.map(p => p[0]));
    const ymin = Math.min(0, ...points.map(p => p[1])), ymax = Math.max(0, ...points.map(p => p[1]));
    const scale = Math.max(1, Math.abs(ymin), Math.abs(ymax));
    const span = (ymax / scale - ymin / scale) || 1;
    const svg = document.createElementNS(svgNS, 'svg');
    for (const [k,v] of Object.entries({viewBox:'0 0 640 220',role:'img','aria-label':title+' · '+unit,
      'data-chart':kind,'data-y-min':ymin,'data-y-max':ymax})) svg.setAttribute(k, String(v));
    const svgText = (x,y,text) => { const t=document.createElementNS(svgNS,'text'); t.setAttribute('x',String(x)); t.setAttribute('y',String(y)); t.textContent=text; svg.appendChild(t); };
    svgText(2, 22, format(ymax)); svgText(2, 178, format(ymin));
    svgText(60, 204, timeAxis ? new Date(xmin).toISOString().slice(0,10) : 'Epoche '+xmin);
    svgText(480, 204, timeAxis ? new Date(xmax).toISOString().slice(0,10) : 'Epoche '+xmax);
    const legend = node('ul', 'ap94-legend');
    for (const s of series) {
      const line = document.createElementNS(svgNS, 'polyline');
      const coordinates = s.points.map(p => [60+(p[0]-xmin)/(xmax-xmin||1)*560,
        178-(p[1]/scale-ymin/scale)/span*160].map(v=>v.toFixed(1)).join(',')).join(' ');
      for (const [k,v] of Object.entries({points:coordinates,fill:'none',stroke:s.color,'stroke-width':'2',
        'data-series':s.id,'stroke-dasharray':s.dashed?'6 4':'none'})) line.setAttribute(k,v);
      svg.appendChild(line);
      legend.appendChild(node('li', s.colorClass, s.label + (s.dashed ? ' · gestrichelt' : ' · durchgezogen')));
    }
    section.appendChild(node('p', 'ap94-note', unit+' · gemeinsame Achsen · Bereich '+format(ymin)+' bis '+format(ymax)));
    section.appendChild(legend);
    const scroll = node('figure', 'ap94-chart-scroll'); scroll.tabIndex=0;
    scroll.setAttribute('aria-label',title+' – horizontal scrollbar'); scroll.appendChild(svg); section.appendChild(scroll);
    return section;
  };
  const card = (label, data) => {
    const result=node('article','ap94-card');
    result.appendChild(node('h4',null,label+': '+format(data.name)+' ('+format(data.model_kind)+')'));
    result.appendChild(node('p',null,'Lauf '+format(data.run_id)+' · '+format(data.status)+' · erstellt '+format(data.created_at)));
    result.appendChild(node('p',null,'Hypothese: '+format(data.hypothesis)));
    const period=data.period||{};
    result.appendChild(node('p',null,'Training '+date(period.training_start)+' bis '+date(period.training_end)+
      ' · Entwicklung '+date(period.validation_start)+' bis '+date(period.validation_end)));
    const metrics=data.metrics||{};
    result.appendChild(table(['Kennzahl','Wert'],[
      ['MAE (bp)',metrics.mae_bp],['RMSE (bp)',metrics.rmse_bp],['Netto (simulierte Punkte)',metrics.net_points],
      ['Kosten (simulierte Punkte)',metrics.cost_points],['Max. Drawdown (simulierte Punkte)',metrics.drawdown_points],['Trades',metrics.trade_count]]));
    const forecasts=Object.entries(data.metrics_by_model||{});
    if(forecasts.length)result.appendChild(table(['Modell','MAE bp','RMSE bp'],forecasts.map(([name,m])=>[name,m.mae_bp,m.rmse_bp])));
    const months=Array.isArray(data.monthly)?data.monthly:[];
    result.appendChild(node('h5',null,'Monatliche Werte'));
    if(months.length)result.appendChild(table(['Monat','Trades','Netto','Kosten'],months.map(m=>[m.month,m.trade_count,m.net_points,m.modeled_cost_points])));
    else result.appendChild(node('p',null,'Keine monatlichen Werte gespeichert.'));
    if(data.training)result.appendChild(node('p',null,'Beste Epoche '+format(data.training.best_epoch)+' · Stoppgrund '+format(data.training.stopping_reason)));
    const curves=data.curves||{};
    result.appendChild(node('p','ap94-note','Kurven: '+format(curves.source_count)+' gespeicherte Punkte'+(curves.sampled?', Anzeige ausgedünnt; Kennzahlen aus vollständigen Artefakten.':', vollständig angezeigt.')));
    const examples=data.examples||{};
    if(Array.isArray(examples.points)&&examples.points.length){
      result.appendChild(node('h5',null,'Chronologische Beispiele ('+examples.points.length+' von '+format(examples.source_count)+')'));
      result.appendChild(table(['Zeitpunkt','Vorhersage (Rendite)','Istwert (Rendite)'],examples.points.map(p=>[p.at,p.predicted,p.actual])));
    }
    for(const warning of data.warnings||[])result.appendChild(node('p','ap94-warning',warning));
    return result;
  };
  const render = data => {
    const c=data.comparison,ref=data.runs.reference,variant=data.runs.variant;
    const result=node('section','ap94-result');
    // AP9.7: name-led heading when the selected job carries a validated label.
    const labelled=labels.get(data.job_id);
    const rawLabel=labelled&&typeof labelled.name==='string'?labelled.name.trim():'';
    const named=rawLabel&&rawLabel.length<=100?rawLabel:'';
    result.appendChild(node('h3',null,named?'Vergleich: '+named+' · Referenz/Variante':'Auftrag '+data.job_id+' · Vergleich Referenz/Variante'));
    result.appendChild(node('p',c.compatible?'ap94-basis':'ap94-warning','Vergleichsbasis: '+format(c.basis)));
    for(const warning of c.warnings||[])result.appendChild(node('p','ap94-warning',warning));
    result.appendChild(differences('Parameter-Diff',c.parameter_differences||[]));
    result.appendChild(differences('Bedingungen-Signatur-Diff',c.condition_differences||[]));
    result.appendChild(differences('Metadaten-Diff',c.metadata_differences||[]));
    const sides=[['reference','Referenz',ref,'#a4d5ff','ap94-ref'],['variant','Variante',variant,'#ffb86b','ap94-var']];
    for(const kind of ['equity','drawdown'])result.appendChild(chart(kind,kind==='equity'?'Gemeinsame Equity':'Gemeinsamer Drawdown',
      sides.map(([id,label,d,color,colorClass])=>({id,label,color,colorClass,values:(d.curves||{})[kind]||[]})), 'Simulierte Punkte je fixer Einheit',true));
    const losses=[];
    for(const [id,label,d,color,colorClass] of sides)for(const [field,suffix,dashed] of [['training_mse','Training',false],['validation_mse','Validierung',true]]){
      const history=(d.training&&d.training.history)||[];
      if(history.length)losses.push({id:id+'-'+suffix,label:label+' '+suffix,color,colorClass,dashed,values:history.map(e=>[e.epoch,e[field]])});
    }
    if(losses.length)result.appendChild(chart('loss','Gemeinsame Verlustkurven',losses,'MSE laut Trainingsartefakt',false));
    result.appendChild(card('Referenz',ref)); result.appendChild(card('Variante',variant));
    for(const warning of data.warnings||[])result.appendChild(node('p','ap94-warning',warning));
    result.appendChild(node('p','ap94-note','Kein Gewinner wird ausgewählt; alle Zahlen stammen aus geprüften Artefakten. Entwicklungs-/Checkpointdaten sind kein unabhängiger Zukunftstest.'));
    return result;
  };
  // The permanent toolbar is never replaced by loading/error/result content.
  const heading=node('h2',null,'Ergebnisse abgeschlossener Aufträge');
  const toolbar=node('div','ap94-toolbar');
  const label=node('label',null,'Abgeschlossenen Auftrag auswählen');label.setAttribute('for','ap94-job');
  const picker=node('select');picker.id='ap94-job';
  const refreshButton=node('button',null,'Ergebnisse neu laden');refreshButton.id='ap94-refresh';refreshButton.type='button';
  const previous=node('button',null,'Vorherige Ergebnisse');previous.id='ap94-previous';previous.type='button';previous.disabled=true;
  const next=node('button',null,'Weitere Ergebnisse');next.id='ap94-next';next.type='button';next.disabled=true;
  const body=node('div','ap94-content');
  for(const item of [label,picker,refreshButton,previous,next])toolbar.appendChild(item);
  root.replaceChildren(heading,toolbar,body);
  let cursor=0,nextCursor=null,sequence=0,selection=null,pinned=false;
  const cursors=[];
  // AP9.7: id->item map for readable picker labels; rebuilt atomically per page.
  const labels=new Map();
  const optionLabel = id => {
    const item = labels.get(id);
    const raw = item && typeof item.name === 'string' ? item.name.trim() : '';
    const head = raw && raw.length <= 100 ? raw : 'job-…' + id.slice(-4);
    const created = item && typeof item.created_at === 'string' ? item.created_at : '';
    const day = /^\d{4}-\d{2}-\d{2}/.test(created) ? created.slice(0, 10) : '';
    return day ? head + ' · ' + day : head;
  };
  const target=new URLSearchParams(location.search).get('result');
  if(target&&validId(target)){selection=target;pinned=true;}
  const show = async mine => {
    if(!selection){body.replaceChildren(node('p',null,'Derzeit keine abgeschlossenen Aufträge mit Ergebnis auf dieser Seite.'));return;}
    const chosen=selection;
    body.replaceChildren(node('p',null,'Ergebnis wird geprüft und geladen.'));
    try{
      const data=await api(pathFor(chosen));
      if(mine!==sequence)return;
      if(data.job_id!==chosen||!data.runs||!data.runs.reference||!data.runs.variant||!data.comparison||typeof data.comparison.compatible!=='boolean')throw new Error('Ungültige Ergebnisantwort.');
      const rendered=render(data);
      if(mine!==sequence)return;
      history.replaceState(null,'',location.pathname+'?result='+chosen);
      body.replaceChildren(rendered);
    }catch(error){if(mine===sequence)body.replaceChildren(node('p','ap94-error','Ergebnisse nicht verfügbar. '+error.message));}
  };
  const refresh = async () => {
    const mine=++sequence;
    body.replaceChildren(node('p',null,'Gespeicherte Aufträge werden geladen.'));
    try{
      const page=await api('/control/api/v1/jobs?limit=25&cursor='+cursor);
      if(mine!==sequence)return;
      if(!Array.isArray(page.items)||page.items.length>25)throw new Error('Ungültige Auftragsliste.');
      // AP9.7: readable picker labels from the freshly validated page only.
      labels.clear();
      for(const item of page.items)if(item&&validId(item.job_id))labels.set(item.job_id,item);
      nextCursor=Number.isSafeInteger(page.next_cursor)&&page.next_cursor>cursor&&page.next_cursor<=1000?page.next_cursor:null;
      const completed=page.items.filter(j=>validId(j.job_id)&&j.status==='completed'&&j.result&&j.result.comparison_url===pathFor(j.job_id));
      if(!pinned&&!completed.some(j=>j.job_id===selection))selection=completed.length?completed[0].job_id:null;
      const ids=completed.map(j=>j.job_id);
      if(pinned&&selection&&!ids.includes(selection))ids.unshift(selection);
      picker.replaceChildren();
      for(const id of ids){const option=node('option',null,optionLabel(id));option.value=id;picker.appendChild(option);}
      picker.value=selection||'';picker.disabled=!ids.length;
      next.disabled=nextCursor===null;previous.disabled=!cursors.length;
      await show(mine);
    }catch(error){if(mine===sequence)body.replaceChildren(node('p','ap94-error','Ergebnisse nicht verfügbar. '+error.message));}
  };
  refreshButton.addEventListener('click',refresh);
  picker.addEventListener('change',async()=>{if(!validId(picker.value))return;selection=picker.value;pinned=true;await show(++sequence);});
  next.addEventListener('click',async()=>{if(nextCursor===null)return;cursors.push(cursor);cursor=nextCursor;selection=null;pinned=false;await refresh();});
  previous.addEventListener('click',async()=>{if(!cursors.length)return;cursor=cursors.pop();selection=null;pinned=false;await refresh();});
  refresh();
})();
