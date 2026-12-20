/* Execute served AP9.3 JS, retaining browser storage across reload. */
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const {webcrypto} = require('node:crypto');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
class Element {
  constructor() { this.disabled=true; this.checked=false; this.listeners={}; this.children=[]; this.dataset={}; this.textContent=''; }
  addEventListener(name, callback) { this.listeners[name]=callback; }
  appendChild(child) { this.children.push(child); }
  replaceChildren(...children) { this.children=children; }
  set innerHTML(value) { throw new Error('unsafe HTML'); }
}
(async () => {
  const storage=new Map(); let posts=[], polls=0;
  const localStorage={getItem:k=>storage.get(k)||null,setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k)};
  const run = async preview => {
    const ids=['job-preview','job-submit','job-ack','job-retry','job-status','jobs-list','jobs-next','jobs-refresh'];
    const el=Object.fromEntries(ids.map(id=>[id,new Element()]));
    if (preview) el['job-preview'].dataset={draft:'draft-'+'1'.repeat(32),review:'sha256:'+'2'.repeat(64)};
    else el['job-preview']=null;
    const document={hidden:false,getElementById:id=>el[id],querySelector:()=>({content:'csrf'}),createElement:()=>new Element(),listeners:{},addEventListener(n,c){this.listeners[n]=c;}};
    const fetch=async (url, options) => {
      if (options.method==='POST') {
        assert.equal(url,'/control/api/v1/jobs');
        assert.equal(options.headers['X-CSRFToken'],'csrf');
        const payload=JSON.parse(options.body); posts.push(payload);
        assert.equal(localStorage.getItem('ap93-last-submission'),options.body);
        if (posts.length===1) throw new Error('lost response');
        return {ok:true,json:async()=>({data:{job_id:'job-'+'3'.repeat(32),status:'queued'}})};
      }
      polls++;
      return {ok:true,json:async()=>({data:{items:[],next_cursor:null}})};
    };
    await vm.runInNewContext(input.script,{document,fetch,localStorage,crypto:webcrypto,Uint8Array,AbortSignal,console,setTimeout,clearTimeout},{timeout:2000});
    return el;
  };
  const first=await run(true);
  assert.equal(first['job-submit'].disabled,true);
  await first['job-submit'].listeners.click(); assert.equal(posts.length,0);
  first['job-ack'].checked=true; first['job-ack'].listeners.change();
  await first['job-submit'].listeners.click();
  assert.equal(posts.length,1);
  assert.match(first['job-status'].textContent,/Schlüssel bleibt erhalten/);
  const second=await run(false);
  assert.equal(second['job-retry'].disabled,false);
  await second['job-retry'].listeners.click();
  assert.deepEqual(posts[0],posts[1]);
  // Initial pages plus successful replay status read. Both reload reads matter.
  assert.equal(polls,3);
  const base={posts:posts.length,same_key:posts[0].idempotency_key===posts[1].idempotency_key,polls};
  const ids=['job-preview','job-submit','job-ack','job-retry','job-status','jobs-list','jobs-next','jobs-refresh'];
  const load=async (fetch, preview) => {
    const el=Object.fromEntries(ids.map(id=>[id,new Element()]));
    if (preview) el['job-preview'].dataset={draft:'draft-'+'1'.repeat(32),review:'sha256:'+'2'.repeat(64)}; else el['job-preview']=null;
    const document={hidden:false,getElementById:id=>el[id],querySelector:()=>({content:'csrf'}),createElement:()=>new Element(),listeners:{},addEventListener(n,c){this.listeners[n]=c;}};
    await vm.runInNewContext(input.script,{document,fetch,localStorage,crypto:webcrypto,Uint8Array,AbortSignal,console,setTimeout,clearTimeout},{timeout:2000});
    return el;
  };
  const arm=async el => { el['job-ack'].checked=true; el['job-ack'].listeners.change(); };
  const page=items=>({ok:true,json:async()=>({data:{items,next_cursor:null}})});
  // Two preview tabs opened before any key existed; deleted storage is the same server-visible case.
  storage.clear(); const sent=[];
  const okFetch=async (url, options) => {
    if (options.method==='POST') { sent.push(JSON.parse(options.body)); return {ok:true,json:async()=>({data:{job_id:'job-'+'4'.repeat(32),status:'queued'}})}; }
    return page([]);
  };
  const tab1=await load(okFetch,true), tab2=await load(okFetch,true);
  await arm(tab2); await tab2['job-submit'].listeners.click();
  await arm(tab1); await tab1['job-submit'].listeners.click();
  assert.equal(sent.length,2);
  assert.equal(sent[0].idempotency_key,sent[1].idempotency_key, 'second tab must reuse the stored key');
  assert.equal(storage.get('ap93-submission:draft-'+'1'.repeat(32)),JSON.stringify(sent[0]));
  // Server-side per-draft guard: sanitized pointer to existing jobs, no retry loop.
  storage.clear(); sent.length=0;
  const guarded=async (url, options) => {
    if (options.method==='POST') { sent.push(1); return {ok:false,json:async()=>({error:{code:'draft_already_submitted',message:'Server: bereits eingereicht'}})}; }
    return page([]);
  };
  const conflict=await load(guarded,true); await arm(conflict); await conflict['job-submit'].listeners.click();
  assert.match(conflict['job-status'].textContent,/bereits eingereicht/);
  assert.match(conflict['job-status'].textContent,/\/control\/jobs/);
  assert.doesNotMatch(conflict['job-status'].textContent,/Schlüssel bleibt erhalten/);
  assert.equal(conflict['job-submit'].disabled,true); assert.equal(conflict['job-retry'].disabled,true);
  // Terminal server rejection frees the stored key (draft stays resubmittable with a new key).
  storage.clear();
  const rejected=async (url, options) => {
    if (options.method==='POST') return {ok:false,json:async()=>({error:{code:'submission_rejected',message:'abgewiesen'}})};
    return page([]);
  };
  const terminal=await load(rejected,true); await arm(terminal); await terminal['job-submit'].listeners.click();
  assert.equal(storage.has('ap93-submission:draft-'+'1'.repeat(32)),false);
  assert.match(terminal['job-status'].textContent,/abgewiesen/);
  assert.equal(terminal['job-retry'].disabled,true);
  // Overlapping manual refreshes resolving out of order: only the newest request renders.
  const pending=[]; let gets=0;
  const deferred=async (url, options) => { gets++; if (gets===1) return page([]); return new Promise(resolve=>pending.push(resolve)); };
  const jobs=await load(deferred,false);
  const one=jobs['jobs-refresh'].listeners.click(), two=jobs['jobs-refresh'].listeners.click();
  assert.equal(pending.length,2);
  const row=(char)=>page([{job_id:'job-'+char.repeat(32),status:'completed'}]);
  pending[1](row('b')); await two;
  pending[0](row('a')); await one;
  assert.equal(jobs['jobs-list'].children.length,1);
  assert.match(jobs['jobs-list'].children[0].textContent,/job-b{32}/);
  assert.equal(gets,3);
  // AP9.3 fix3 A: 403 csrf_failed gets a distinct sanitized message; key retained; no retry/new key.
  const CSRF='Sitzung abgelaufen oder Cookie fehlt. Seite neu laden (nicht neu starten): der gespeicherte Schlüssel bleibt erhalten, ein bereits gestarteter Auftrag bleibt bestehen.';
  const csrfBody={ok:false,status:403,json:async()=>({error:{code:'csrf_failed',message:'Gültiger CSRF-Token erforderlich.'}})};
  storage.clear(); let csrfPosts=0;
  const csrfSubmit=async (url, options) => { if (options.method==='POST') { csrfPosts++; return csrfBody; } return page([]); };
  const cs=await load(csrfSubmit,true); await arm(cs); await cs['job-submit'].listeners.click();
  assert.equal(cs['job-status'].textContent,CSRF);
  assert.equal(csrfPosts,1);
  const kept=storage.get('ap93-submission:draft-'+'1'.repeat(32));
  assert.ok(kept,'key must be retained on csrf_failed');
  assert.equal(storage.get('ap93-last-submission'),kept);
  assert.equal(cs['job-retry'].disabled,false); assert.equal(cs['job-submit'].disabled,false);
  await cs['job-submit'].listeners.click(); // explicit user click reuses the same key
  assert.equal(csrfPosts,2); assert.equal(storage.get('ap93-submission:draft-'+'1'.repeat(32)),kept);
  // Non-403 or other codes keep generic handling.
  storage.clear();
  const other=async (url, options) => options.method==='POST' ? {ok:false,status:403,json:async()=>({error:{code:'forbidden',message:'Nein'}})} : page([]);
  const ot=await load(other,true); await arm(ot); await ot['job-submit'].listeners.click();
  assert.match(ot['job-status'].textContent,/Schlüssel bleibt erhalten; nur gespeicherte/); assert.doesNotMatch(ot['job-status'].textContent,/Sitzung abgelaufen/);
  // Cancel path.
  const running=page([{job_id:'job-'+'5'.repeat(32),status:'running'}]); let cancelPosts=0, cgets=0;
  const cancelFetch=async (url, options) => {
    if (options.method==='POST') { cancelPosts++; return csrfBody; }
    cgets++; return running;
  };
  const cj=await load(cancelFetch,false);
  const btn=cj['jobs-list'].children[0].children[0];
  await btn.listeners.click();
  assert.equal(cj['job-status'].textContent,CSRF);
  assert.equal(cancelPosts,1); assert.equal(cgets,1); // no automatic retry or refresh loop
  assert.equal(btn.disabled,false);
  // Cancel with a different error keeps generic text.
  const cg=await load(async (u,o)=>o.method==='POST'?{ok:false,status:500,json:async()=>({error:{code:'x',message:'kaputt'}})}:running,false);
  await cg['jobs-list'].children[0].children[0].listeners.click();
  assert.match(cg['job-status'].textContent,/^Abbruchantwort unklar\. Status prüfen; kaputt/);
  // Fix B: resume bounded polling on visibility.
  const timers=[]; const fakeSet=(fn,ms)=>{timers.push({fn,ms}); return timers.length;}; const fakeClear=id=>{if(timers[id-1]) timers[id-1].cleared=true;};
  const vis=async (items, hidden, hold) => {
    const el=Object.fromEntries(ids.map(id=>[id,new Element()])); el['job-preview']=null;
    const document={hidden,getElementById:id=>el[id],querySelector:()=>({content:'csrf'}),createElement:()=>new Element(),listeners:{},addEventListener(n,c){this.listeners[n]=c;}};
    const state={gets:0,resolvers:[]};
    const f=async()=>{ state.gets++; if (hold && state.gets>1) return new Promise(r=>state.resolvers.push(r)); return page(items); };
    timers.length=0;
    await vm.runInNewContext(input.script,{document,fetch:f,localStorage,crypto:webcrypto,Uint8Array,AbortSignal,console,setTimeout:fakeSet,clearTimeout:fakeClear},{timeout:2000});
    return {el,document,state};
  };
  const live=()=>timers.filter(t=>!t.cleared).length;
  const active=[{job_id:'job-'+'6'.repeat(32),status:'running'}];
  // hidden at load: suspended, no timer; becoming visible -> exactly one refresh, timer re-armed.
  const h=await vis(active,true,false);
  assert.equal(h.state.gets,1); assert.equal(live(),0);
  assert.equal(typeof h.document.listeners.visibilitychange,'function');
  h.document.listeners.visibilitychange(); // still hidden: nothing
  await Promise.resolve(); assert.equal(h.state.gets,1);
  h.document.hidden=false; h.document.listeners.visibilitychange(); h.document.listeners.visibilitychange();
  await new Promise(r=>setImmediate(r));
  assert.equal(h.state.gets,2); assert.equal(live(),1);
  h.document.listeners.visibilitychange(); await new Promise(r=>setImmediate(r)); // polling normally: no-op
  assert.equal(h.state.gets,2); assert.equal(live(),1);
  // Hide again while timer is armed and let it fire hidden -> suspended; visible resumes once.
  h.document.hidden=true; const t=timers.find(x=>!x.cleared); t.cleared=true; await t.fn();
  assert.equal(h.state.gets,3); assert.equal(live(),0);
  h.document.hidden=false; h.document.listeners.visibilitychange(); await new Promise(r=>setImmediate(r));
  assert.equal(h.state.gets,4); assert.equal(live(),1);
  // Visible event with no suspension (terminal jobs): nothing.
  const done=await vis([{job_id:'job-'+'7'.repeat(32),status:'completed'}],false,false);
  done.document.listeners.visibilitychange(); await new Promise(r=>setImmediate(r));
  assert.equal(done.state.gets,1); assert.equal(live(),0);
  // In flight: suspended page, manual refresh pending, visible event must not start another.
  const fl=await vis(active,true,true);
  fl.document.hidden=false;
  const pend=fl.el['jobs-refresh'].listeners.click(); // in flight (held)
  assert.equal(fl.state.gets,2);
  fl.document.listeners.visibilitychange(); await new Promise(r=>setImmediate(r));
  assert.equal(fl.state.gets,2);
  fl.state.resolvers[0](page(active)); await pend;
  // Cap: after 120 polls, visibility does not resume.
  const cap=await vis(active,false,false);
  for (let i=0;i<130;i++) { const tt=timers.filter(x=>!x.cleared).pop(); if (!tt) break; tt.cleared=true; await tt.fn(); }
  assert.equal(live(),0); const before=cap.state.gets; assert.equal(before,120);
  cap.document.hidden=true; cap.document.hidden=false; cap.document.listeners.visibilitychange(); await new Promise(r=>setImmediate(r));
  assert.equal(cap.state.gets,before); assert.equal(live(),0);
  process.stdout.write(JSON.stringify({...base,tabs:true,conflict:true,rejected_cleared:true,stale_ignored:true,csrf_message:true,visibility_resume:true}),()=>process.exit(0)); // pending 5 s poll timers of active-job fixtures must not hold the harness open
})().catch(error=>{console.error(error);process.exitCode=1;});
