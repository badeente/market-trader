/* Parent-authored regressions using the actual served/packaged jobs.js. */
'use strict';
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const {webcrypto} = require('node:crypto');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
class Element {
  constructor() { this.disabled=true; this.checked=false; this.listeners={}; this.children=[]; this.dataset={}; this.textContent=''; }
  addEventListener(name, fn) { this.listeners[name]=fn; }
  appendChild(child) { this.children.push(child); }
  replaceChildren(...children) { this.children=children; }
  set innerHTML(value) { throw new Error('unsafe HTML'); }
}
(async () => {
  const load = async (status, error) => {
    const ids=['job-submit','job-ack','job-retry','job-status','jobs-list','jobs-next','jobs-refresh'];
    const el=Object.fromEntries(ids.map(id=>[id,new Element()]));
    const timers=[], storage=new Map(), listeners={}; let gets=0, posts=0;
    const document={hidden:false,getElementById:id=>el[id]||null,querySelector:()=>({content:'synthetic-csrf'}),createElement:()=>new Element(),addEventListener:(n,f)=>listeners[n]=f};
    const localStorage={getItem:k=>storage.get(k)||null,setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k)};
    const fetch=async (url, options) => {
      if (options.method==='POST') { posts++; assert.match(url,/\/cancel$/); return {ok:false,status:500,json:async()=>({error:{code:'temporary',message:'synthetic failure'}})}; }
      gets++;
      return {ok:true,json:async()=>({data:{items:[{job_id:status==='rejected'?null:'job-'+'1'.repeat(32),submission_id:'submission-synthetic',status}],next_cursor:null}})};
    };
    await vm.runInNewContext(input.script,{document,fetch,localStorage,crypto:webcrypto,Uint8Array,AbortSignal,console,setTimeout:(fn,ms)=>{timers.push({fn,ms});return timers.length;},clearTimeout:()=>{}},{timeout:2000});
    return {el,timers,listeners,counts:()=>({gets,posts})};
  };
  if (input.case==='terminal') {
    const terminal=['rejected','completed','failed','cancelled','timed_out','interrupted','unresolved'];
    for (const status of terminal) {
      const page=await load(status);
      assert.equal(page.timers.length,0, status+' must not schedule polling');
      page.listeners.visibilitychange(); await new Promise(resolve=>setImmediate(resolve));
      assert.deepEqual(page.counts(),{gets:1,posts:0});
      assert.equal(page.el['jobs-list'].children[0].children.length,0);
    }
    const active=await load('running');
    assert.equal(active.timers.length,1, 'running must still poll');
    process.stdout.write(JSON.stringify({terminal:7,active_polling:true}));
  } else if (input.case==='cancel') {
    const page=await load('running');
    const button=page.el['jobs-list'].children[0].children[0];
    await button.listeners.click();
    assert.match(page.el['job-status'].textContent,/^Abbruchantwort unklar/);
    assert.equal(button.disabled,false,'generic cancel error must re-enable explicit user action');
    assert.deepEqual(page.counts(),{gets:1,posts:1},'no automatic refresh or retry after unknown cancel response');
    process.stdout.write(JSON.stringify({cancel_reenabled:true,no_auto_retry:true}));
  } else throw new Error('unknown case');
})().catch(error=>{console.error(error);process.exitCode=1;});
