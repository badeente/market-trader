/* Executed jobs.js: result links only for completed, exact API references. */
'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const {webcrypto}=require('node:crypto');
const input=JSON.parse(fs.readFileSync(0,'utf8'));
class Element{constructor(tag){this.tag=tag;this.children=[];this.listeners={};this.dataset={};this.disabled=false;this.checked=false;this.textContent='';}appendChild(n){this.children.push(n);}replaceChildren(...n){this.children=n;}addEventListener(k,f){this.listeners[k]=f;}set innerHTML(v){throw new Error('unsafe HTML');}}
(async()=>{
 const id='job-'+'a'.repeat(32),url='/control/api/v1/jobs/'+id+'/result';
 const names=['job-submit','job-ack','job-retry','job-status','jobs-list','jobs-next','jobs-refresh'];
 const elements=Object.fromEntries(names.map(n=>[n,new Element('div')]));
 const document={hidden:false,getElementById:id=>elements[id]||null,querySelector:()=>({content:'synthetic'}),createElement:t=>new Element(t),addEventListener(){}};
 const row={job_id:id,status:input.case==='queued'?'queued':'completed',result:input.case==='ap93'?null:{comparison_url:input.case==='hostile'?'https://evil.invalid/':url}};
 await vm.runInNewContext(input.script,{document,fetch:async()=>({ok:true,json:async()=>({data:{items:[row],next_cursor:null}})}),localStorage:{getItem:()=>null},crypto:webcrypto,Uint8Array,AbortSignal,console,setTimeout:()=>1,clearTimeout:()=>{}},{timeout:2000});
 const links=elements['jobs-list'].children[0].children.filter(n=>n.tag==='a');
 if(input.case==='completed'){assert.equal(links.length,1,'completed job needs its exact result link');assert.equal(links[0].href,'/control/jobs?result='+id);}
 else assert.equal(links.length,0,'old phase, queued and hostile references must not gain result links');
 process.stdout.write(JSON.stringify({case:input.case,passed:true}));
})().catch(error=>{console.error(error);process.exitCode=1;});
