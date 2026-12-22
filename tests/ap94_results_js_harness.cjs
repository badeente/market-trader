/* State/escaping checks against actual HTTP producer data (never guessed card shape). */
'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const input=JSON.parse(fs.readFileSync(0,'utf8'));
class Element{constructor(tag){this.tag=tag;this.children=[];this.listeners={};this.attributes={};this.className='';this.textContent='';this.value='';}setAttribute(k,v){this.attributes[k]=String(v);}addEventListener(k,f){this.listeners[k]=f;}appendChild(n){this.children.push(n);return n;}replaceChildren(...n){this.children=n;}set innerHTML(v){throw new Error('unsafe HTML');}}
const text=n=>(n.textContent||'')+'\n'+n.children.map(text).join('\n');
(async()=>{
 const run=async fetch=>{
  const root=new Element('section');
  const document={getElementById:id=>id==='ap94-results'?root:null,createElement:t=>new Element(t),createElementNS:(ns,t)=>new Element(t)};
  await vm.runInNewContext(input.script,{document,fetch,AbortSignal,URLSearchParams,URL,location:{pathname:'/control/jobs',search:''},history:{replaceState(){}},console,setTimeout,clearTimeout},{timeout:2000});
  for(let i=0;i<5;i++)await new Promise(r=>setImmediate(r));
  return text(root);
 };
 const list=data=>({ok:true,json:async()=>({data:{items:data?[{job_id:data.job_id,status:'completed',result:{comparison_url:'/control/api/v1/jobs/'+data.job_id+'/result'}}]:[],next_cursor:null}})});
 const fetcher=data=>async url=>url.includes('?')?list(data):{ok:true,json:async()=>({data})};
 const compatible=await run(fetcher(input.responses.compatible));
 assert.match(compatible,/Vergleichsbasis: Gleiche Vergleichssignatur/);
 assert.match(compatible,/model\.learning_rate/);
 assert.match(compatible,/Monatliche Werte/);
 assert.ok(compatible.includes(input.responses.compatible.runs.reference.name),'actual untrusted reference name is literal text');
 assert.ok(compatible.includes(String(input.responses.compatible.runs.variant.metrics.net_points).replace('.',',')),'actual summary is present');
 assert.match(compatible,/Kein Gewinner wird ausgewählt/);
 const incompatible=await run(fetcher(input.responses.incompatible));
 assert.match(incompatible,/nicht direkt vergleichbar/);assert.match(incompatible,/keine Rangfolge/);
 assert.doesNotMatch(incompatible,/Gewinner-Ranking|beste Variante|Auswahl getroffen/);
 const error=await run(async url=>url.includes('?')?list(input.responses.compatible):{ok:false,json:async()=>({error:{code:'result_not_ready',message:'kaputt'}})});
 assert.match(error,/Ergebnisse nicht verfügbar\. kaputt/);
 const empty=await run(async()=>list(null));assert.match(empty,/Derzeit keine abgeschlossenen Aufträge mit Ergebnis/);
 process.stdout.write(JSON.stringify({rendered:true,incompatible_warned:true,error_state:true,empty_state:true}));
})().catch(error=>{console.error(error);process.exitCode=1;});
