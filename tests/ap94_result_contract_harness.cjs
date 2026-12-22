/* AP9.4 consumer contract: real HTTP producer payload, not a guessed card. */
'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const input=JSON.parse(fs.readFileSync(0,'utf8'));
class Element {
  constructor(tag='div'){this.tag=tag;this.children=[];this.attributes={};this.listeners={};this.className='';this.textContent='';this.id='';this.value='';this.disabled=false;this.dataset={};}
  appendChild(n){this.children.push(n);return n;}
  replaceChildren(...n){this.children=n;}
  setAttribute(k,v){this.attributes[k]=String(v);}
  addEventListener(k,v){this.listeners[k]=v;}
  set innerHTML(v){throw new Error('unsafe HTML');}
}
const walk=n=>[n,...n.children.flatMap(walk)];
const text=n=>(n.textContent||'')+'\n'+n.children.map(text).join('\n');
const tick=async()=>{for(let i=0;i<5;i++)await new Promise(r=>setImmediate(r));};
const equalNumbers=(a,b)=>{assert.equal(a.length,b.length);for(let i=0;i<a.length;i++)assert.ok(Math.abs(a[i]-b[i])<=0.11,`coordinate ${a[i]} != ${b[i]}`);};
(async()=>{
  const compatible=input.case==='missing'?input.responses.missing:input.responses.compatible,incompatible=input.responses.incompatible;
  const ids=[compatible.job_id,incompatible.job_id];
  const row=id=>({job_id:id,status:'completed',result:{comparison_url:'/control/api/v1/jobs/'+id+'/result'}});
  const root=new Element('section');root.id='ap94-results';
  const calls=[],pending=[];let defer=false;
  const byId=id=>walk(root).find(n=>n.id===id||n.attributes.id===id)||null;
  const page=(items,next_cursor=null)=>({ok:true,json:async()=>({data:{items,next_cursor}})});
  const payload=data=>({ok:true,json:async()=>({data})});
  const location={pathname:'/control/jobs',search:input.case==='direct'?'?result='+ids[1]:'',href:'http://control.test/control/jobs'};
  const history={replaceState:(state,title,url)=>{location.search=String(url).includes('?')?'?'+String(url).split('?')[1]:'';}};
  const document={getElementById:id=>id==='ap94-results'?root:byId(id),createElement:t=>new Element(t),createElementNS:(ns,t)=>new Element(t)};
  const fetch=async(url,options)=>{
    calls.push(String(url));assert.ok(String(url).startsWith('/control/api/v1/jobs'),'same-origin fixed API only');
    if(String(url).includes('?')){
      if(defer)return new Promise(resolve=>pending.push(resolve));
      if(input.case==='paging'||input.case==='direct')return String(url).includes('cursor=25')?page([row(ids[1])]):page([row(ids[0])],25);
      return page([row(ids[0]),row(ids[1])]);
    }
    const id=String(url).split('/').at(-2);
    assert.ok(ids.includes(id),'never request an arbitrary job URL');
    return payload(id===ids[0]?compatible:incompatible);
  };
  await vm.runInNewContext(input.script,{document,fetch,console,AbortSignal,URLSearchParams,URL,location,history,setTimeout,clearTimeout},{timeout:2000});
  await tick();
  if(input.case==='controls'){
    assert.ok(byId('ap94-refresh'),'reload control must survive initial rendering');
    assert.ok(byId('ap94-job'),'completed job selector must exist');
    assert.ok(byId('ap94-next'),'bounded page navigation must exist');
    await byId('ap94-refresh').listeners.click();await tick();
    assert.ok(byId('ap94-refresh'),'reload control must survive explicit refresh too');
  }else if(input.case==='summary'){
    const cards=walk(root).filter(n=>n.className==='ap94-card');assert.equal(cards.length,2);
    for(let i=0;i<cards.length;i++){
      const data=i===0?compatible.runs.reference:compatible.runs.variant,shown=text(cards[i]);
      for(const field of ['net_points','cost_points','drawdown_points','trade_count'])assert.ok(shown.includes(String(data.metrics[field]).replace('.',',')),`missing validated metric ${field}`);
      assert.ok(shown.includes(data.period.validation_end.slice(0,10)),'validation period must be visible');
      assert.ok(shown.includes(data.name),'real producer identity must render as literal text');
      const monthTable=walk(cards[i]).filter(n=>n.tag==='table').find(n=>text(n).includes('Monat'));
      assert.ok(monthTable);assert.equal(monthTable.children.length,13,'all 12 stored months plus header');
      data.monthly.forEach((m,index)=>{const cells=monthTable.children[index+1].children.map(n=>n.textContent);assert.deepEqual(cells,[m.month,String(m.trade_count),m.net_points,m.modeled_cost_points]);});
    }
  }else if(input.case==='combined'){
    for(const kind of ['equity','drawdown']){
      const svg=walk(root).find(n=>n.tag==='svg'&&n.attributes['data-chart']===kind);
      assert.ok(svg,`shared ${kind} chart missing`);
      const all=[...compatible.runs.reference.curves[kind],...compatible.runs.variant.curves[kind]];
      const xmin=Math.min(...all.map(p=>Date.parse(p[0]))),xmax=Math.max(...all.map(p=>Date.parse(p[0])));
      const ymin=Math.min(0,...all.map(p=>Number(p[1]))),ymax=Math.max(0,...all.map(p=>Number(p[1])));
      assert.equal(Number(svg.attributes['data-y-min']),ymin);assert.equal(Number(svg.attributes['data-y-max']),ymax);
      for(const side of ['reference','variant']){
        const line=walk(svg).find(n=>n.tag==='polyline'&&n.attributes['data-series']===side);assert.ok(line);
        const expected=compatible.runs[side].curves[kind].flatMap(p=>[60+(Date.parse(p[0])-xmin)/(xmax-xmin||1)*560,178-(Number(p[1])-ymin)/(ymax-ymin||1)*160]);
        equalNumbers(line.attributes.points.trim().split(/[ ,]+/).map(Number),expected);
      }
    }
    assert.match(text(root),/Simulierte Punkte/);assert.match(text(root),/MSE/);
    assert.ok(walk(root).find(n=>n.tag==='svg'&&n.attributes['data-chart']==='loss'),'common loss chart missing');
  }else if(input.case==='direct'){
    const resultCalls=calls.filter(u=>u.endsWith('/result'));
    assert.deepEqual(resultCalls,['/control/api/v1/jobs/'+ids[1]+'/result'],'direct job must load even outside first list page');
    assert.ok(text(root).includes(ids[1]));assert.match(text(root),/nicht direkt vergleichbar/);
  }else if(input.case==='paging'){
    const next=byId('ap94-next');assert.ok(next&&!next.disabled,'second result page must be reachable');
    await next.listeners.click();await tick();
    assert.ok(calls.some(u=>u.includes('cursor=25')));assert.ok(text(root).includes(ids[1]));
    assert.match(text(root),/keine Rangfolge/);
  }else if(input.case==='missing'){
    const diff=compatible.comparison.condition_differences.find(r=>r.field==='new_condition');
    assert.ok(diff&&diff.left_missing===true&&diff.right===null,'actual producer must distinguish absent field from explicit null');
    const section=walk(root).find(n=>n.className==='ap94-diffs'&&text(n).includes('Bedingungen-Signatur-Diff'));
    const row=walk(section).find(n=>n.tag==='tr'&&n.children[0]?.textContent==='new_condition');
    assert.ok(row,'actual condition difference must render');
    assert.deepEqual(row.children.map(n=>n.textContent),['new_condition','Feld fehlt','null']);
  }else if(input.case==='race'){
    const refresh=byId('ap94-refresh');assert.ok(refresh,'permanent refresh required for race test');
    defer=true;
    const first=refresh.listeners.click(),second=refresh.listeners.click();await tick();
    assert.equal(pending.length,2);
    pending[1](page([row(ids[1])]));await second;await tick();
    pending[0](page([row(ids[0])]));await first;await tick();
    assert.ok(text(root).includes(ids[1]));assert.ok(!text(root).includes(ids[0]),'stale response must not overwrite newest selection');
  }else throw new Error('unknown case');
  process.stdout.write(JSON.stringify({case:input.case,passed:true}));
})().catch(error=>{console.error(error);process.exitCode=1;});
