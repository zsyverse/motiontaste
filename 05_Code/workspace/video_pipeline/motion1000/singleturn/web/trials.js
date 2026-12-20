"use strict";
(() => {
  const D=TRIALS;
  const labels={mixed:"规划＋代码",code:"仅代码",direct:"直接写齐",base:"基座",agent:"旧 Agent",teacher:"教师重放"};
  const groups={brief:"从需求开始",given:"给定计划"};
  const names={brief:["mixed","code","direct"],given:["base","agent","mixed","code","teacher"]};
  const $=id=>document.getElementById(id);
  const n=x=>x.toLocaleString("en-US");
  const el=(tag,text,cls)=>{
    const o=document.createElement(tag);
    if(text!==undefined)o.textContent=text;
    if(cls)o.className=cls;
    return o;
  };
  const set=(id,text)=>$(id).textContent=text;
  const toggle=(id,items,selected,choose)=>{
    const frag=document.createDocumentFragment();
    for(const [key,label] of items){
      const b=el("button",label);
      b.setAttribute("aria-pressed",String(key===selected));
      b.addEventListener("click",()=>choose(key));
      frag.append(b);
    }
    $(id).replaceChildren(frag);
  };
  const verdict={accept:"通过",length:"达上限",failed:"执行失败",reject:"未通过",review:"需复核",parse_error:"解析失败",
    missing_plan:"缺计划",invalid_plan:"计划无效",plan_length:"计划超长",plan_parse_error:"计划解析失败",
    gate_reject:"终检拒绝",gate_review:"终检复核",empty:"空输出",no_thinking:"缺推理",missing_thought:"缺推理"};
  function status(r){
    if(r.error)return r.error;
    return verdict[r.verdict] || r.verdict;
  }
  function describe(r){
    if(r.error)return "TypeScript 检查未通过，未得到可验收的成片。";
    if(r.verdict==="length")return r.cot===null?"触及输出上限，未检测到完整的推理结束标记。":"推理结束后，写入动作没有在预算内完整结束。";
    if(r.verdict==="parse_error")return "无法解析成要求的工具调用。";
    if(r.verdict==="review")return "预览触发复核条件，未计为技术通过。";
    if(r.verdict==="reject")return "预览质量检查没有通过。";
    return "当前回答没有通过完整的技术验收。";
  }
  function video(item,title){
    const v=el("video");
    v.muted=true;v.playsInline=true;v.controls=true;v.preload="none";
    v.setAttribute("aria-label",title);
    v.poster=item.poster;v.src=item.src;
    return v;
  }
  function jump(row,model,scroll=false){
    const g=row.group, r=row.results[model];
    const choices=names[g].filter(k=>k!=="teacher" && row.results[k]);
    document.querySelectorAll("video").forEach(v=>{v.pause();v.removeAttribute("src");v.load()});
    toggle("groups",Object.entries(groups),g,k=>{
      const c=D.cases.find(x=>x.group===k);
      jump(c,c.results[model]?model:(k==="given"?"mixed":"code"));
    });
    toggle("policies",choices.map(k=>[k,labels[k]]),model,k=>jump(row,k));
    toggle("topics",D.cases.filter(x=>x.group===g).map(x=>[x.i,x.title]),row.i,i=>jump(D.cases.find(t=>t.i===i),model));
    set("question","#"+row.i+"　"+row.title+"　·　"+row.task+"　·　展开原始需求");
    set("brief",row.brief);
    set("leftLabel",labels[model]+" · "+row.title);
    set("leftScore",status(r)+"　/　"+(row.frames/30)+" 秒");
    $("leftScore").className=r.accepted?"good":"bad";
    $("student").replaceChildren();
    if(r.movie){
      $("student").append(video(r.movie,"学生成片 "+row.title));
    }else{
      const box=el("div",undefined,"blank");
      box.append(el("b",status(r)),el("span",describe(r)));
      $("student").append(box);
    }
    let token=[];
    if(r.plan_tokens)token.push("规划 "+n(r.plan_tokens));
    if(r.output)token.push("回答 "+n(r.output));
    if(r.cot!==null)token.push("其中推理 "+n(r.cot));
    set("studentNote",(r.note?r.note+" ":"")+(token.length?token.join(" · ")+" token。":""));
    set("referenceLabel",g==="given"?"固定计划 · 教师重放":"原始完整轨迹");
    set("referenceNote",g==="given"?"使用同一份教师计划，右侧重放验证集中对应的教师写入。":"右侧为同题多轮教师轨迹的成片预览，允许修改，仅供观察画面差距。");
    $("teacher").replaceChildren(video(row.reference,"教师成片 "+row.title));
    $("sources").replaceChildren();
    if(r.folder){
      for(const [f,t] of [["video_plan.json","计划"],["src/Shared.tsx","共享代码"],["src/Segment_1.tsx","场景代码"],["out/final.mp4","MP4"]]){
        const a=el("a",t+" ↓");a.href=r.folder+f;a.download="";$("sources").append(a);
      }
    }
    set("play",r.movie?"同时播放":"播放参考");
    set("play-status","");
    if(scroll)$("clips").scrollIntoView();
  }
  const films=()=>Array.from(document.querySelectorAll("video"));
  $("play").onclick=async()=>{
    const a=films();
    try{
      a.forEach(v=>{v.currentTime=0});
      await Promise.all(a.map(v=>v.play()));
    }catch{
      if(a.every(v=>v.isConnected))set("play-status","请用各视频的原生播放按钮开始播放。");
    }
  };
  $("stop").onclick=()=>films().forEach(v=>v.pause());
  $("rewind").onclick=()=>films().forEach(v=>{v.pause();v.currentTime=0});
  const open=D.cases.find(x=>x.i===501);
  jump(open,"code");
  set("stage",D.partial?"进行中":"已核验");
  if(D.partial)$("raw").href="progress.json";
  const direct=D.runs["direct-brief"];
  set("finding","复用同一份模型计划，代码组有 2/4 条通过，混合组为 0/4。"+
    (direct?"直接写齐通过 "+direct.accepted+"/4。":"直接写齐组正在测试。")+"已通过的咖啡店片头和小屋仍有构图或细节问题。");
  for(const [g,order] of Object.entries(names)){
    const subset=D.cases.filter(x=>x.group===g);
    const table=el("table"),head=el("thead"),h=el("tr"),body=el("tbody");
    for(const t of ["模型",...subset.map(x=>x.title),"通过"])h.append(el("th",t));
    head.append(h);table.append(head,body);
    for(const key of order){
      const s=D.runs[key+"-"+g];
      if(!s)continue;
      const tr=el("tr");
      tr.append(el("td",labels[key]));
      for(const sample of subset){
        const r=sample.results[key],td=el("td");
        const b=el("button",status(r),r.accepted?"good":"bad");
        b.setAttribute("aria-label",labels[key]+" "+sample.title+" "+status(r));
        b.onclick=()=>jump(sample,key==="teacher"?"mixed":key,true);
        td.append(b);tr.append(td);
      }
      tr.append(el("td",s.accepted+" / "+s.attempted));body.append(tr);
    }
    $(g+"-results").append(table);
  }
  const matched=Object.values(D.parity).reduce((s,r)=>s+r.questions,0);
  set("parity","平台复核　同一批混合组回答和教师回放在 Lovelace 与 JS2 各执行一次。"+matched+" 个案例的判定与验收帧数逐一一致。这里没有重复计算第二次执行。");
  function tableRow(id,items){
    const tr=el("tr");
    items.forEach(x=>tr.append(el("td",x)));
    $(id).append(tr);
  }
  for(const [k,s] of Object.entries(D.validation)){
    tableRow("scores",[labels[k],...[s.plan.nll,s.scene.nll,s.all.cot_nll,s.all.post_cot_nll,s.all.nll].map(x=>x.toFixed(4))]);
  }
  const pretty=x=>(x>0?"+":"")+x.toFixed(4);
  function ranges(ref){
    toggle("reference",[["agent","比旧 Agent"],["base","比基座"]],ref,ranges);
    const target=$("differences");target.replaceChildren();
    const entries=Object.entries(D.paired).map(([k,p])=>[k,p[ref]]);
    const lo=Math.min(0,...entries.map(([,v])=>v.lower));
    const hi=Math.max(0,...entries.map(([,v])=>v.upper));
    const pos=x=>12+(x-lo)/(hi-lo)*476;
    const ns="http://www.w3.org/2000/svg";
    const svg=(type,attrs)=>{
      const x=document.createElementNS(ns,type);
      for(const [name,value] of Object.entries(attrs))x.setAttribute(name,value);
      return x;
    };
    for(const [k,p] of entries){
      const r=el("div",undefined,"range");
      const line=svg("svg",{viewBox:"0 0 500 39",preserveAspectRatio:"none","aria-hidden":"true"});
      const color=p.lower<=0&&p.upper>=0?"#b04a24":"#076655";
      line.append(svg("path",{d:"M12 19.5H488",stroke:"#dce5df","stroke-width":2}),
        svg("path",{d:"M"+pos(0)+" 0V39",stroke:"#7a8a89","stroke-dasharray":"4 3"}),
        svg("path",{d:"M"+pos(p.lower)+" 19.5H"+pos(p.upper),stroke:color,"stroke-width":4,"stroke-linecap":"round"}),
        svg("circle",{cx:pos(p.change),cy:19.5,r:7,fill:color,stroke:"white","stroke-width":2}));
      r.append(el("b",labels[k]+"　"+pretty(p.change)),line,el("code","["+pretty(p.lower)+", "+pretty(p.upper)+"]"));
      target.append(r);
    }
    const p=D.paired.mixed[ref];
    set("inference","混合组相对"+labels[ref]+"的总体差为 "+pretty(p.change)+"。在 "+p.subjects+" 个视频中，有 "+p.lower_loss+" 个视频的损失更低。");
  }
  ranges("agent");
  for(const [k,x] of Object.entries(D.training)){
    tableRow("training-rows",[labels[k],n(x.videos),n(x.rows),n(x.targets),n(x.cot)+" · "+(100*x.cot/x.targets).toFixed(1)+"%",n(x.updates),(x.seconds/60).toFixed(1)+" 分"]);
  }
})();
