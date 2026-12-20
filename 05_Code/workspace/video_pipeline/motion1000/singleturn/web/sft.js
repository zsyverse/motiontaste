"use strict";
(() => {
  const D = CORPUS;
  const $ = (id) => document.getElementById(id);
  const n = x => (x || 0).toLocaleString("en-US");
  const money = x => '¥' + (x / 1000000).toFixed(2);
  const percent = (x, y) => (x / y * 100).toFixed(1) + '%';
  const node = (tag, value, cls) => {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (value !== undefined) el.textContent = value;
    return el;
  };
  function link(text, url) {
    const l = node('a', text);
    l.href = url;
    return l;
  }
  const add = (id, ...els) => $(id).append(...els);
  const row = (values, tag="td") => {
    const el = node("tr");
    for (const x of values) el.append(node(tag,x));
    return el;
  };
  const root = D.folder + "/";
  const counts = D.split.train, qa = D.single.train, agent = D.agent.train;
  const quick = D.stats.rows_by_max_cot || {};
  const valid = D.split.validation;
  for (const [id,name] of Object.entries({guide:"README.md",stats:"statistics.json",hash:"SHA256SUMS",checks:"verified.json"})) $(id).href=root+name;
  if (D.archive_sha) {
    $("size").append(`训练包 ${(D.archive_size/1048576).toFixed(1)} MiB　·　`,link("ZIP 校验值","release.zip.sha256"));
  } else {
    $("download").remove();
    $("trial").remove();
    $("size").textContent = "阶段快照 · 正在扩充数据";
  }

  function feature(index) {
    const [part,tid,label,caption,src,poster,mode,seconds] = D.examples[index];
    const video = $("featured");
    video.pause();
    video.poster = poster;
    video.src = src;
    video.load();
    $("feature-label").textContent=`${label}　·　${D.labels[mode]}　·　${seconds} 秒`;
    $("feature-src").href = `results/${part}/${tid}/src/Segment_1.tsx`;
    $("description").textContent=caption;
    Array.from($("picker").children).forEach((el,j)=>el.setAttribute("aria-pressed",String(j===index)));
  }
  D.examples.forEach((entry,i)=>{
    const b = node("button",entry[2]);
    b.addEventListener("click",()=>feature(i));
    add("picker",b);
  });
  feature(0);
  for (const [label,value,hint] of [
    ["完整训练轨迹",agent.rows,`${n(agent.supervised)} 个受监督回合`],
    ["单轮训练样本",qa.rows,`覆盖 ${n(qa.videos)} 个视频需求`],
    ["含纠错的训练视频",D.agent.repair.rows,`${n(D.agent.repair.supervised)} 个成功修复动作`],
    ["独立验证视频",valid.subjects,`另取 ${n(D.single.validation.rows)} 道单轮题`]
  ]) {
    const div=node('div',undefined,'metric');
    div.append(node("span",label),node("b",n(value)),node("small",hint));
    add("metrics",div);
  }
  $("overlap").textContent=`共 ${n(counts.subjects+valid.subjects)} 个不同的视频需求。单轮题和纠错前缀与完整轨迹有重叠。标有「单轮独立成片」的卡片显示单轮代码的实际渲染，其余卡片播放同题轨迹成片。`;

  let page=0, filtered=[], size=6;
  const controls = ["stream","split","cap","licence","paired","search"].map($);
  function render() {
    const maxPage = Math.max(1,Math.ceil(filtered.length/size));
    page=Math.max(0,Math.min(page,maxPage-1));
    $("prev").disabled=page===0;
    $("next").disabled=page+1>=maxPage;
    $("page").textContent=`第 ${page+1} / ${maxPage} 页`;
    const records=$("list"), mode=$("stream").value;
    records.querySelectorAll("video").forEach(v=>{v.pause();v.removeAttribute("src");v.load();});
    records.replaceChildren();
    if (!filtered.length) records.append(node("p","没有符合条件的记录。可调整筛选条件，或重置后重新查找。","empty"));
    for(const record of filtered.slice(page*size,page*size+size)){
      const [key,ordinal,,brief,licence,,frames,,modes,,movie,pic,extra]=record;
      const [line,len,targets,cot,top] = modes[mode];
      const box=node("article",undefined,"sample");
      const v=node("video");
      v.controls=true; v.muted=true; v.playsInline=true;
      v.setAttribute("aria-label","视频 "+key);
      const single=extra[mode];
      v.preload=single||pic?"none":"metadata";
      if(single) v.poster=`assets/posters/${key}-${mode}.jpg`;
      else if(pic) v.poster=root+"agent/images/"+pic;
      v.src=single||movie;
      v.addEventListener("play",()=>document.querySelectorAll("video").forEach(x=>{if(x!==v)x.pause()}));
      const content=node("div",undefined,"content"), head=node("div",undefined,"bar"), foot=node("div",undefined,"bar");
      head.append(node("code","#"+ordinal+" · "+key),node("small",`${frames/30}s · ${licence}`));
      const txt=node("p",brief); txt.title=brief;
      const total=node("small",`第 ${n(line)} 行　上下文 ${n(len)} · 监督 ${n(targets)} · 推理 ${n(cot)}`);
      total.title=`最长受监督回合的推理长度为 ${n(top)}`;
      const details=link("轨迹与源码 ↗",`cases/${key}.html`);
      details.target="_blank"; details.rel="noopener";
      foot.append(node("small",single?"单轮独立成片":mode==="agent"?"轨迹成片":"同题轨迹成片"),details);
      content.append(head,txt,total,foot);
      box.append(v,content); records.append(box);
    }
  }
  function filter() {
    const m=$("stream").value, licence=$("licence").value;
    const text=$("search").value.toLocaleLowerCase().trim(), cap=Number($("cap").value);
    const pairOK=["plan","scene"].includes(m);
    $("paired").disabled=!pairOK;
    if (!pairOK) $("paired").checked=false;
    if(m==="repair"||m==="direct") $("split").value="train";
    $("split").disabled=m==="repair"||m==="direct";
    const part=$("split").value, paired=$("paired").checked;
    filtered = D.rows.filter(([id,i,group,words,lic,match,,lang,modes])=>{
      if(group!==part||!modes[m]||licence&&lic!==licence) return false;
      if(cap && modes[m][4]>cap) return false;
      if(paired && (!match || cap && Math.max(modes.scene[4],modes.plan[4])>cap))return false;
      if(!text)return true;
      if(/^#?\d+$/.test(text))return String(i)===text.replace("#","");
      return (id+" "+lang+" "+words).toLocaleLowerCase().includes(text);
    });
    const labels=filtered.reduce((s,r)=>s+r[8][m][2],0);
    $("count").textContent=`${n(filtered.length)} 条 · ${n(labels)} 个监督 token`;
    const cmd=["python3 -B runtime/reader.py ."];
    if(m==="agent"||m==="repair")cmd.push("agent");
    else cmd.push("single --mode "+m);
    if (m==="repair") cmd.push("--split repair");
    if(part==="validation")cmd.push("--split validation");
    if(cap)cmd.push("--max-cot "+cap);
    if(licence)cmd.push("--licence "+licence);
    if(paired)cmd.push("--paired");
    $("example").textContent=cmd.join(" ");
    $("copy").disabled=!filtered.length;
    $("cmd-note").textContent= (text?"关键词只筛选网页展示，命令按其他选项读取。":"在训练包目录中执行，可再加 --tensor 实测张量。")+
      (part==="validation"?"验证集仅作评测，正式比较请保留全部留出题。":"筛选时保留整条样本，不截断推理。");
    page=0;render();
  }
  controls.forEach(el=>el.addEventListener(el.type==="search"?"input":"change",filter));
  $("prev").onclick=()=>{page--;render();$("explore").scrollIntoView()};
  $("next").onclick=()=>{page++;render();$("explore").scrollIntoView()};
  $("clear").onclick=()=>{
    for(const el of controls) {
      if(el.tagName==="SELECT")el.selectedIndex=0;
      else if(el.type==="checkbox")el.checked=false;
      else el.value="";
    }
    filter();
  };
  $("copy").onclick=async()=>{
    try{
      await navigator.clipboard.writeText($("example").textContent);
      $("copy").textContent="已复制";
    } catch{
      const r=document.createRange();r.selectNodeContents($("example"));
      const sel=window.getSelection();sel.removeAllRanges();sel.addRange(r);
      $("copy").textContent="已选中";
    }
    setTimeout(()=>$("copy").textContent="复制",1800);
  };
  filter();

  for(const [title,k,words] of [
    ["单轮 SFT","single/train",`一条需求对应一次完整写入。${n(qa.modes.plan)} 条写计划，${n(qa.modes.scene)} 条按计划写两个 TSX 文件，${n(qa.modes.direct)} 条直接写齐计划和代码。`],
    ["Agent SFT","agent/train",`每行是一条连续轨迹。保留 ${n(agent.images)} 次观察图引用。工具返回和无法监督的回合都在上下文里，只有带推理的有效动作参与损失。`],
    ["教师纠错","agent/repair",`只保留到最后一次合格修复的对话前缀。训练标签仅覆盖看到错误之后做出的正确修改。后续针对学生纠错，仍需收集学生实际失败的现场。`]
  ]) {
    const b=node("article",undefined,"panel");
    b.append(node("div",k+".jsonl","kicker"),node("h3",title),node("p",words));
    const l=link("保存 JSONL ↓",root+k+".jsonl");l.download="";
    b.append(l);add("streams",b);
  }
  for(const [key,label] of [["single/train/plan","规划"],["single/train/scene","场景"],["single/train/direct","一次写齐"],["single/train","全部单轮"],["agent/train","完整轨迹"],["agent/repair","纠错前缀"]]){
    const s=D.stats.streams[key],t=s.supervised_turn_cot;
    add("lengths",row([label,n(s.length.n),n(t.p50),n(t.p95),n(s.targets.total),percent(t.total,s.targets.total),n(s.length.max)]));
  }
  const caps=[512,1024,2048,4096,8192,0];
  function budget(cap){
    $("bars").replaceChildren();
    Array.from($("choices").children).forEach((el,i)=>el.setAttribute("aria-pressed",String(caps[i]===cap)));
    for(const [key,label,all] of [["single/train","单轮样本",qa.rows],["agent/train","完整轨迹",agent.rows],["pairs","相同计划配对",counts.matched_plans]]){
      const kept=!cap?all:key==="pairs"?D.stats.paired_train_by_max_cot[cap]:quick[key][cap];
      const b=node("div"),legend=node("div",undefined,"bar"),p=node("progress");
      p.max=all;p.value=kept;p.setAttribute("aria-label",label);
      legend.append(node("span",label),node("b",`${n(kept)} / ${n(all)} · ${percent(kept,all)}`));
      b.append(legend,p);add("bars",b);
    }
    $("pairInfo").textContent=`配对要求规划目标与场景输入计划的摘要一致，且两侧同时符合长度限制。另有 ${n(counts.independent_plans)} 对使用不同计划，应独立训练。`;
  }
  if(!D.stats.paired_train_by_max_cot){
    D.stats.paired_train_by_max_cot={};quick['single/train']={};quick['agent/train']={};
    for(const cap of caps){
      const train=D.rows.filter(x=>x[2]==="train");
      D.stats.paired_train_by_max_cot[cap]=train.filter(x=>x[5]&&Math.max(x[8].plan[4],x[8].scene[4])<=cap).length;
      quick['agent/train'][cap]=train.filter(x=>x[8].agent[4]<=cap).length;
      quick['single/train'][cap]=train.reduce((s,r)=>s+["plan","scene","direct"].filter(k=>r[8][k]&&r[8][k][4]<=cap).length,0);
    }
  }
  caps.forEach(cap=>{const b=node("button",cap?n(cap):"不限");b.onclick=()=>budget(cap);add("choices",b)});
  budget(2048);

  add("quality-copy",node("p",`已经核对 ${n(counts.frames)} 帧训练成片，Qwen 处理器展开文本和图像后，最长训练轨迹为 ${n(D.checks["agent/train"].peak)} 个 token，低于 49,152 的上下文上限。`),
    node("p",`可播放并不保证语义准确。文字、物体运动和时间关系仅抽检。验证集共 ${valid.subjects} 个英文需求，单轮验证不含一次写齐任务。`),
    node("p",`训练来源标记为 open 的有 ${n(counts.licence_class.open)} 支，nc 有 ${n(counts.licence_class.nc)} 支，gpl 有 ${n(counts.licence_class.gpl)} 支。用 --licence open 可单独读取 open 部分。`),
    link("来源与视频索引",root+"subjects.jsonl"));
  if (D.coverage){
    const {inventory:v,supplements:s}=D.coverage;
    add("inventory",node("p",`完整训练轨迹中，${n(v.origin.train.sft_8k)} 条来自原 SFT 题库，${n(v.origin.train.reserve_pool)} 条来自此前已入库的储备题。另有 ${n(valid.subjects)} 条用于验证。`),
      node("p",`原始 8,000 道题包括 7,080 道文字生成视频、420 道图生视频和 500 道视频转代码。当前流程覆盖 4–15 秒、30 fps 的无外部素材文字任务，另做来源和题材筛选。`),
      link("逐题查看原始 8,000 题的状态","quality/inventory.jsonl"));
    const wrap=node("div",undefined,"scroll"),table=node("table"),head=node('thead'),body=node('tbody');
    head.append(row(["新增请求","调用","结构合格","通过检查","入库"],"th"));
    for(const m of ['plan','scene','direct']){
      const x=s.stages[m];body.append(row([D.labels[m],n(x.calls),n(x.candidates),n(x.technical),n(x.retained)]));
    }
    table.append(head,body);wrap.append(table);
    add("intake",wrap,node("p",`只统计单轮补写调用。计划只做结构与规划检查，场景和完整写入还要渲染并解码。对补写成片复看 ${n(s.visual.keep+s.visual.remove)} 个版本，剔除 ${n(s.visual.remove)} 个已知问题版本。`),link("核对筛选与退回原因","quality/coverage.json"));
    const b=D.bill, stamp=new Date(b.balance_at).toLocaleString("zh-CN",{timeZone:"Asia/Shanghai",hour12:false});
    add("billing",node("strong",money(b.balance_change),"bill"),
      node("p",`本次账户余额从 ${money(b.initial)} 变为 ${money(b.remaining)}。最终读取时间为北京时间 ${stamp}。`),
      node("p",`期间记录 ${n(b.period.requests)} 次 API 请求，包括未入库的尝试。用量回执中输出 ${n(b.period.output_tokens)} 个 DeepSeek token。与上方 Qwen 训练 token 的分词口径不同。`),
      node("p",`有 ${n(b.period.uncertain)} 次请求缺少明确用量，按上限保留预算。账户变动与本地估算分列，不重复扣减。`),
      link("账单汇总","billing/summary.json"),document.createTextNode("　"),link("官方价格 ↗",b.tariff_url),document.createTextNode("　"),link("余额接口 ↗",b.balance_url));
  }else{
    for(const id of ["inventory","intake","billing"])add(id,node("p","正在生成和对账，最终统计随完整训练包发布。"));
  }
})();
