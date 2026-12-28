"""Generate a self-contained HTML case viewer from the archived validation predictions."""

import base64
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "outputs_v2" / "b_diagnosis"
ids = ["1054", "1496", "998", "1026"]
ann = {
    "1054": (
        "错选了相邻的罐子",
        "取右边的可乐罐",
        "粗框落在蓝色饮料罐附近，原裁剪完全漏掉了右边的红色可乐罐。局部图从 128 增加到 192 个 token 后，仍然看不到目标。",
    ),
    "1496": (
        "目标被裁掉一半以上",
        "取薄荷糖罐",
        "裁剪框的右边缘穿过糖罐。模型找到了画面中的一部分糖罐，但预测只能落在局部范围之内。",
    ),
    "998": (
        "裁剪纠正了实例选择",
        "取右边的黄色螺丝刀",
        "全图预测偏向左侧的螺丝刀。局部图仍然包含右边的螺丝刀，模型在第二次观察时选对了目标。",
    ),
    "1026": (
        "目标完整，边界仍有偏差",
        "取白色温度计",
        "真值框完整地落在原裁剪区域内，局部预测框却偏小。比较 128 与 192 个局部 token 时的预测边界。",
    ),
}
inputs = json.loads((HERE / "inputs.json").read_text())
methods = {
    "local128": "原始裁剪",
    "full192": "直接看全图",
    "repair128": "最小平移¹",
    "center128": "移至真值中心¹",
    "local192": "提高局部分辨率",
    "dual64": "局部＋全图",
    "high64": "提高粗定位预算",
}
data = []
for sid in ids:
    row = inputs[sid]
    f = HERE / "examples" / f"{sid}.png"
    if not f.exists():
        f = HERE.parents[1] / "data" / "roborefit" / "images" / "test" / f"{sid}.png"
    raw = f.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row["hash"]
    item = {
        "sid": sid,
        "info": ann[sid],
        "request": row["request"],
        "image": "data:image/png;base64," + base64.b64encode(raw).decode(),
        "gt": row["gt"],
        "coarse": row["coarse"],
        "methods": {},
    }
    for method in methods:
        path = HERE / "runs" / f"{method}.jsonl"
        if not path.exists():
            continue
        run = {r["sample_id"]: r for r in map(json.loads, path.read_text().splitlines())}
        if sid in run:
            v = run[sid]
            item["methods"][method] = {
                k: v[k]
                for k in ["crop", "prediction", "tokens", "stage1_tokens", "stage2_tokens", "iou"]
            }
        if method == "high64":
            second = {
                r["sample_id"]: r
                for r in map(
                    json.loads, (HERE / "runs" / "coarse128.jsonl").read_text().splitlines()
                )
            }
            if sid in second:
                item["high"] = second[sid]["prediction"]
    data.append(item)

page = """<!doctype html>
<html lang=zh-CN><head><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>CropREC · 四个定位案例</title>
<style>
*{box-sizing:border-box}body{font:16px/1.6 -apple-system,BlinkMacSystemFont,"PingFang SC",system-ui,sans-serif;margin:0;color:#132d43;background:#f5f7f9}
main{max-width:1100px;margin:auto;padding:32px 28px 26px}h1{font-size:clamp(25px,3vw,34px);letter-spacing:-.5px;line-height:1.3;margin:10px 0}header{color:#0b756d;font-size:13px;font-weight:700;letter-spacing:.9px}p{margin:8px 0}.desc{color:#496078;margin:8px 0 20px}
nav{display:flex;flex-wrap:wrap;gap:6px;margin:16px 0}button{background:white;border:1px solid #d8e0e4;border-radius:7px;padding:8px 14px;font:inherit;font-size:14px;color:#203e55;cursor:pointer;text-align:left}button:hover{border-color:#025d66}button[aria-pressed=true]{background:#103e53;color:white;border-color:#103e53}
section{display:grid;grid-template-columns:minmax(0,1.85fr) minmax(270px,1fr);gap:24px;align-items:start}figure{margin:0}
#stage{position:relative;background:#172a39;border-radius:12px;overflow:hidden;aspect-ratio:4/3}img,svg{display:block;width:100%;height:100%;position:absolute;inset:0}
#legend{display:flex;flex-wrap:wrap;gap:9px 16px;background:#152d40;padding:9px 13px;margin-top:6px;border-radius:8px;color:#fff;font-size:13px}
label{display:flex;gap:5px;align-items:center;cursor:pointer}label input{margin:0;accent-color:#159e99}
h2{font-size:21px;margin:0 0 2px}aside{padding:2px 0}#req{font-size:14px;color:#536a7d;min-height:43px}#note{font-size:15px;min-height:70px}
#options{display:grid;gap:5px;margin-top:14px}#options button{display:flex;justify-content:space-between;align-items:center;font-variant-numeric:tabular-nums;padding:6px 12px}strong{font-weight:650}
#info{font-size:13px;color:#456277;font-variant-numeric:tabular-nums}footer{color:#516a7b;font-size:13px;margin-top:20px;border-top:1px solid #d7e0e5;padding-top:12px}
@media(max-width:800px){section{grid-template-columns:1fr;gap:12px}main{padding:20px 16px}#note,#req{min-height:0}nav button{flex:1 0 45%;padding:7px}#legend{gap:8px;font-size:12px}}
</style></head>
<body><main><header>CROPREC　/　ROBOREFIT　·　验证集</header>
<h1>裁剪在哪一步改变了答案？</h1>
<p class="desc">切换案例和方法，在原图上比较框的位置。IoU 越接近 1，预测框与真值框越吻合。</p>
<nav id="cases"></nav><section>
<figure><div id="stage"><img id="photo" alt="验证集原始场景"><svg id="overlay" viewBox="0 0 640 480" aria-label="预测和真值边界框"></svg></div>
<div id="legend"></div><p id="info"></p>
</figure>
<aside><h2 id="request"></h2><div id="req"></div><p id="note"></p>
<div id="options"></div></aside></section>
<footer>¹ 两种平移使用真值信息，只用于诊断。最小平移保留裁剪宽高，在尽量覆盖真值框的前提下尽量少移动。提高局部分辨率使用 256 个视觉 token 的总上限，其余方法均为 192。原图来自 RoboRefIt，四例为人工选取的定性示例，不能代替整体准确率。复选框可隐藏重叠的标注。</footer>
</main>
<script>
const cases=DATASET, names=LABELS, el=id=>document.getElementById(id)
let index=0,mode='local128'
const layers={coarse:['初始粗框','#fee06b','6 4'],crop:['裁剪范围','#5dcbff','11 4'],gt:['目标真值','#50f9ae',''],prediction:['最终预测','#ff7a87','']}
for(const [key,[name,color,dash]] of Object.entries(layers)){
 const label=document.createElement('label')
 label.innerHTML='<input type="checkbox" checked id="cb'+key+'"><span style="border-top:3px '+(dash?'dashed':'solid')+' '+color+';width:17px"></span>'+name
 el('legend').append(label);el('cb'+key).onchange=draw
}
function button(text,selected,action){
 const btn=document.createElement('button');btn.setAttribute('aria-pressed',String(selected));btn.innerHTML=text;btn.onclick=action;return btn
}
function draw(){
 const a=cases[index], v=a.methods[mode], full=mode==='full192'
 const boxes={coarse:full?null:mode==='high64'?a.high:a.coarse,crop:full?null:v.crop,gt:a.gt,prediction:v.prediction}
 const svg=el('overlay');svg.replaceChildren()
 for(const [key,[name,c,d]] of Object.entries(layers)){
  const rect=boxes[key],cb=el('cb'+key);cb.disabled=!rect;cb.parentElement.style.opacity=rect?1:.4
  if(!rect||!cb.checked)continue
  const [x,y,u,w]=rect
  for (const [color,width] of [['#14212fba',4.4],[c,2.45]]){
   const r=document.createElementNS('http://www.w3.org/2000/svg','rect')
   for(const [k,val] of Object.entries({x,y,width:u-x,height:w-y,stroke:color,fill:'none','stroke-width':width,'stroke-dasharray':d||'none'}))r.setAttribute(k,val)
   svg.append(r)
  }
 }
 el('info').textContent='样本 '+a.sid+'　·　实际视觉 token　'+(full?'':v.stage1_tokens+' + ')+v.stage2_tokens.join(' + ')+(full?'':' = '+v.tokens)
}
function show(){
 const a=cases[index]
 if(!a.methods[mode])mode='local128'
 el('cases').replaceChildren(...cases.map((val,i)=>button((i+1)+'　'+val.info[0],i===index,()=>{index=i;show()})))
 el('request').textContent=a.info[1];el('req').textContent=a.request;el('note').textContent=a.info[2]
 if(el('photo').getAttribute('src')!==a.image)el('photo').src=a.image
 el('options').replaceChildren(...Object.entries(a.methods).map(([key,v])=>button('<span>'+names[key]+'</span><strong>IoU '+v.iou.toFixed(3)+'</strong>',key===mode,()=>{mode=key;show()})))
 draw()
}
show()
</script></body></html>"""
(HERE / "cases.html").write_text(
    page.replace("DATASET", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")).replace(
        "LABELS", json.dumps(methods, ensure_ascii=False)
    )
)
