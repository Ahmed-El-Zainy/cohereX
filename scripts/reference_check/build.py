"""Build the page for correcting the 3-minute sample transcript by ear.

Run: python scripts/reference_check/build.py [output.html]
By default writes out/reference-check/index.html (ignored by git). The draft in
model_outputs.json comes from the models and has NOT been checked by a person,
so do not score against it. Use the transcript downloaded from the page.
"""
import base64
import difflib
import html
import json
import pathlib
import re
import sys
import unicodedata

here = pathlib.Path(__file__).resolve().parent
root = here.parent.parent
data = json.loads((here / "model_outputs.json").read_text(encoding="utf-8"))
draft, C, V, N = (data[k] for k in ("draft", "current", "v2", "nano"))
def key(w):
    w = re.sub("[\u064b-\u065f\u0640]", "", unicodedata.normalize("NFKC", w).lower())
    w = re.sub("[أإآ]", "ا", w).replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"[^\w]", "", w)
def marked(t, d):
    a, b = d.split(), t.split(); out = []
    for op, _, _, j1, j2 in difflib.SequenceMatcher(None, [key(x) for x in a], [key(x) for x in b], autojunk=False).get_opcodes():
        if j1 == j2: continue
        s = html.escape(" ".join(b[j1:j2])); out.append(s if op == "equal" else f"<mark>{s}</mark>")
    return " ".join(out)
cards = ""
for i, d in enumerate(draft):
    f = lambda s: f"{s//60}:{s%60:02d}"
    alts = "".join(f'<p dir="rtl" lang="ar"><b>{n}</b> {marked(t[i], d)}</p>' for n, t in (("A", N), ("B", C), ("C", V)))
    cards += f'''<section><header><h2>{f(i*30)} – {f(i*30+30)}</h2><button data-play="{i}">Play</button><button data-back>Back 3 s</button>
<label><input type="checkbox" data-ok="{i}"> Checked by ear</label></header>
<textarea dir="rtl" lang="ar" rows="5" data-i="{i}" aria-label="Transcript {f(i*30)}">{html.escape(d)}</textarea>
<details open><summary>What each model heard (differences from the draft are marked)</summary>{alts}</details></section>'''
audio = base64.b64encode((root / "samples/saudi_business_03min.mp3").read_bytes()).decode()
page = '''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Check the 3-minute transcript</title><style>
:root{color-scheme:light dark}body{font:16px/1.5 system-ui,sans-serif;max-width:860px;margin:0 auto;padding:24px 16px 110px;background:Canvas;color:CanvasText}
section{border-top:1px solid #8886;padding:20px 0}header{display:flex;gap:10px;align-items:center;flex-wrap:wrap}h2{font-size:18px;margin:0 auto 0 0}
button{font:inherit;padding:6px 14px;cursor:pointer}textarea{box-sizing:border-box;width:100%;font:20px/1.8 system-ui,sans-serif;padding:12px;margin:12px 0;resize:vertical}
details p{font-size:17px;line-height:1.8;margin:8px 0}mark{background:#ffd54a;color:#111;padding:0 3px}footer{position:fixed;inset:auto 0 0;background:Canvas;border-top:1px solid #8886;padding:12px 16px;display:flex;gap:12px;align-items:center;justify-content:center;flex-wrap:wrap}
</style></head><body><h1>Check the 3-minute transcript</h1><p>Play each part and correct the text until it matches what you hear, then tick it. The draft comes from the models, so it can be wrong even where they all agree.</p>
<ul><li>Write what was said, including repeated words.</li><li>Write English words in English letters.</li><li>Spelling of hamza, ة/ه and punctuation doesn't matter.</li><li>A word cut between two parts: write it once.</li></ul>
<audio id="a" preload="auto" src="data:audio/mpeg;base64,AUDIO"></audio>CARDS
<footer><span id="n"></span><button id="save" disabled>Download transcript</button></footer><script>
const a=document.getElementById('a'),T=[...document.querySelectorAll('textarea')],K=[...document.querySelectorAll('[data-ok]')],P=[...document.querySelectorAll('[data-play]')];let end=0,cur=-1;
const S='nassakh-ref3';try{const s=JSON.parse(localStorage.getItem(S));if(s){T.forEach((t,i)=>t.value=s.t[i]);K.forEach((k,i)=>k.checked=s.k[i])}}catch(e){}
function up(){const n=K.filter(k=>k.checked).length;document.getElementById('n').textContent=n+' of 6 checked';document.getElementById('save').disabled=n<6;try{localStorage.setItem(S,JSON.stringify({t:T.map(t=>t.value),k:K.map(k=>k.checked)}))}catch(e){}}
T.forEach((t,i)=>t.oninput=()=>{K[i].checked=false;up()});K.forEach(k=>k.onchange=up);up();
P.forEach((b,i)=>b.onclick=()=>{if(cur===i&&!a.paused){a.pause();return}if(cur!==i||a.currentTime>=end-.1){a.currentTime=Math.max(0,i*30-1);end=i*30+31}cur=i;a.play()});
document.querySelectorAll('[data-back]').forEach(b=>b.onclick=()=>{a.currentTime=Math.max(0,a.currentTime-3)});
const lab=()=>P.forEach((b,i)=>b.textContent=(i===cur&&!a.paused)?'Pause':'Play');a.onplay=a.onpause=lab;a.ontimeupdate=()=>{if(a.currentTime>=end&&!a.paused)a.pause()};
document.getElementById('save').onclick=()=>{const l=document.createElement('a');l.href=URL.createObjectURL(new Blob([T.map(t=>t.value.trim()).join('\\n')+'\\n'],{type:'text/plain;charset=utf-8'}));l.download='saudi_business_reference.txt';l.click()};
</script></body></html>'''
out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else root / "out/reference-check/index.html"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(page.replace("CARDS", cards).replace("AUDIO", audio), encoding="utf-8")
