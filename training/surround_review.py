"""Inspect saved estimates beside separate evaluation labels without running the tracker."""
import argparse
import gzip
import json
from pathlib import Path

from training.traffic_audit import read, require
from training.traffic_dataset import sha

CASES = {
    "occlusion": ("Hidden follower", 9, "Watch the second car emerge as the nearer car passes. The tracker must wait for a second scan before confirming a new track."),
    "visible_control": ("Visible follower", 9, "The same follower approaches without a blocker. Compare its first confirmed track with the hidden case."),
    "outage": ("One-second outage", 36, "All radars go silent at 3 s. The track ages, expires, then starts again under a new local ID."),
    "blind": ("Blind spot ahead", 18, "A car 12 m ahead in the next lane sits outside these three radar beams. The empty road would give the same evidence."),
    "reaccelerate": ("Brake and accelerate", 40, "A rear car slows at 2 s and accelerates again at 4 s. Compare the estimated relative speed with its movement."),
    "front": ("Front approach", 20, "A slower car is ahead in our lane. Its forward distance decreases as we catch up."),
    "empty": ("Empty road", 18, "There are no other cars. Noise can still cause isolated hits, and absence of a track cannot prove a clear lane."),
}


def payload(folder):
    proof = read(folder/"completed.json")
    files = proof["files"]
    require(proof["command_authority"] is False and proof["qualification_credit"] is False
            and all(sha(folder/k) == files[k] for k in ("truth.jsonl.gz", "degraded-tracks.jsonl.gz",
                                                       "metrics.json", "plan.json")), "Unverified study")
    require(read(folder/"plan.json")["schema"] == "surround_radar_study_v1", "Unexpected schema")
    cases = []
    with gzip.open(folder/"truth.jsonl.gz") as labels, gzip.open(folder/"degraded-tracks.jsonl.gz") as tracks:
        for a, b in zip(labels, tracks, strict=True):
            scene = json.loads(a)
            k = scene["family"]
            if k not in CASES or scene["group"] != k+"/1":
                continue
            name, start, tip = CASES[k]
            frames = []
            for r in json.loads(b):
                bodies = scene["frames"][r["now_ms"]//100]
                pos = [[round(a["x"], 2), round(a["y"], 2)] for a in bodies]
                estimates = [[t["track_id"], t["status"], t["age_ms"],
                              *(round(v, 2) for v in t["state"][:3])] for t in r["tracks"]]
                frames.append([r["now_ms"], pos, estimates, len(r["healthy"])])
            cases.append(dict(name=name, start=start, tip=tip, frames=frames))
    require(len(cases) == len(CASES), "Incomplete controls")
    return cases


def render(folder, destination):
    cases = json.dumps(payload(folder), separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    with destination.open("x", encoding="utf-8") as out:
        out.write(PAGE.replace("__CASES__", cases))


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Surround tracking • Offline replay</title>
<style>
*{box-sizing:border-box}body{background:#f3f5f3;color:#132f36;margin:0;font:16px/1.45 system-ui,sans-serif}
main{max-width:1010px;margin:auto;padding:36px 22px}small{font:700 12px ui-monospace,monospace;color:#176754;letter-spacing:1.6px}
h1{font-size:clamp(27px,4vw,42px);letter-spacing:-1.5px;margin:6px 0 14px}p{margin:12px 0}
.row{display:flex;align-items:center;gap:12px;flex-wrap:wrap}.top{justify-content:space-between}
select,button{color:inherit;background:white;padding:10px 14px;border:1px solid #aac1b8;border-radius:8px;font:inherit}
button{background:#086954;color:white;cursor:pointer;min-width:80px}input{accent-color:#086954;cursor:pointer}
input[type=range]{flex:1;min-width:110px}label{display:flex;gap:6px;align-items:center}
svg{display:block;width:100%;border-radius:12px;margin:15px 0 8px;background:#182d38}
#legend{font-size:14px;gap:16px;margin:8px 0 18px}#legend i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:5px}
section{background:white;border:1px solid #d9e2df;border-radius:12px;padding:17px 20px;margin-top:18px}
h2{font-size:19px;margin:0}table{width:100%;border-collapse:collapse;font-size:15px}
td,th{text-align:right;padding:8px 3px;border-bottom:1px solid #e8eeeb}th:first-child,td:first-child{text-align:left}
output,td{font-variant-numeric:tabular-nums}.sub{color:#476069;font-size:14px}strong{color:#875015}
@media(max-width:600px){main{padding:20px 12px}section{padding:14px 10px}table,.sub,#legend{font-size:13px}
#legend{gap:8px}select{width:100%}.row{gap:7px}td,th{padding:8px 2px}button{min-width:63px;padding:8px}}
</style>
<main>
<small>OFFLINE RADAR &nbsp; / &nbsp; STRAIGHT ROAD</small>
<h1>What can the car see?</h1>
<div class="row top"><select aria-label="Scenario" id="case"></select>
<label><input type="checkbox" id="truth" checked> Show simulator truth for comparison</label></div>
<p id="note"></p>
<svg viewBox="0 0 940 284" role="img" aria-label="Plan view of our car and radar tracks, moving to the right">
<rect y="34" width="940" height="216" fill="#2e414c"/>
<path d="M0 34H940 M0 250H940" stroke="#cbdadd" stroke-width="2"/>
<path d="M0 106H940 M0 178H940" stroke="#b0bfca" stroke-dasharray="18 12"/>
<g fill="#d2e4ec" font-size="16"><text x="15" y="23">BEHIND</text><text x="831" y="23">AHEAD →</text></g>
<path d="M540 34V250" stroke="#abc2cd" stroke-dasharray="4 6" opacity=".6"/>
<rect x="518" y="124" width="44" height="36" rx="9" fill="#f7f9f8"/>
<text x="540" y="148" text-anchor="middle" font-size="15" font-weight="bold" fill="#20363d">US</text>
<g id="axis"></g><g id="labels"></g><g id="estimates"></g></svg>
<div class="row" id="legend"><span><i style="background:#37c8a2"></i>Observed</span>
<span><i style="background:#ffbf62"></i>Coasting</span><span><i style="background:#9eb1dc"></i>Tentative</span>
<span id="key"><i style="border:2px dashed #637888"></i>Ground truth</span></div>
<div class="row"><button id="play">Play</button><input type="range" id="time" min="0" max="79" aria-label="Time">
<output id="clock"></output></div>
<section><div class="row top"><h2>Tracker output</h2><strong id="health"></strong></div>
<table><thead><tr><th>ID</th><th>State</th><th>Age</th><th>Forward</th><th>Relative speed</th></tr></thead><tbody id="tracks"></tbody></table>
<p class="sub">Negative distance means behind us. Positive speed means gaining ground.
Age measures time since the last supporting exposure. Coasting uses a predicted position. A missing track leaves occupancy unknown.</p>
</section>
<p class="sub">Object-level radar simulation at 10 Hz with 100 ms delay, noise, missed hits and clutter.
The tracker only sees radar returns. Dashed outlines show separate labels at display time. Lane width is exaggerated for readability. No vehicle commands.</p>
</main>
<script>
const cases=__CASES__, el=id=>document.getElementById(id), select=el('case'), time=el('time');
const colors={observed:'#37c8a2',coasting:'#ffbf62',tentative:'#9eb1dc'};
let current, timer;
for(const [i,c] of cases.entries())select.add(new Option(c.name,i));
for(let d=-50;d<=30;d+=10)el('axis').innerHTML+='<text text-anchor="middle" fill="#cadde4" font-size="15" x="'+(540+d*10)+'" y="273">'+d+' m</text>';
function draw(){
 const [ms,truth,items,healthy]=current.frames[+time.value], show=el('truth').checked;
 el('clock').textContent=(ms/1000).toFixed(1)+' / 8.0 s';
 el('health').textContent=healthy+' of 3 radars online';
 el('key').hidden=!show;
 el('labels').innerHTML=show?truth.map(([x,y])=>'<rect x="'+(515+10*x)+'" y="'+(120+20*y)+'" width="50" height="44" rx="9" stroke="#ebf1f6" stroke-width="2" stroke-dasharray="5 3" fill="none"/>').join(''):'';
 el('estimates').innerHTML=items.map(([id,s,age,x,y])=>'<g transform="translate('+(540+10*x)+' '+(142+20*y)+')"><rect x="-20" y="-15" width="40" height="30" rx="7" fill="'+colors[s]+'"/><text y="6" text-anchor="middle" font-size="17" font-weight="bold" fill="#102831">'+id+'</text></g>').join('');
 el('tracks').innerHTML=items.map(([id,s,age,x,y,v])=>'<tr><td>'+id+'</td><td>'+s+'</td><td>'+age+' ms</td><td>'+x.toFixed(1)+' m</td><td>'+v.toFixed(1)+' m/s</td></tr>').join('')||'<tr><td colspan="5">No tracks. Occupancy unknown.</td></tr>';
}
function stop(){clearInterval(timer);timer=null;el('play').textContent='Play'}
function load(){stop();current=cases[+select.value];time.max=current.frames.length-1;time.value=current.start;el('note').textContent=current.tip;draw()}
select.onchange=load;time.oninput=()=>{stop();draw()};el('truth').onchange=draw;
el('play').onclick=()=>{if(timer){stop();return}if(+time.value===+time.max)time.value=0;
 el('play').textContent='Pause';timer=setInterval(()=>{time.value=+time.value+1;draw();if(+time.value===+time.max)stop()},100)};
load();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.folder, args.output)
