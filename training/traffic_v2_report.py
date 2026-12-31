"""Build a standalone offline comparison from completed receipts without running inference."""
import argparse
import json
from pathlib import Path

from training.traffic_audit import read, require
from training.traffic_dataset import sha
from training.traffic_v2_data import SCOPE
from training.traffic_v2_evaluate import MAIN, SCHEMA, verify
from training.traffic_v2_train import Study, add_paths, models

LABELS = {
    "all": "All scenarios", "harder_repeat": "Stronger second braking",
    "brake_after_gain": "Braking after speeding up", "rear_two_stage": "Two-stage rear acceleration",
    "fast_lift_retry": "Fast rear car slows and accelerates again",
    "late_gain_ego_lift": "Late rear acceleration while we slow",
    "steady_ripple": "Steady traffic with a small speed change",
    "fast_rear": "Closing from behind above 3 m/s", "braking": "Observed braking",
    "signal_onset": "At turn signal onset",
}


def render(study, expected, output):
    verify(study, expected)
    models(study)
    folder = study.run/"test"
    end = read(folder/"completed.json")
    require(end["freeze_sha256"] == read(folder/"started.json")["freeze_sha256"] == expected
            and all(end[k] is v for k, v in SCOPE.items())
            and end["files"] == {k: sha(folder/k) for k in ("metrics.json", "predictions.npz")},
            "Completion or predictions changed")
    result = read(folder/"metrics.json")
    require(result["schema"] == SCHEMA and result["split"] == "test"
            and set(result["scopes"]) == set(LABELS) and set(result["scopes"]["all"]) == set(MAIN)
            and all(result[k] is v for k, v in SCOPE.items()), "Invalid final metrics")
    labels = {k: v for k, v in LABELS.items() if result["scopes"][k]}
    payload = json.dumps(dict(scores=result, labels=labels), allow_nan=False,
                         separators=(",", ":")).replace("<", r"\u003c")
    with output.open("x", encoding="utf-8") as stream:
        stream.write(PAGE.replace("__PAYLOAD__", payload))


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Traffic prediction · V2 comparison</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f3;color:#172f33;font:16px/1.42 system-ui,sans-serif}
main{max-width:990px;margin:auto;padding:36px 22px 48px}header{margin-bottom:24px}
small{font:700 12px/1.4 ui-monospace,monospace;color:#21604f;letter-spacing:1.2px}
h1,h2,p{margin:0}h1{font-size:clamp(28px,4vw,43px);letter-spacing:-1.5px;margin:7px 0}
h2{font-size:19px;letter-spacing:-.4px;margin:0 0 10px}p{max-width:77ch}
.controls,nav,.bar,.columns{display:flex;gap:10px;align-items:center}.controls{justify-content:space-between;flex-wrap:wrap}
button,select{font:inherit;color:inherit;background:white;padding:9px 12px;border:1px solid #acbfbb;border-radius:7px}
select{max-width:100%;min-width:0;text-overflow:ellipsis}button{cursor:pointer}
button[aria-pressed=true]{background:#0e6151;color:white;border-color:#0e6151}
section{background:white;margin-top:14px;border:1px solid #d9e1de;border-radius:14px;padding:22px;min-width:0}
.columns{align-items:stretch;gap:14px}.columns section{flex:1}.bar{padding:9px 0;font-size:15px}
.bar b{min-width:84px;text-align:right;font-variant-numeric:tabular-nums}.bar span{width:92px}
.track{height:16px;flex:1;background:#f1f4f2;border-radius:4px;overflow:hidden}.ink{height:100%}
#counts,.note,footer{font-size:14px;color:#4d6666;margin-top:12px}#paired{line-height:1.55}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:15px}
td,th{padding:10px 4px;text-align:right;border-bottom:1px solid #e5ebe8}
th:first-child,td:first-child{text-align:left}th{font-size:14px}
tr:last-child{background:#e7f4ef;font-weight:650}thead tr:last-child{background:transparent}
footer{padding-top:8px}strong{color:#0e6151}
@media(max-width:720px){main{padding:20px 12px}.columns{display:block}section{padding:15px}select{width:100%}
.bar{font-size:14px}.bar span{width:78px}.bar b{min-width:67px}table,th{font-size:13px}button{font-size:15px}nav{gap:7px}}
</style>
<main><header><small>TRAFFIC PREDICTION &nbsp; / &nbsp; OFFLINE STUDY 02</small>
<h1>How far will the other car travel?</h1>
<p>V1 learns from constant speed. V2 learns corrections to the car-following model.
Both see the same two seconds of simulated motion as the math comparison.</p></header>
<div class="controls"><select id="scope" aria-label="Traffic scenario"></select>
<nav aria-label="Forecast horizon"><button>1 second</button><button>3 seconds</button><button>5 seconds</button></nav></div>
<div id="counts" aria-live="polite"></div>
<section><h2 id="heading"></h2><div id="bars"></div><p class="note" id="paired"></p></section>
<div class="columns">
<section><h2>Large errors &amp; speed</h2><div id="tail"></div>
<p class="note">P95 is the 95th percentile of absolute distance error. The other columns show mean absolute speed error and the four-way Brier score for changes in separation. Lower is better.</p></section>
<section><h2>Approaching from behind</h2><div id="rear"></div>
<p id="denom" class="note"></p></section></div>
<section><h2>How often did the car travel farther than expected?</h2><div id="range"></div>
<p class="note" id="rnote"></p></section>
<footer>These are overlapping windows from synthetic worlds. An overtake here means the cars drew level or changed longitudinal order in separate lanes. A 50% forecast counts as a positive for comparison only.
The math comparison takes the median of three driver responses with equal votes for probability scores.
The planner retains its full range of possible responses. No driving or qualification decisions use these scores.</footer></main>
<script>
const {scores,labels}=__PAYLOAD__;
const el=id=>document.getElementById(id), fmt=n=>n.toLocaleString('en-US'), f=n=>n.toFixed(3);
const methods=[['response','Math','#3a5063'],['v1','V1','#b66b39'],['v2','V2','#118069']];
const buttons=[...document.querySelectorAll('button')];
for(const [value,name] of Object.entries(labels)) el('scope').add(new Option(name,value));
function table(id,head,rows){
 el(id).innerHTML='<table><thead><tr><th>Model</th>'+head.map(h=>'<th>'+h+'</th>').join('')+
 '</tr></thead><tbody>'+methods.map(([k,name])=>'<tr><td>'+name+'</td>'+rows(k).map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
let i=2;
function render(){
 buttons.forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
 const key=el('scope').value, r=scores.scopes[key], ref=r.response, t=scores.horizons_s[i];
 el('counts').textContent=fmt(scores.worlds[key])+' worlds · '+fmt(ref.n)+' paired windows · '+fmt(ref.rear_windows)+' starting behind';
 el('heading').textContent='Mean absolute distance error at '+t+(t===1?' second':' seconds');
 const max=Math.max(1e-9,...methods.map(([k])=>r[k].displacement_mae_m[i]));
 el('bars').innerHTML=methods.map(([k,name,color])=>{
  const v=r[k].displacement_mae_m[i];return '<div class="bar"><span>'+name+'</span><div class="track"><div class="ink" style="background:'+color+';width:'+100*v/max+'%"></div></div><b>'+f(v)+' m</b></div>';
 }).join('');
 el('paired').textContent=key==='all'?['response','v1'].map(k=>{
  const c=scores.v2_minus_reference[k], [a,b]=c.ci95_m[i];
  return 'V2 minus '+(k==='v1'?'V1':'math')+' is '+f(c.delta_m[i])+' m (95% interval '+f(a)+' to '+f(b)+' m).';
 }).join(' ')+' Negative favors V2. Intervals resample whole worlds.':'Scenario breakdowns are descriptive. Compare confidence intervals under All scenarios.';
 table('tail',['P95 (m)','Speed (m/s)','Brier'],k=>[r[k].displacement_p95_m[i].toFixed(2), f(r[k].speed_mae_mps[i]),f(r[k].gap_brier[i])]);
 table('rear',['Missed','False alarms','Detected'],k=>[fmt(r[k].rear_misses[i]),fmt(r[k].rear_false_alarms[i]),fmt(ref.rear_crossings[i]-r[k].rear_misses[i])]);
 el('denom').textContent=fmt(ref.rear_crossings[i])+' overtakes from behind in '+fmt(ref.rear_windows)+' windows. A single driver can appear in multiple windows.';
 table('range',['Coverage','Width (m)','Above range'],k=>[(100*r[k].widened.coverage[i]).toFixed(1)+'%',r[k].widened.width_m[i].toFixed(2),fmt(r[k].rear_upper_misses[i])]);
 el('rnote').textContent='Intervals target 90% coverage across the validation set. Coverage and average width include all selected windows. The last column counts how often a car traveled beyond the upper forecast in the '+fmt(ref.rear_closing_windows)+' windows where it was closing from behind.';
}
buttons.forEach((b,j)=>b.onclick=()=>{i=j;render()});el('scope').onchange=render;render();
</script></html>"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_paths(p)
    p.add_argument("--freeze-sha256", required=True)
    p.add_argument("--output", required=True, type=Path)
    args = vars(p.parse_args())
    expected, out = args.pop("freeze_sha256"), args.pop("output")
    render(Study(**args), expected, out)
