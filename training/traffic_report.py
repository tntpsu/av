"""Training-only coverage and matched futures. No evaluation labels are reported."""
import argparse
import json
from pathlib import Path

import numpy as np

from training.traffic_audit import load_development, read
from training.traffic_dataset import ANCHORS, CLASSES, HORIZONS
from training.traffic_scenarios import FAMILIES, HZ, MODES, START

NAMES = {'parallel': 'Steady traffic', 'rear_pass': 'Fast rear approach',
         'slower_lead': 'Slower vehicle ahead', 'braking_wave': 'Braking wave',
         'rear_accelerates': 'Accelerating follower', 'ego_yields': 'Our car slows',
         'queue_restart': 'Queue starts moving', 'signal_cancelled': 'Signal cancelled'}
COLORS = ('#126c54', '#375eac', '#bb4c26')


def coverage(x, y, k):
    g, speed = x[:, -1, 1], x[:, -1, 0]
    residual = abs(y[:, :, 0]-x[:, -1, 2:3]*np.asarray(HORIZONS)[None, :])
    at_signal = k.reshape(-1, len(MODES), len(ANCHORS), len(HORIZONS))[:, 1:, 0, :]
    return dict(examples=len(x), behind=int(np.sum(g < 0)), ahead=int(np.sum(g > 0)),
                rear_closing_above_3mps=int(np.sum((g < 0) & (x[:, -1, 2]-speed > 3))),
                left_lane=int(np.sum(x[:, -1, 8] < 0)), right_lane=int(np.sum(x[:, -1, 8] > 0)),
                min_ego_mps=float(speed.min()), max_ego_mps=float(speed.max()),
                changed_outcomes=np.sum(np.ptp(at_signal, axis=1) > 0, axis=0).tolist(),
                counts=[dict(zip(CLASSES, np.bincount(c, minlength=4).tolist())) for c in k.T],
                constant_speed_mae_m=residual.mean(axis=0).tolist())


def graph(gaps):
    """Signed center offsets for the common prefix and three futures, in meters."""
    lo = min(0., float(gaps.min())) - .5
    hi = max(0., float(gaps.max())) + .5
    def x(tick):
        return 70+676*tick/(7*HZ)
    def y(value):
        return 38+199*(hi-value)/(hi-lo)
    out = ['<svg viewBox="0 0 793 280" role="img" aria-label="Other car relative to us in meters">'
           '<rect width="793" height="280" fill="#fff"/>',
           f'<rect x="70" width="{x(START)-70:.2f}" y="32" height="210" fill="#edf0f4"/>',
           '<text x="77" y="21">Observed history</text>',
           f'<text x="{x(START)+10:.2f}" y="21">Signal begins</text>']
    for val in (round(lo, 1), 0., round(hi, 1)):
        out.append(f'<path stroke="{"#516773" if val == 0 else "#e4e8eb"}" d="M70 {y(val):.2f}H746"/>')
        if val == 0 or abs(y(val)-y(0.)) > 19:
            out.append(f'<text text-anchor="end" x="61" y="{y(val)+5:.2f}">{val:+.1f} m</text>')
    for sec in (-2, 0, 1, 3, 5):
        xx = x((2+sec)*HZ)
        out.append(f'<path stroke="#c5cdcf" stroke-dasharray="4 4" d="M{xx:.2f} 32V242"/>'
                   f'<text x="{xx:.2f}" y="263" text-anchor="middle">{sec:+} s</text>')
    for values, color, ticks in [(gaps[0], '#304552', range(START+1))] + [
            (a, c, range(START, len(a))) for a, c in zip(gaps, COLORS, strict=True)]:
        points = ' '.join(f'{x(i):.2f},{y(values[i]):.2f}' for i in ticks)
        out.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.8"/>')
        if ticks.start:
            out.append(f'<circle cx="{x(ticks[-1]):.2f}" cy="{y(values[-1]):.2f}" r="4" fill="{color}"/>')
    return ''.join(out)+'</svg>'


def describe_case(paths, start, name, stats):
    # Illustrations deliberately favor different crossing outcomes, then larger separation.
    g = paths[:, 1:, :START+5*HZ+1, 2] - paths[:, 1:, :START+5*HZ+1, 0]
    final = g[:, :, -1]
    divergent = (final.min(axis=1) < 0) & (final.max(axis=1) > 0)
    rank = np.minimum(-final.min(axis=1), final.max(axis=1))
    i = int(rank.argmax() if divergent.any() else np.ptp(final, axis=1).argmax())
    gap = float(g[i, 0, START])
    side = 'behind' if gap < 0 else 'ahead of'
    badges = ''.join(f'<div style="color:{c}"><small>{label} response</small><b>{v:+.2f} m</b></div>'
                     for c, label, v in zip(COLORS, ('Open', 'Hold', 'Close'), final[i], strict=True))
    return (f'<details {"open" if name == "rear_pass" else ""}><summary>{NAMES[name]}'
            f'<span>World {start+i}</span></summary>'
            f'<p>At signal onset the tracked car is <b>{abs(gap):.2f} m {side} us</b>. '
            f'It is moving at {paths[i, 1, START, 3]:.2f} m/s and we are moving at '
            f'{paths[i, 1, START, 1]:.2f} m/s.</p>{graph(g[i])}'
            f'<div class="cards">{badges}</div>'
            f'<p>Across this family, {stats["changed_outcomes"][-1]} of {len(g)} setups '
            'have different five-second outcome categories across the three responses.</p></details>')


def report(root, proof, output):
    x, y, k = load_development(root, proof)
    totals = coverage(x, y, k)
    n = read(root/'design.json')['worlds_per_family']
    counts = read(proof)['splits']['train']
    with np.load(root/'train/paths.npz', allow_pickle=False) as archive:
        paths = archive['paths']
    cases, breakdown = {}, {}
    for j, family in enumerate(FAMILIES['train']):
        a = j*n
        size = len(MODES)*len(ANCHORS)
        idx = slice(a*size, (a+n)*size)
        breakdown[family] = coverage(x[idx], y[idx], k[idx])
        cases[family] = describe_case(paths[a:a+n], a, family, breakdown[family])
    rows = ''.join(f'<tr><th>{h} s</th>'+''.join(f'<td>{b[c]:,}</td>' for c in CLASSES)
                   +f'<td>{err:.2f} m</td></tr>' for h, b, err in
                   zip(HORIZONS, totals['counts'], totals['constant_speed_mae_m'], strict=True))
    order = ['rear_pass']+[k for k in cases if k != 'rear_pass']
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Traffic prediction · Training examples</title>
<style>
*{{box-sizing:border-box}} body{{background:#f1f3ef;color:#1c383c;font:16px/1.45 system-ui;margin:0}}
main{{max-width:895px;padding:28px 20px;margin:auto}}h1{{font-size:clamp(27px,5vw,43px);line-height:1.1;margin:.3em 0;letter-spacing:-1px}}
small{{font:600 12px ui-monospace,monospace;text-transform:uppercase;letter-spacing:.06em}}
details,section{{padding:16px 22px;margin:12px 0;border:1px solid #dae1df;border-radius:14px;background:white}}
summary{{cursor:pointer;font-size:18px;font-weight:600}}summary span{{float:right;font:14px/1.8 ui-monospace,monospace;color:#506665}}
svg{{width:100%;fill:#41575b;font:14px system-ui}}.cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}}
.cards>div{{padding:10px 6px;background:#f5f7f7;text-align:center}}.cards b{{display:block;font-size:clamp(15px,3vw,25px)}}
section{{overflow:auto}}table{{width:100%;font-variant-numeric:tabular-nums}}td,th{{text-align:right;padding:8px;border-bottom:1px solid #e2e6e4}}
p{{margin:12px 0}}h2{{font-size:20px;margin:6px 0}}@media(max-width:560px){{main{{padding:16px 9px}}details,section{{padding:12px}}summary span{{float:none;display:block}}small{{font-size:10px}}}}
</style><main><small>Offline traffic · Synthetic training set</small><h1>One signal, three possible futures</h1>
<p>In <b>{totals['changed_outcomes'][-1]:,} of {counts['worlds']:,}</b> starting situations, the same two seconds of visible
history led to different five-second outcomes when we changed how the other driver responded.</p>
<p>Expand a situation to compare the three paths. The numbers show the other car’s position five seconds after our signal.
Positive means ahead, negative means behind. The horizontal zero line marks our car’s center.</p>
{''.join(cases[k] for k in order)}
<section><h2>Training coverage</h2>
<p>{counts['examples']:,} windows · {counts['distinct_histories']:,} distinct histories · {totals['behind']:,} rear observations</p>
<table><thead><tr><th>Horizon</th><th>Narrowing</th><th>Steady</th><th>Widening</th><th>Crossed</th><th>Baseline error</th></tr></thead>
<tbody>{rows}</tbody></table>
<p>The baseline holds the other car’s speed constant. Error is the mean absolute difference in forward displacement.
Steady means center separation changed by at most one meter. Crossed means their centers changed order or drew level.</p></section>
<p>Examples favor visibly different outcomes. The unsignaled control is included in the table.
All observations use simulated traffic on straight, fixed lanes. These outcomes do not establish lane-change clearance.
Validation and test labels are excluded from this report.</p></main></html>"""
    output.mkdir(parents=True, exist_ok=False)
    (output/'index.html').write_text(html)
    (output/'coverage.json').write_text(json.dumps(dict(train=totals, families=breakdown,
        manifest_sha256=read(proof)['manifest_sha256']), allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('audit', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report(args.root, args.audit, args.output)
