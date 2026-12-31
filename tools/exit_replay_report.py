"""Self-contained local viewer and plain text summary of a checked replay."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from tools.response_design_inputs import sha


def checked(directory):
    index = json.loads((directory/'index.json').read_bytes())
    if (index['schema'] != 'development_decision_replay_v1'
            or any(index[k] is not False for k in ('qualification_credit', 'command_authority', 'training_ready'))
            or sha(directory/'events.jsonl') != index['events_sha256']
            or sha(directory/'examples.jsonl') != index['examples_sha256']):
        raise ValueError('Original offline review required')
    drives = []
    for key, expected in index['drives'].items():
        if not re.fullmatch('[0-9a-f]{64}', key) or sha(directory/(key+'.json')) != expected:
            raise ValueError('Changed replay evidence')
        d = json.loads((directory/(key+'.json')).read_bytes())
        if d['recording_sha256'] != key or d['physical_exit_status'] != 'NOT_REQUESTED':
            raise ValueError('Wrong recording or route scope')
        drives.append(d)
    if (not drives or sum(len(d['events']) for d in drives) != index['events']
            or sum(d['candidate_count'] for d in drives) != index['examples']):
        raise ValueError('Incomplete replay')
    return drives


def seconds(x):
    return '—' if x is None else f'{x:.2f} s'


def describe(d):
    e = d['explanation']
    text = []
    if d['clock']['expirations_s']:
        text.append('Feedback expired at ' + ' and '.join(map(seconds, d['clock']['expirations_s']))
                    + '. This drive is reserved for diagnosis.')
    rear = d['rear']
    if rear:
        text.append(f"{rear['actor_id']} started {abs(rear['start_gap_m']):.1f} m behind, closing at "
                    f"{rear['closing_mps']:.2f} m/s. The monitor gave {rear['approvals_inside']} approvals "
                    f"inside its {rear['bound_m']:.1f} m rear bound.")
    for event in d['events']:
        if event['kind'] == 'actor_center_passed':
            text.append(f"{event['actor_id']} crossed from behind to ahead at {seconds(event['time_s'])}.")
        if event['kind'] == 'yield_speed_cap':
            text.append(f"The yield cap applied from {seconds(event['time_s'])} to {seconds(event['last_cap_s'])}. "
                        f"Speed went from {event['initial_speed_mps']:.2f} to a low of {event['min_speed_mps']:.2f} m/s.")
        if event['kind'] == 'lead_no_longer_pulling_away':
            text.append(f"At {seconds(event['time_s'])} the speed planner reported that the leader had stopped pulling away.")
    if d['first_native_clear_s'] is None:
        text.append('The departure monitor never cleared the lane change during the registered window.')
    else:
        text.append(f"First clearance came {seconds(e['window_to_first_clear_s'])} into the experiment window. "
                    f"The planner recorded {e['interrupted_confirmations']} interrupted confirmations.")
    if d['planner_commit_s'] is not None:
        if e['final_confirmation_to_commit_s'] is not None:
            text.append(f"The final continuous confirmation lasted {seconds(e['final_confirmation_to_commit_s'])}.")
        if d['whole_entry_s'] is not None:
            text.append(f"The whole car entered {seconds(e['commit_to_entry_s'])} after commitment.")
    if not d['original_passed'] or d['flags']:
        text.append('Retain the original development failure and review its flags.')
    return ' '.join(text)


def comparisons(drives):
    for baseline in drives:
        for changed in drives:
            if (baseline['scenario'] != 'baseline' or changed['scenario'] != 'selective'
                    or any(not d['original_passed'] or d['flags'] or not d['held_to_end']
                           for d in (baseline, changed))
                    or any(baseline[x] != changed[x] for x in ('revision', 'world_sha256', 'start_s'))):
                continue
            a, b = (d['explanation']['signal_to_entry_s'] for d in (baseline, changed))
            if a is None or b is None:
                continue
            yield (f"On the same layout and software revision, signal to whole-lane entry took {seconds(a)} "
                   f"at baseline and {seconds(b)} with selective slowing. The observed change was {b-a:+.2f} s. "
                   "This is a paired observation. It cannot establish the best possible maneuver.")


def report(directory):
    drives = checked(directory)
    text = ['# Exit decision review', '', 'Archived development drives with simulated traffic assistance. '
            'The test allowed one experimental lane change. The full route request was off. '
            'No earlier complete exit opportunity can be established from these drives.', '']
    count = Counter(x['kind'] for d in drives for x in d['events'])
    pairs = list(comparisons(drives))
    forecasts = [x for d in drives for x in d['forecast_comparisons']]
    metrics = [len(drives), sum(count.values()), sum(d['candidate_count'] for d in drives),
               len({d['world_sha256'] for d in drives})]
    text += [f"{metrics[0]} drives · {metrics[1]} events · {metrics[2]} review candidates · "
             f"{metrics[3]} world files", '', *pairs, '']
    if forecasts:
        text += [f"{len(forecasts)} comparisons used measured actor positions approximately one and three "
                 "seconds after a saved forecast, within the same pre-commit period. "
                 f"The largest distance outside the three predicted positions was "
                 f"{max(x['outside_m'] for x in forecasts):.3f} m. "
                 "These correlated samples are diagnostic only. Drives with no complete horizon are unscored.", '']
    text += ['| Drive | First clearance | Commit | Full entry | From signal | Expirations |',
             '|---|---:|---:|---:|---:|---:|']
    for d in drives:
        d['description'] = describe(d)
        text.append(f"| {d['case']} | {seconds(d['first_native_clear_s'])} | {seconds(d['planner_commit_s'])} | "
                    f"{seconds(d['whole_entry_s'])} | {seconds(d['explanation']['signal_to_entry_s'])} | "
                    f"{len(d['clock']['expirations_s'])} |")
    for d in drives:
        text.extend(['', '## '+d['case'], '', d['description'], '',
                     f"{len(d['events'])} indexed events, {d['candidate_count']} candidate histories, "
                     f"{len(d['forecast_comparisons'])} forecast checks. "
                     f"Original development verdict {'passed' if d['original_passed'] else 'failed'}."])
    text += ['', '## Indexed observations', ''] + [f"- {k.replace('_', ' ')} × {v}" for k, v in count.most_common()]
    text += ['', 'Candidates overlap and use simulator-assisted actor state. Keep them together by drive, '
             'world and scenario family. Review before labeling. All qualification evidence stays excluded.']
    payload = json.dumps(dict(drives=drives, metrics=metrics, pairs=pairs),
                         allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    template = Path(__file__).with_name('exit_replay_report.html').read_text()
    with (directory/'Review.md').open('x') as f:
        f.write('\n'.join(text)+'\n')
    with (directory/'Review.html').open('x') as f:
        f.write(template.replace('REPLAY_DATA', payload))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    report(parser.parse_args().directory)
