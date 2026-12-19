"""Read-only audit of recorded current-gap continuity, separate from forecast replay."""
import math


def confirmation_evidence(rows, frame, target_lane, required_s):
    if not math.isfinite(required_s) or required_s < 0:
        raise ValueError('Invalid confirmation requirement')
    commit = rows[frame]
    decision = commit.get('coordination_decision', {})
    if decision.get('result') != 'pass':
        raise ValueError('Latest complete candidate must pass')
    start = frame
    while start > 0 and rows[start-1].get('lane_change_reason') in (
            'confirming', 'awaiting_coordinated_candidate'):
        start -= 1
    first_time = rows[start]['time_s']
    previous = first_time
    qualification = decision.get('model_qualification_sha256')
    if not qualification:
        raise ValueError('Current qualification required')
    for i in range(start, frame+1):
        row = rows[i]
        current = row.get('coordination_decision', {})
        evidence = current.get('current_gap_confirmation', {})
        t = row['time_s']
        expected_reason = ('committed',) if i == frame else (
            'confirming', 'awaiting_coordinated_candidate')
        if (not math.isfinite(t) or t < previous
                or row.get('lane_change_reason') not in expected_reason
                or current.get('result') not in ('pass', 'blocked')
                or current.get('time_s') != t
                or current.get('model_qualification_sha256') != qualification
                or not row.get('source_available') or not row.get('requested')
                or not all(row.get('traffic', {}).get(k) for k in ('fresh','front','side','rear'))
                or evidence.get('basis') != 'existing_current_measured_gap'
                or evidence.get('time_s') != t or evidence.get('target_lane') != target_lane
                or evidence.get('required_s') != required_s
                or not math.isfinite(row.get('lane_change_safety_margin_mps2', math.nan))
                or row['lane_change_safety_margin_mps2'] < 0
                or not math.isfinite(evidence.get('elapsed_s', math.nan))
                or not math.isclose(evidence['elapsed_s'], t-first_time, rel_tol=0., abs_tol=1e-7)):
            raise ValueError('Current-gap confirmation history differs at frame '+str(i))
        previous = t
    elapsed = commit['time_s'] - first_time
    if elapsed < required_s:
        raise ValueError('Existing current-gap confirmation not completed')
    return dict(start_frame=start, elapsed_s=elapsed, required_s=required_s,
                target_lane=target_lane, source='recorded_continuous_current_gap',
                full_trajectory_replay='separate_required_gate')
