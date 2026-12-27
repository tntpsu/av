"""Audit every original camera-row host receipt, without granting authority."""
import math

from behavior.coordination_evidence import digest
from behavior.response_native_qualification import parse_json
from behavior.response_operating_profile import verify_profile


def assess_operating_support(f, profile):
    verify_profile(profile)
    name='vehicle/response_operating_support_json'
    if name not in f or 'vehicle/physics_clock_json' not in f:
        raise ValueError('Original native operating-support and physics receipts required')
    rows=f[name];clocks=f['vehicle/physics_clock_json']
    if not len(rows) or len(rows)!=len(clocks):
        raise ValueError('Operating support must cover every original camera row')
    keys={'schema','operating_profile_sha256','physics_time_s','unity_frame_count',
          'operating_observation_seq','operating_observation_age_s','operating_support_valid',
          'command_authority','qualification_issued'}
    invalid=[];last_sequence=0
    for i,(row,clock) in enumerate(zip(rows,clocks)):
        try:
            p=parse_json(row);c=parse_json(clock)
            if type(p) is not dict or set(p)!=keys:
                raise ValueError('complete_typed_native_operating_receipt')
            if (p['schema']!='native_response_operating_support_v1'
                    or p['operating_profile_sha256']!=digest(profile)
                    or p['command_authority'] is not False or p['qualification_issued'] is not False):
                raise ValueError('non_authoritative_matching_operating_profile')
            t=p['physics_time_s'];frame=p['unity_frame_count'];age=p['operating_observation_age_s'];sequence=p['operating_observation_seq']
            if (type(t) not in (float,int) or not math.isfinite(t)
                    or type(frame) is not int or frame!=c['unity_frame_count'] or t!=c['physics_time_s']):
                raise ValueError('original_current_physics_and_frame_binding')
            if (type(sequence) is not int or sequence<=0 or sequence<last_sequence
                    or type(age) not in (float,int) or not math.isfinite(age)
                    or not 0<=age<=profile['maximum_observation_age_s']
                    or p['operating_support_valid'] is not True):
                raise ValueError('fresh_observed_display_console_and_clock_support')
            last_sequence=sequence
        except (ValueError,TypeError,KeyError,OverflowError) as error:
            invalid.append(dict(row=i,reason=str(error)))
    return dict(schema='response_operating_support_assessment_v1',
        status='PASS' if not invalid else 'NOT_MET',operating_profile_sha256=digest(profile),
        original_rows=len(rows),invalid_rows=invalid,command_authority=False,qualification_issued=False)
