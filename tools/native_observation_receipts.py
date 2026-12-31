"""Strict expansion of prospectively recorded original native receive history."""
import json
import math

from data.native_observations import (FIELDS, POLICY, SCHEMA, LEGACY_POLICY, LEGACY_SCHEMA,
    HISTORY_SCHEMA,HISTORY_CAPACITY)
from physics_clock_contract import parse_physics_clock


def object_json(encoded):
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError('Duplicate native receipt field')
            result[key]=value
        return result
    def bad(value):raise ValueError('Nonfinite native receipt number: '+value)
    value=json.loads(encoded,object_pairs_hook=pairs,parse_constant=bad)
    if type(value) is not dict:raise ValueError('Complete native receipt object required')
    return value


def clock(raw):
    if type(raw) is not dict or set(raw)!=set(FIELDS):
        raise ValueError('Complete original native receipt fields required')
    parsed=parse_physics_clock(raw['physicsClockJson'],expected_kind='vehicle',
        expected_unity_frame_count=raw['unityFrameCount'])
    if parsed.clock is None:raise ValueError('Original native receipt clock required: '+parsed.reason)
    return parsed.clock.physics_time_s,raw['unityFrameCount']


def native_packets(dataset, policy):
    """Preserve root GET order and verify every original history observation.

    Already-seen historical duplicates are checked before omission. A newly
    delivered older source is rejected; no ordering repair or interpolation is
    performed. Latest GET observations always remain in the original sequence.
    """
    if policy not in (LEGACY_POLICY,POLICY):raise ValueError('Pinned native receipt policy required')
    seen={};previous_receipt=None;previous_root=None
    base={'schema','receipt_seq','received_monotonic_ns','capture_site','packet'}
    expected=base|({'native_post_history'} if policy==POLICY else set())
    for index,encoded in enumerate(dataset):
        receipt=object_json(encoded)
        if (set(receipt)!=expected or receipt['schema']!=(SCHEMA if policy==POLICY else LEGACY_SCHEMA)
                or type(receipt['receipt_seq']) is not int or receipt['receipt_seq']!=index+1
                or type(receipt['received_monotonic_ns']) is not int or receipt['received_monotonic_ns']<=0
                or previous_receipt is not None and receipt['received_monotonic_ns']<previous_receipt
                or receipt['capture_site']!='vehicle_state_latest_http_response'):
            raise ValueError('Complete ordered original native HTTP receipt required')
        previous_receipt=receipt['received_monotonic_ns'];raw=receipt['packet'];root=clock(raw)
        if previous_root is not None and (root[0]<previous_root[0] or root[1]<previous_root[1]):
            raise ValueError('Native receipt source epoch or frame rewound')
        if policy==POLICY:
            h=receipt['native_post_history']
            if (type(h) is not dict or set(h)!={'schema','source','capacity','after_physics_s',
                    'through_physics_s','through_unity_frame_count','rows'}
                    or h['schema']!=HISTORY_SCHEMA or h['source']!='bridge_vehicle_state_receive_queue'
                    or type(h['capacity']) is not int or h['capacity']!=HISTORY_CAPACITY
                    or type(h['after_physics_s']) not in (int,float) or not math.isfinite(h['after_physics_s'])
                    or not 0<=h['after_physics_s']<=root[0]
                    or type(h['through_physics_s']) not in (int,float) or h['through_physics_s']!=root[0]
                    or type(h['through_unity_frame_count']) is not int or h['through_unity_frame_count']!=root[1]
                    or type(h['rows']) is not list or len(h['rows'])>HISTORY_CAPACITY):
                raise ValueError('Original bounded native receive-history provenance required')
            previous_history=None
            for row in h['rows']:
                identity=clock(row)
                if (not h['after_physics_s']<identity[0]<=root[0] or identity[1]>root[1]
                        or previous_history is not None and (identity[0]<previous_history[0] or identity[1]<previous_history[1])):
                    raise ValueError('Original receive history cannot rewind or include future sources')
                previous_history=identity
                if identity in seen:
                    if seen[identity]!=row:raise ValueError('Conflicting original same-frame native receive history')
                    continue
                if previous_root is not None and (identity[0]<previous_root[0] or identity[1]<previous_root[1]):
                    raise ValueError('New older native history cannot repair prior source order')
                seen[identity]=row
                yield row,True
        if root in seen and seen[root]!=raw:
            raise ValueError('Latest GET differs from original same-frame native receive history')
        seen[root]=raw;previous_root=root
        yield raw,False
