"""Prepare separate physical exit inputs only after independent response qualification."""
import argparse
from copy import deepcopy
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile

import yaml

from av_stack.config import load_config
from av_stack.exit_route import ExitRouteRuntime
from behavior.coordination_evidence import digest, production_model_identity
from behavior.response_evidence import load_qualification
from behavior.response_native_qualification import NativeQualification, parse_json
from behavior.response_operating_profile import DISPLAY_ON_NAME, QUALIFICATION_SCHEMA, registered_profile
from response_prediction_contract import load_domain
from route_execution_contract import resolved_exit_config
from tools.export_connected_drive import export
from tools.multilane_exit_deck import CASES, SURFACE, TEMPLATE, check_world, make_world
from tools.response_design_inputs import git, read_ref, sha, write
from tools.response_holdout_qualification import laboratory_context


def requested_case(name):
    case = next((c for c in CASES if c.name == name), None)
    if case is None or not case.request or not case.coordination:
        raise ValueError('Only requested coordinated cases belong to this producer')
    return case


def response_settings(registration, receipt=None):
    profile = registered_profile(registration)
    if not profile or profile['name'] != DISPLAY_ON_NAME:
        raise ValueError('Current display-on registration required')
    source = registration['domain']
    settings = dict(mode='enabled', domain_path=source['path'], domain_sha256=source['sha256'],
                    operating_profile=profile['name'])
    if receipt is not None:
        settings.update(qualification_path=receipt['path'], qualification_sha256=receipt['sha256'])
    return settings


def route_request(staged, case, decision, start, settings):
    if case != requested_case(case.name) or staged.get('requested') is not False:
        raise ValueError('Original unrequested source and reviewed case required')
    if settings.get('mode') != 'enabled':
        raise ValueError('Enabled response prediction required')
    route = deepcopy(staged)
    station = start if case.request_lead_m is None else decision - case.request_lead_m
    if not start <= station < decision:
        raise ValueError('Request outside approach')
    # The response predictor owns coordinated admission. Do not enable a
    # second, fixed-preference coordinator on the same lane change.
    route.update(requested=True, request_station_m=float(station), yield_behind=True,
                 coordination_mode='off', response_prediction=settings)
    return resolved_exit_config(route)


def qualified_inputs(done):
    report = parse_json(Path(done).read_bytes())
    if (report.get('status') != 'INDEPENDENT_MODEL_QUALIFIED'
            or report.get('driving_release_complete') is not False):
        raise ValueError('Completed independent response campaign required')
    ref = report['qualification']
    raw = read_ref(ref)
    payload = parse_json(raw)
    if payload.get('schema_version') != QUALIFICATION_SCHEMA:
        raise ValueError('Display-on response receipt required')
    registration = parse_json(payload['registration_json'])
    settings = response_settings(registration, ref)
    cfg = load_config()
    cfg['behavior']['route_intent'] = dict(response_prediction=settings)
    domain, lanes = load_domain(settings)
    verified = load_qualification(ref['path'], cfg, domain)
    native = NativeQualification.from_verified_receipt(raw, verified, domain, lanes)
    if (native.scope['native_tree'] != git('rev-parse', 'HEAD:unity/AVSimulation')
            or git('status', '--porcelain', '--', 'unity/AVSimulation')):
        raise ValueError('Current Unity project differs from qualified native tree')
    return registration, settings, native


def checked_stage(deck, case, registration):
    """Bind the exact reviewed spawn positions, native surface and road topology."""
    if (deck.get('schema') != 'b05_offline_exit_deck_v1'
            or deck.get('status') != 'STAGING_ONLY' or deck.get('activation_permitted') is not False
            or deck.get('domain_sha256') != registration['domain']['sha256']):
        raise ValueError('Expected the original staged deck and matching domain')
    domain, _, scope = laboratory_context(registration)
    template = yaml.safe_load(TEMPLATE.read_bytes())
    world = make_world(case.world, template, domain, scope)
    audit = check_world(case.world, world, template, domain, scope)
    item = deck['worlds'][case.world]
    files = item['assets']
    track = Path(files['track'])
    if (track.read_bytes() != yaml.safe_dump(world, sort_keys=False).encode()
            or sha(track) != files['track_sha256'] or sha(files['overlay']) != item['overlay_sha256']
            or sha(files['native_manifest']) != item['manifest_sha256']):
        raise ValueError('Reviewed traffic or staging files changed')
    manifest = parse_json(Path(files['native_manifest']).read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        rebuilt = export(track, SURFACE, Path(tmp) / 'check', requested=False)
        expected = parse_json(Path(rebuilt['native_manifest']).read_bytes())
        expected_route = yaml.safe_load(Path(rebuilt['overlay']).read_bytes())
    for kind in ('surface', 'geometry'):
        expected[kind] = manifest[kind]
        if sha(manifest[kind]) != expected[kind + '_sha256']:
            raise ValueError('Connected road asset mismatch')
    expected_route['behavior']['route_intent']['surface_path'] = manifest['surface']
    if manifest != expected or yaml.safe_load(Path(files['overlay']).read_bytes()) != expected_route:
        raise ValueError('Expected an unchanged no-request export')
    return expected_route['behavior']['route_intent'], audit, files['native_manifest']


def prepare(deck_path, done, name, output):
    """One development case. No launch, scheduled work, or modification of the input deck."""
    case = requested_case(name)
    registration, settings, native = qualified_inputs(done)
    deck_digest = sha(deck_path)
    deck = parse_json(read_ref(dict(path=str(Path(deck_path).resolve()), sha256=deck_digest)))
    staged, audit, manifest = checked_stage(deck, case, registration)
    start = audit['start_m']
    route = route_request(staged, case, start + audit['road_before_decision_m'], start, settings)
    profile = native.operating_profile
    environment = dict(AV_RESPONSE_QUALIFICATION=settings['qualification_path'],
                       AV_RESPONSE_QUALIFICATION_SHA256=native.receipt_sha256,
                       AV_RESPONSE_OPERATING_PROFILE=profile['name'],
                       AV_RESPONSE_OPERATING_PROFILE_SHA256=digest(profile),
                       AV_CONNECTED_ROAD_MANIFEST=manifest)
    overlay = dict(behavior=dict(route_intent=route))
    result = dict(case=name, partition='development', duration_s=120, expected=case.expected,
                  lane_sequence=audit['lane_sequence'], track_sha256=route['track_sha256'],
                  native_manifest_sha256=sha(manifest), environment=environment,
                  deck_sha256=deck_digest, driving_started=False, qualification_credit=False)
    # Validate in a child process using the same bytes and environment that
    # the launcher will receive. Publish nothing if either loader rejects them.
    data = yaml.safe_dump(overlay, sort_keys=False).encode()
    with tempfile.TemporaryDirectory() as tmp:
        pending = Path(tmp) / 'route-overlay.yaml'
        pending.write_bytes(data)
        if production_model_identity(load_config(pending)) != registration['production_model_identity']:
            raise ValueError('Actual exit overlay changed the qualified model')
        env = {k: v for k, v in os.environ.items() if not k.startswith('AV_RESPONSE_')}
        subprocess.run([sys.executable, '-B', '-c',
                        'from tools.multilane_exit_inputs import check_runtime; import sys; check_runtime(sys.argv[1])',
                        str(pending)], cwd=Path(__file__).resolve().parents[1],
                       env={**env, **environment}, check=True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'route-overlay.yaml').write_bytes(data)
    result['overlay_sha256'] = sha(output / 'route-overlay.yaml')
    write(output / 'inputs.json', result)
    return result


def check_runtime(path):
    cfg = load_config(path)
    track = Path(cfg['behavior']['route_intent']['track_path'])
    route = ExitRouteRuntime(cfg, track)
    try:
        rt = route.coordination_runtime
        if (not route.cfg['requested'] or not route.yield_runtime.control_enabled
                or rt.qualification is None or rt.native_qualification is None
                or rt.qualification.receipt_sha256 != rt.native_qualification.receipt_sha256):
            raise ValueError('Missing matched native and planner qualification')
    finally:
        route.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('deck', type=Path)
    parser.add_argument('done', type=Path)
    parser.add_argument('case', choices=[c.name for c in CASES if c.request and c.coordination])
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.deck, args.done, args.case, args.output), indent=2))
