"""Explicit display-on evidence scope; legacy two-regime contracts stay strict."""
from copy import deepcopy
from itertools import product

from behavior.coordination_evidence import digest


DISPLAY_ON_NAME = 'b05_current_speed_display_on_v1'
DISPLAY_ON_PROFILE = dict(
    schema='response_operating_profile_v1', name=DISPLAY_ON_NAME,
    display_regimes=['awake'], render_clock='display', v_sync_count=1,
    console_unlocked_required=True, all_online_displays_awake_required=True,
    maximum_observation_age_s=.2,
    cadence_policy='original_awake_acquisition_and_current_feedback_deadlines',
)
REGISTRATION_SCHEMA = 'driver_response_holdout_registration_v2'
DESIGN_SCHEMA = 'driver_response_selective_design_v2'
DRAFT_SCHEMA = 'driver_response_independent_draft_v2'
DESIGN_DRAFT_SCHEMA = 'driver_response_selective_design_draft_v2'
QUALIFICATION_SCHEMA = 'driver_response_holdout_qualification_v3'
PROFILE_FIELDS = frozenset(('operating_profile', 'operating_profile_sha256'))


def verify_profile(value):
    # JSON identity also rejects bool/int substitutions and unknown fields.
    if type(value) is not dict or digest(value) != digest(DISPLAY_ON_PROFILE):
        raise ValueError('Exact supported display-on operating profile required')
    return value


def profile_fields():
    return dict(operating_profile=deepcopy(DISPLAY_ON_PROFILE),
                operating_profile_sha256=digest(DISPLAY_ON_PROFILE))


def registered_profile(registration):
    schema = registration.get('schema')
    scoped = schema in (REGISTRATION_SCHEMA, DESIGN_SCHEMA, DRAFT_SCHEMA, DESIGN_DRAFT_SCHEMA)
    if not scoped:
        if PROFILE_FIELDS.intersection(registration):
            raise ValueError('Legacy registration cannot grant a scoped operating profile')
        return None
    profile = verify_profile(registration.get('operating_profile'))
    if registration.get('operating_profile_sha256') != digest(profile):
        raise ValueError('Registered operating profile hash differs')
    return profile


def required_core(profile=None):
    if profile is not None: verify_profile(profile)
    regimes = ('awake',) if profile is not None else ('awake', 'asleep')
    return frozenset(product(regimes, ('open', 'hold', 'close'), (-1, 1),
                             ('keep', 'departure', 'recovery')))


def required_coupled(profile=None):
    if profile is not None: verify_profile(profile)
    regimes = ('awake',) if profile is not None else ('awake', 'asleep')
    return frozenset(product(regimes, ('open', 'hold', 'close'), (-1, 1)))


def verify_scoped_cells(cells, profile):
    """No coupled cohort may replace a missing core; every extra stays bound."""
    verify_profile(profile)
    core = set(); coupled = set()
    for cell in cells:
        kind = cell.get('collection', {}).get('coupled')
        key = tuple(cell.get(k) for k in
                    ('regime', 'truth_branch', 'initial_relative_role', 'family'))
        if (type(kind) is not bool or type(cell.get('initial_relative_role')) is not int
                or key not in required_core(profile)):
            raise ValueError('Explicit supported core/coupled display-on coverage required')
        if kind:
            if cell['family'] != 'keep':
                raise ValueError('Coupled response coverage requires actual keep behavior')
            coupled.add(key[:3])
        else:
            core.add(key)
    if core != required_core(profile) or coupled != required_coupled(profile):
        raise ValueError('All18 core and6 coupled display-on coverage keys required')
