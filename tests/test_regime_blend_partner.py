"""VehicleController._regime_blend_partner + the inter-frame writer inside a window (T-LAUNCH-LOW-SPEED-WRITER-PERCEPTION-REFERENCE, 2026-11-11).
`stanley_law`: the partner is the LIVE GT-based Stanley law on this frame's state (the outgoing controller in a Stanley→X window, the incoming
in an X→Stanley one); `pp_pipeline` (legacy) returns the PP pipeline's live command; without GT the partner is the previous frame's command."""
from __future__ import annotations

import pytest

from control.regime_selector import ControlRegime
from tests.test_lateral_sign_contract import TRACK_SPEED_LIMIT_MPS, UnityFramePlant, Path, VehicleController, _production_cfg


def _vc(mode: str) -> VehicleController:
    cfg = _production_cfg()
    cfg['control']['regime']['transition_blend_partner'] = mode
    vc = VehicleController(full_config=cfg)
    vc.longitudinal_controller.max_speed = TRACK_SPEED_LIMIT_MPS
    return vc


def _state(d0_right: float):
    return UnityFramePlant(Path(0.0), 8.0, d0_right=d0_right).observe()


class TestPartnerRule:
    def test_stanley_law_partner_is_the_live_stanley_command(self):
        vc = _vc('stanley_law')
        state, ref = _state(0.5)
        meta = {}
        partner = vc._regime_blend_partner(ControlRegime.LINEAR_MPC, 0.3, pp_steering=0.70, current_state=state, reference_point=ref, lateral_metadata=meta)
        assert vc._blend_partner_source == 'stanley_law'
        stanley, _ = vc._stanley_command(state, ref, {})
        assert partner == pytest.approx(stanley) and partner != pytest.approx(0.70)
        assert partner < 0.0                                   # car 0.5 m right → the source-aware Stanley law steers LEFT (negative command)

    def test_window_closed_returns_pp_and_clears_the_source(self):
        vc = _vc('stanley_law')
        state, ref = _state(0.5)
        assert vc._regime_blend_partner(ControlRegime.STANLEY, 1.0, pp_steering=0.70, current_state=state, reference_point=ref, lateral_metadata={}) == pytest.approx(0.70)
        assert vc._blend_partner_source == 'none'

    def test_without_ground_truth_the_partner_is_the_previous_command(self):
        vc = _vc('stanley_law')
        vc._last_regime_steering = -0.06
        state, ref = _state(0.0)
        ref = dict(ref); ref['gt_cross_track_m'] = None
        assert vc._regime_blend_partner(ControlRegime.STANLEY, 0.3, pp_steering=0.70, current_state=state, reference_point=ref, lateral_metadata={}) == pytest.approx(-0.06)
        assert vc._blend_partner_source == 'previous_cmd'

    def test_legacy_returns_the_pp_pipeline_live(self):
        vc = _vc('pp_pipeline')
        state, ref = _state(0.5)
        assert vc._regime_blend_partner(ControlRegime.STANLEY, 0.3, pp_steering=0.70, current_state=state, reference_point=ref, lateral_metadata={}) == pytest.approx(0.70)
        assert vc._blend_partner_source == 'pp_pipeline'

    def test_production_yaml_selects_stanley_law_and_the_overlay_flips_it(self):
        import yaml
        assert _production_cfg()['control']['regime']['transition_blend_partner'] == 'stanley_law'
        ov = yaml.safe_load(open('config/exp_ab_blend_partner_pp.yaml'))
        assert ov['control']['regime']['transition_blend_partner'] == 'pp_pipeline'


class TestInterframeWriterInAWindow:
    def _open_window(self, vc, w):
        sel = vc._regime_selector
        sel._active_regime = ControlRegime.LINEAR_MPC
        sel._target_regime = ControlRegime.LINEAR_MPC
        sel._blend_progress = w

    def test_interframe_sends_the_same_blend_as_the_camera_writer(self):
        vc = _vc('stanley_law')
        self._open_window(vc, 1.0)
        full = vc.compute_interframe_steering(e_lat=0.0, e_heading=0.0, speed=4.0, curvature=0.0, dt=0.025)
        assert full is not None
        self._open_window(vc, 0.4)
        vc._blend_partner_source = 'stanley_law'; vc._blend_partner_last = 0.30
        vc._last_mpc_steering = 0.0
        out = vc.compute_interframe_steering(e_lat=0.0, e_heading=0.0, speed=4.0, curvature=0.0, dt=0.025)
        expected = 0.6 * 0.30 + 0.4 * float(full['steering'])      # the camera writer's partner this cycle, before the inter-frame rate limit
        assert abs(float(out['steering']) - expected) < 1e-6 or out['rate_limited']

    def test_legacy_interframe_sends_pure_lmpc_in_a_window(self):
        vc = _vc('pp_pipeline')
        self._open_window(vc, 1.0)
        full = vc.compute_interframe_steering(e_lat=0.0, e_heading=0.0, speed=4.0, curvature=0.0, dt=0.025)
        self._open_window(vc, 0.4)
        vc._blend_partner_source = 'pp_pipeline'; vc._blend_partner_last = 0.30
        out = vc.compute_interframe_steering(e_lat=0.0, e_heading=0.0, speed=4.0, curvature=0.0, dt=0.025)
        assert float(out['steering']) == pytest.approx(float(full['steering']), abs=1e-9)
