"""The tight-curve regime guard's preview term (T-REGIME-PREVIEW-HANDOFF-TOO-EARLY, 2026-11-11): `handoff_horizon` = max |map κ| within
v·stanley_handoff_preview_s ahead; `curve_entry_preview` = legacy (the reference entry preview's κ, the NEXT curve however far away)."""
from __future__ import annotations

import numpy as np
import pytest

from tests.test_lateral_sign_contract import TRACK_SPEED_LIMIT_MPS, VehicleController, _production_cfg
from av_stack.lane_change_reference import LaneChangePath, apply_to_reference
from control.regime_selector import ControlRegime


def _vc(mode: str, t_handoff: float = 1.6) -> VehicleController:
    cfg = _production_cfg()
    cfg['control']['regime']['regime_preview_mode'] = mode
    cfg['control']['regime']['stanley_handoff_preview_s'] = t_handoff
    vc = VehicleController(full_config=cfg)
    vc.longitudinal_controller.max_speed = TRACK_SPEED_LIMIT_MPS
    return vc


def _ref(step_at_m: float = 30.0, kappa: float = 0.0167):
    dists = np.arange(0.0, 62.0, 2.0)
    ks = np.where(dists >= step_at_m, kappa, 0.0)
    return {'curvature_horizon_signed': ks, 'curvature_horizon_distances': dists}


class TestHandoffHorizon:
    def test_windowed_max_sees_the_arc_only_inside_the_horizon(self):
        vc = _vc('handoff_horizon')
        meta = {'curve_phase_preview_curvature_abs': 0.0167}      # the legacy preview would say "tight curve ahead" now
        k, d = vc._regime_preview_curvature(_ref(30.0), meta, speed=12.0)
        assert d == pytest.approx(19.2) and k == 0.0              # 30 m away is outside 19.2 m
        k, d = vc._regime_preview_curvature(_ref(30.0), meta, speed=20.0)
        assert d == pytest.approx(32.0) and k == pytest.approx(0.0167)   # faster → further horizon → the arc is inside

    def test_horizon_scales_with_speed_and_floors_at_one_metre_per_second(self):
        vc = _vc('handoff_horizon')
        assert vc._regime_preview_curvature(_ref(), {}, speed=0.0)[1] == pytest.approx(1.6)
        assert vc._regime_preview_curvature(_ref(), {}, speed=6.4)[1] == pytest.approx(6.4 * 1.6)

    def test_legacy_mode_returns_the_entry_preview_bit_exact(self):
        vc = _vc('curve_entry_preview')
        k, d = vc._regime_preview_curvature(_ref(30.0), {'curve_phase_preview_curvature_abs': 0.0167}, speed=12.0)
        assert k == 0.0167 and np.isnan(d)

    def test_without_a_horizon_the_new_mode_falls_back_to_the_legacy_preview(self):
        vc = _vc('handoff_horizon')
        k, d = vc._regime_preview_curvature({}, {'curve_phase_preview_curvature_abs': 0.0167}, speed=12.0)
        assert k == 0.0167 and d == pytest.approx(19.2)

    def test_production_yaml_selects_the_handoff_horizon_and_the_overlay_flips_it(self):
        """PROMOTED 2026-11-12 with the κ-scheduled heading state (hairpin 93.4 / s_loop 96.5 / mixed 97.9 Trajectory); the overlay is the legacy
        entry-preview kill-switch."""
        import yaml
        reg = _production_cfg()['control']['regime']
        assert reg['regime_preview_mode'] == 'handoff_horizon' and reg['stanley_handoff_preview_s'] == pytest.approx(1.6)
        ov = yaml.safe_load(open('config/exp_ab_regime_preview_legacy.yaml'))
        assert ov['control']['regime']['regime_preview_mode'] == 'curve_entry_preview'


class TestRoadAndManeuverCurvature:
    @staticmethod
    def observed_path():
        # Exact geometry/speed of the retained no-return C32 drive. This is a
        # unit reproduction, not a reconstructed drive or qualification.
        return LaneChangePath.minimum_jerk(0.,0.,3.6,33.46809810938359,1,2,
            design_speed_mps=6.502276420593262,t0=0.)

    def test_low_speed_lane_change_does_not_become_a_tight_road_curve(self):
        vc=_vc('handoff_horizon');path=self.observed_path()
        seen=[]
        for u in np.linspace(0.,path.length_m,80,endpoint=False):
            ref=_ref(1000.,0.)
            apply_to_reference(ref,path,float(u))
            k,d=vc._regime_preview_curvature(ref,{},path.design_speed_mps)
            assert k==0., 'A straight road must stay straight for map-based controller selection'
            regime,_=vc._regime_selector.update(speed=path.design_speed_mps,
                curvature_abs=abs(path.curvature(u)),map_curvature_abs=k,mpc_fallback_active=False)
            seen.append(regime)
        assert set(seen)=={ControlRegime.LINEAR_MPC}

    @pytest.mark.parametrize('road_k',[.0167,-.0167])
    def test_real_tight_road_still_controls_selection_with_an_opposing_maneuver(self,road_k):
        vc=_vc('handoff_horizon');path=self.observed_path()
        ref=_ref(0.,road_k);apply_to_reference(ref,path,.12*path.length_m)
        k,_=vc._regime_preview_curvature(ref,{},path.design_speed_mps)
        assert k==pytest.approx(abs(road_k))
        assert k>=vc._regime_selector.config.mpc_max_map_curvature
        for _ in range(80):
            regime,_=vc._regime_selector.update(speed=path.design_speed_mps,
                curvature_abs=abs(path.curvature(.12*path.length_m)),map_curvature_abs=k,mpc_fallback_active=False)
        assert regime!=ControlRegime.LINEAR_MPC

    def test_actuator_feedforward_keeps_the_composite_curvature(self):
        path=self.observed_path();ref=_ref(1000.,0.);original=ref['curvature_horizon_signed'].copy()
        apply_to_reference(ref,path,.12*path.length_m)
        assert max(abs(np.asarray(ref['curvature_horizon_signed'])))>.015
        assert ref['road_curvature_horizon_signed']==pytest.approx(original)
        assert not np.shares_memory(np.asarray(ref['road_curvature_horizon_signed']),ref['curvature_horizon_signed'])

    def test_idle_path_clears_its_saved_road_horizon(self):
        path=self.observed_path();ref=_ref(1000.,0.);apply_to_reference(ref,path,.12*path.length_m)
        ref.update(_ref(0.,.02))
        apply_to_reference(ref,None,0.)
        assert 'road_curvature_horizon_signed' not in ref
        assert 'road_curvature_horizon_distances' not in ref
        assert _vc('handoff_horizon')._regime_preview_curvature(ref,{},6.5)[0]==.02

    @pytest.mark.parametrize('bad', [None,[],[float('nan')],[.0,.0],[[.0]]])
    def test_invalid_saved_road_horizon_preserves_conservative_existing_preview(self,bad):
        ref=_ref(0.,.02)
        ref.update(road_curvature_horizon_signed=bad,road_curvature_horizon_distances=[0.])
        assert _vc('handoff_horizon')._regime_preview_curvature(ref,{},6.5)[0]==.02
