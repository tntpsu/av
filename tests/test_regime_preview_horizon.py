"""The tight-curve regime guard's preview term (T-REGIME-PREVIEW-HANDOFF-TOO-EARLY, 2026-11-11): `handoff_horizon` = max |map κ| within
v·stanley_handoff_preview_s ahead; `curve_entry_preview` = legacy (the reference entry preview's κ, the NEXT curve however far away)."""
from __future__ import annotations

import numpy as np
import pytest

from tests.test_lateral_sign_contract import TRACK_SPEED_LIMIT_MPS, VehicleController, _production_cfg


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

    def test_production_yaml_keeps_the_legacy_preview_and_the_overlay_selects_the_horizon(self):
        """NOT PROMOTED 2026-11-11: the horizon fixes mixed's straight but hands hairpin / s_loop exits to the LMPC while its sideslip filter
        still carries the arc's slip (T-LMPC-HEADING-SLIP-MEMORY-AT-ARC-EXIT). Base = legacy until that is fixed."""
        import yaml
        reg = _production_cfg()['control']['regime']
        assert reg['regime_preview_mode'] == 'curve_entry_preview' and reg['stanley_handoff_preview_s'] == pytest.approx(1.6)
        ov = yaml.safe_load(open('config/exp_ab_regime_preview_handoff_horizon.yaml'))
        assert ov['control']['regime']['regime_preview_mode'] == 'handoff_horizon'
