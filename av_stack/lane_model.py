"""LaneModel — the reference lane as a Python object (T-CAP-MULTILANE-HIGHWAY Phase 2, 2026-11-11).

Until this module existed "which lane" lived in Unity (`GroundTruthReporter.currentLane`, a fixed public field) and the Python stack
consumed one derived number, `groundTruthSelectedLaneCrossTrackRoadFrameAtCar`. The behaviour layer (Phase 3, MOBIL) and the reference-lane
switch (Phase 4) need a lane object the planner owns: lane count and width, the ego's lane, the TARGET lane, and the car's road-frame
cross-track to any lane's centre. Lane indices are 0 = left … N−1 = right; per-lane centre offsets from the road centre are
(i − (N−1)/2)·lane_width, +right — the same arithmetic as Unity's `GetLaneCenterOffsetForLane`, so on today's two-lane roads
`cross_track_to(selected)` equals Unity's field to the float (tools/lane_model_replay.py pins it).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import math

LANE_COUNT_DEFAULT = 2
LANE_WIDTH_FALLBACK_M = 3.6


def lane_center_offset(lane_index: int, lane_count: int, lane_width_m: float) -> float:
    """Road-frame centre offset of lane `lane_index` (+right): (i − (N−1)/2)·w."""
    n = max(1, int(lane_count))
    i = min(max(int(lane_index), 0), n - 1)
    return (i - (n - 1) * 0.5) * float(lane_width_m)


@dataclass(frozen=True)
class LaneModel:
    lane_count: int
    lane_width_m: float
    ego_lane_index: int
    target_lane_index: int
    road_frame_lateral_offset_m: float           # car vs road centre, +right (Unity `roadFrameLateralOffset`)
    source: str = "gt"                            # how lane_count / width were obtained: 'gt' (Phase 1 fields) | 'derived' (two offsets) | 'default'
    lane_change_permitted: bool = False           # the ROAD's rule (track YAML `lane_change_permitted`, Unity `groundTruthLaneChangePermitted`): a two-lane two-way road never changes lanes (Phase 3)

    def center_offset(self, lane_index: int) -> float:
        return lane_center_offset(lane_index, self.lane_count, self.lane_width_m)

    def cross_track_to(self, lane_index: int) -> float:
        """Car cross-track vs lane `lane_index`'s centre in the road frame, +right (the controller's at-car e_lat convention)."""
        return float(self.road_frame_lateral_offset_m) - self.center_offset(lane_index)

    def in_lane(self, lane_index: int, half_car_width_m: float = 0.0) -> bool:
        return abs(self.cross_track_to(lane_index)) <= self.lane_width_m * 0.5 - float(half_car_width_m)

    @property
    def target_cross_track_m(self) -> float:
        return self.cross_track_to(self.target_lane_index)

    @property
    def physical_lane_index(self) -> int:
        """The lane the car is physically IN — the nearest lane centre to its road-frame offset (MOBIL's current lane; the ego lane
        index Unity reports is the CONFIGURED start lane and does not move with the car)."""
        n = max(1, int(self.lane_count))
        i = int(round(float(self.road_frame_lateral_offset_m) / max(float(self.lane_width_m), 0.1) + (n - 1) * 0.5))
        return min(max(i, 0), n - 1)

    @staticmethod
    def from_vehicle_state(vsd: Mapping[str, Any], target_lane_index: Optional[int] = None) -> Optional["LaneModel"]:
        """Build from Unity's state dict. Needs `roadFrameLateralOffset` and the ego lane index; lane count / width come from the Phase 1
        fields (`groundTruthLaneCount` / `groundTruthLaneWidthM`) or, on a pre-rebuild player, from the two recorded per-lane centre offsets
        (|selected − ego| when they differ, else 2 × |ego offset| — the two-lane geometry), else the 2 × 3.6 default."""
        rfo = vsd.get('roadFrameLateralOffset', vsd.get('road_frame_lateral_offset'))
        if rfo is None:
            return None
        try:
            rfo = float(rfo)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(rfo):
            return None
        ego = vsd.get('groundTruthEgoLaneIndex', vsd.get('ground_truth_ego_lane_index', 0))
        sel = vsd.get('groundTruthSelectedLaneIndex', vsd.get('ground_truth_selected_lane_index', ego))
        try:
            ego = int(ego or 0); sel = int(sel if sel is not None else ego)
        except (TypeError, ValueError):
            ego, sel = 0, 0
        n_raw = vsd.get('groundTruthLaneCount'); w_raw = vsd.get('groundTruthLaneWidthM')
        source = 'gt'
        try:
            n = int(n_raw or 0); w = float(w_raw or 0.0)
        except (TypeError, ValueError):
            n, w = 0, 0.0
        if n <= 0 or not (w > 0.0):
            source = 'derived'
            n = LANE_COUNT_DEFAULT
            ego_off = vsd.get('groundTruthEgoLaneCenterOffsetRoadFrame'); sel_off = vsd.get('groundTruthSelectedLaneCenterOffsetRoadFrame')
            try:
                ego_off = float(ego_off) if ego_off is not None else float('nan'); sel_off = float(sel_off) if sel_off is not None else float('nan')
            except (TypeError, ValueError):
                ego_off = sel_off = float('nan')
            if math.isfinite(ego_off) and math.isfinite(sel_off) and sel != ego and abs(sel_off - ego_off) > 0.05:
                w = abs(sel_off - ego_off)
            elif math.isfinite(ego_off) and abs(ego_off) > 0.05:
                w = 2.0 * abs(ego_off)
            else:
                w = LANE_WIDTH_FALLBACK_M; source = 'default'
        ego = min(max(ego, 0), n - 1)
        tgt = ego if target_lane_index is None else min(max(int(target_lane_index), 0), n - 1)
        perm = vsd.get('groundTruthLaneChangePermitted', vsd.get('ground_truth_lane_change_permitted', False))
        try:
            perm = bool(int(perm)) if not isinstance(perm, bool) else perm
        except (TypeError, ValueError):
            perm = False
        return LaneModel(lane_count=n, lane_width_m=w, ego_lane_index=ego, target_lane_index=tgt,
                         road_frame_lateral_offset_m=rfo, source=source, lane_change_permitted=perm)
