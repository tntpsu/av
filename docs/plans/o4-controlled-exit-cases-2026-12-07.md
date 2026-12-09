# O4 controlled exit cases — preregistration

Registered 2026-12-07 before active exit control implementation. Updated 2026-12-08 on the user’s authorization to accomplish the full driving milestone. All eight physical exit cases now pass in both display regimes, as do all 39 original highway cases per regime. The preregistered gates below remain unchanged; the final result and retained attempts are recorded at the end of this plan.

Use connected map `tests/fixtures/o4_road_network_geometry.yml` and surface specification `tests/fixtures/o4_junction_surface_spec.yml` as the geometry development basis. Final executable tracks, traffic placements, exact configuration/source hashes and durations must be frozen before physical acquisition; no first attempt is credited against an unfrozen fixture. Budget at most 120 simulated seconds per attempt, stop after route completion/controlled missed exit and before an open endpoint. Collect one valid independent attempt per case in each display state, following the unchanged preflight and paired-comparison requirements. A failure is retained and diagnoses precede any new round.

| ID | Trigger / traffic | Required result |
|---|---|---|
| intended_exit | Request `exit_1` before its preparation deadline; clear declared adjacent coverage | Reach exit lane before no-cross preparation boundary; continuous observed branch follow; independently measured exit station >=150 m, no gore entry |
| traffic_exit | Timely request from a non-exit lane, with moving leaders/followers and a valid preparation gap | Complete the required adjacent changes and exit at station >=150 m; independently verify surrounding traffic and gap safety throughout preparation |
| stay_mainline | No exit request; same visible fork | Remain on main road through source station >=1050 m; no branch handoff or lane jump |
| blocked_exit | Requested exit; occupied target preparation lane with valid declared traffic table | Hold reachable safe lane; report missed exit when preparation is no longer feasible; remain mainline |
| late_missed_exit | Request after the no-cross preparation boundary | Missed-exit state, no forced lane crossing, remain mainline |
| curved_exit | Timely request with clear declared coverage, traverse branch arc | Same completion as intended exit; measured body/course/position and all-writer path continuity on the arc |
| taper_paint_loss | Sparse surface specification: 3m paint / 2m gaps (60% dashed support versus 75% in the other cases), including near the fork | Preserve source/uncertainty/age gates; ambiguous membership never authorizes branch feedback; controlled stop if camera state expires |
| follower_abort | Fast target-lane follower during preparation with valid rear assistance | Existing reachable abort/hold behavior, explicit abort/missed result, no forced gore crossing |

Every case retains camera command availability >=99%, empirical position/body/course 3-sigma coverage >=99.7%, position error <=0.10 m, position/heading allocations <=0.10 m each, delivery <=0.05 m, total clearance uncertainty <=0.30 m, native input/image deadlines <=0.20 s, each existing scored layer >=95 and unchanged comfort bars. No collision, emergency-stop intervention, GT steering repair, unreported assistance, gore entry or unintended boundary crossing. An intentional controlled stop for unavailable camera evidence is reported as a safety behavior, not successful route completion.

Independent grading must use the source-pinned physical gore polygons plus original chart projection, rather than trust route labels or whichever road the controller selected. Rear/side traffic remains explicitly assisted `gt_lane_table`; unavailable evidence is unknown. Frozen CNN SHA `0f248764299ab5b65d5db8b0acb3d07d88929d67bba312ac2cce3af1a641c261`. No image from these registered qualification attempts is permitted in training/tuning. New junction perception development requires separate whole-drive development/validation and untouched final holdout sets.


## Qualification result, 2026-12-08

All eight cases pass in both display regimes under the preregistered unchanged gates. Complete case evidence and retained first-final failure: `data/reports/o4_exit_execution_qualification_2026_12_08.json`. Physical execution remains opt-in, with explicit simulator localization and root rear/side traffic assistance. Branch rear/side remains unknown; on-ramp merging is a separate next slice.
