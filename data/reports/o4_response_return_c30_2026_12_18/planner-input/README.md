# C30 internal cancellation input — development checkpoint

The active lane-change planner now has an optional explicit purpose-withdrawal input. It is bound to the exact current time, station, speed, physical/target/origin lanes, geometry, original feedback deadline and departure path. The input datatype does not verify native/camera/experiment permission: a runtime source verifier must do that before populating it. No runtime currently populates this field, and it defaults to None.

A current reachable withdrawal uses the existing reachable-set/two-phase return owner and tracking/progress guards. It has the distinct cancelled_by_request reason and request identity. A real unsafe-follower/leader condition retains the original safety-abort reason and priority. A late/unreachable withdrawal preserves continuation. Stale, mismatched, malformed and unsupported rollback-policy requests produce identical ordinary continuation. There is no new wait, speed writer, controller or configuration knob.

The original positional decision constructor retains its timing-field meaning; Boolean epochs cannot alias numeric source times. The initial prototype's NaN comparison test failure and both contract-test failures are retained in the workspace logs, followed by corrected-source checks. They were development tests; no native attempt was made or reclassified.

The measured-source foundation is frozen at54ad8f4/draftPR35 and passes exact-headCI330 in every required step. This checkpoint adds only the internal planner primitive. Source verification, actual request/acceptance recording, ordinary-comfort cancellation scoring and fresh awake/asleep physical return are NOT implemented or qualified here. Source hashes/labels alone must never remove a scoring failure or grant permission.

Simulation scope remains explicit: actual simulator camera images plus ideal scalar simulator GNSS/map-station assistance, simulated own speed/gyro/wheel/gravity, and complete simulator/GT traffic coverage. No new real rear/side sensor or real-road qualification follows. Native inputs remain unchanged, and no player was launched.

Final local checks: 8,544 full Python passes, 16 skips, eight known xfails; four isolated timing passes plus the existing XPASS; 83 unchanged golden scoring/comfort/witness passes. The final focused planner suite has 120 passes. Counts overlap and are not independent driving trials. [Source pins and log hashes](local-validation.json). Runtime integration, physical driving and final integration-head CI remain pending.
