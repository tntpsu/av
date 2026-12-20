# C31 readiness and source alignment

This is a source/geometry readiness analysis, not an independent qualification or native execution result. The complete C30 design/publication is frozen in its own checkouts with green CI336.

The reports record the native serialized fallback before/after alignment to the already declared 13 m/s source/domain, exact original full-horizon clearance distances, and the proposed 48 case blueprint (36 required keys plus 12 coupled keep cases). No original clearance/error gate changes, model command vote, new native build/probe or C31 drive is claimed. The old 10 m/s native operating probe does not validate the changed 13 m/s candidate.

The new candidate's only driving-input edit so far is CarPrefab.maxSpeed 10→13. Positive road limits still choose the effective clamp through unchanged CarController code. Fresh native tests/build/probe and the rest of the qualification pipeline remain pending. See the [full plan](../../../docs/plans/response-holdout-c31-2026-12-18.md).

Current implementation: [independent-data registration](registration/README.md) and [matching native qualification gate](native-gate/README.md). The original readiness reports retain their earlier source pins and are not current qualification or an acquisition freeze.
