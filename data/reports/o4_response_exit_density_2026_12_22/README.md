# Traffic-exit density input correction — 2026-12-22

The traffic-exit goal remains open. Parent source `ca23f51d` passes full Mac
9,841 checks, four timing checks plus the existing XPASS, and 83 golden checks and every exact-tree CI370 step
(9,555 Linux passes). Original terminal logs and tested full-tree proof are retained.
The expired first observer was not a workflow failure; collection resumed the
same original workflow 51242834463, first attempt, without rerunning CI.

The first prospective exit worlds pass native parsing and contain 24 actors, but
their initial 12 cars within 75 m geometrically are only eight definitely nearby under
the existing 1 m projection bound. They have no nearby own-lane car. They cannot
be treated as established heavy-traffic inputs. Their original files, native
parse passes and explicit no-driving/no-density claims remain retained.

The corrected worlds retain every actor, traffic/20 as the same target-lane
blocker, unchanged constant-base-9/IDM/response bounds and the 3,100 m root. Nearby
own-lane lead/follower traffic supplies the missing necessary stimulus. There
are 10 definitely nearby initial actors across all three lanes, with 20 m minimum
initial same-lane body clearance. Actual evolving density is still unproven.

The old template starts at 300 m with decision/cutoff 700 m; the new world starts
at 1,000 m with decision 1,400 m. Translate the existing 400 m measurement extent by
700 m. Do not reuse the legacy absolute 700 m cutoff, which precedes the new start.
The original registry and every numeric density/interaction threshold remain
unchanged. Original flow/head speed fields describe older fixture construction;
the new model domain still requires all 24 constant-base-9 actors.

All 74 affected checks pass, including actual observation-consumer compatibility,
unchanged heavy thresholds, coordinate extent, conservative nearby-boundary
semantics and rejection of the earlier adjacent-only stimulus. The full corrected
source Mac/CI and native input checks remain pending at this source commit.

A separate no-signal nominal component diagnostic uses freshly constructed
production ACC/PID/radar owners, the unchanged point-mass/IDM models, fixed 20 ms
model/40 ms controller steps and sampled 1 m traffic station. All 24 actors begin at
9 m/s and ego at 0. The modeled root preparation lasts 43.96 moving seconds:
94.313% definite-nearby frame/time fraction,100% all-lane presence and 19 actors
exercising the original response threshold. Minimum modeled pair clearance under
the existing station bound is 18.5 m; minimum ego-led acceleration is-0.369 m/s2;
there is no modeled estop. The original numeric trajectories and helper are kept
beside `model-probe.json`. This diagnostic omits native ego physics, camera,
source transport, actual indication, lateral motion and exit execution.

No HDF drive, enabled config, native qualification or independent receipt is
issued. No actual moving density, useful blocked opportunity, same-car passage,
timely admission, exit, refusal/recovery or genuine own-lane follower hazard is
proven. Source/model/controller/default/numeric gates remain unchanged; all 64
model/runtime source hashes match the frozen driving source.

The four fresh 350 s awake/asleep drives on frozen `1c490b4e` still wait for user
unlock/remote disconnect. They must pass before the independent 48-drive job installs.
Only the real matching receipt permits enabled response-aware exit integration.
Preserve all 118 original release rows/comparison arms, every earlier failure,
and the remaining follower/threat/multi-lane/curved families. Existing nightly
jobs, protected window and 08:00 overnight capture cutoff remain unchanged.

Traffic identity and motion remain declared simulator assistance; no rear or side sensors are added.
