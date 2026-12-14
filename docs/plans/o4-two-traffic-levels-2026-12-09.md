# Two additional traffic levels for simulated exits

**Last updated:** 2026-12-09 — implementation and targeted development contract.

## End goal

Add reproducible moderate and heavy traffic levels to the existing connected exit scene, demonstrate meaningful nearby traffic and reactive car following, and evaluate exit preparation, physical branch following and safe refusal with the unchanged production owners. Deliver labeled video of actual recorded interaction, measured density, preserved failed attempts, tests, documentation and a pushed review with exact-head CI. Earlier 108-case qualification remains evidence for its registered light/controlled cases; it does not establish these new levels or degraded paint.

Develop on `codex/exit-traffic-levels`, based on qualified main `d66c7b3`. Preserve the original checkout's unrelated files and all earlier recordings. Keep the separate on-ramp adviser PR unmerged. Do not change the CNN, gains, speed limits, source/freshness/covariance/comfort/scoring bars or traffic IDM constants to make a case pass.

## Levels and evidence

| Level | Declared surrounding cars | Desired traffic speed | Required nearby traffic |
|---|---:|---:|---|
| Existing light | 3 | Original fixture | Historical control; no dense-traffic claim |
| Moderate | 12, four per lane | 12 m/s followers,9 m/s platoon heads | At least four cars within 75 m longitudinally for at least half of moving preparation frames |
| Heavy | 24, eight per lane | 9 m/s followers,7.5 m/s platoon heads | At least ten cars within 75 m longitudinally for at least half of moving preparation frames |

All new actors use existing native IDM reaction with default parameters. They follow other actors and react when the ego body enters their lane. Check the complete recorded actor count/order, actual stations/speeds, reaction flags and observed leader kinds. Require observed actor-to-actor following and measurable response; positive insertion cases must also exercise a follower reacting to the ego. Merely configuring many distant or decorative cars does not satisfy either level. Report counts by lane, front/rear counts, actual gaps, speed distributions and reaction evidence.

Measure density over the original root-road preparation prefix before the first station >=700 m. Actor stations use the existing active reporting chart, so do not reinterpret post-handoff values as root coordinates. Require at least ten moving seconds in this interval, retaining every source-unavailable frame in source scoring. Check actor and ego spacing during that supported interval; existing whole-drive collision, pavement, physical-exit and safety diagnostics remain required throughout.

The final construction releases a stationary queue: ego and actors start0m/s, with an existing2m/s2 desired-speed ramp for traffic. Native IDM parameters remain at their original defaults. Positive moderate scenes explicitly declare130m center slots in lanes1/2; heavy positive/mainline scenes declare140m in lane2. The blocked scene keeps25m spacing. These are conditional available-slot demonstrations, not tight-gap insertion. The existing posted limit remains15m/s and production target remains unchanged. Earlier rolling and smaller-slot construction failures stay reported below.

## Registered development cases

1. Moderate exit: twelve reactive cars, ego starts in lane0 and must make both adjacent preparations before the boundary, then follow the physical exit.
2. Moderate mainline control: same scene without an exit request; continue on the mainline beside the junction.
3. Heavy exit with available slot: twenty-four reactive cars, ego starts in lane1, with one explicitly constructed insertion slot in lane2 and dense surrounding flow. Demonstrate useful insertion and physical exit rather than always waiting.
4. Heavy blocked exit: twenty-four reactive cars with the target lane occupied by a tight moving platoon. Observe an unsafe target gap and safely miss the exit without an unsafe commitment or forced gore crossing. If the prospective scene does not actually sustain the registered blocked condition, report the construction failure; never relabel a successful exit as a safe-refusal pass.
5. Heavy mainline control: heavy available-slot scene without an exit request; retain valid mainline behavior.
6. Original light traffic exit: unchanged source-track control.

The machine-readable traffic registry owns actor counts, level thresholds, cases, durations and expected outcomes. Track YAMLs own initial actor placements/profiles; exported manifests bind actual map/track/surface identity. Do not alter a case or expected outcome after acquisition to turn a functional failure into a pass.

## Acceptance and sequence

1. Check fixture construction, collision-free initial spacing, lane occupancy and explicit IDM behavior. Implement independent recorded-density/reaction grading, source binding and adversarial tests before native captures.
2. Reuse unchanged native producer/player only after matching source dependencies and build stamp; pin the actual model, code/configuration, scenario registry/tracks, maps, assets, runner and grader prospectively. A new player build is required only if native source changes.
3. Run one awake development capture per new exit/negative plus a light control first. Capture sequentially, with no competing tests/builds/analysis/video/browser interaction. Preserve every first attempt. Assess after acquisition stops and diagnose failures before changing a candidate. Bound construction/implementation rounds to three; relevant source changes invalidate affected evidence.
4. After affected checks pass, cover all six cases awake/asleep (twelve targeted cells), reusing source-valid first captures where allowed. This is targeted development qualification, not a new complete original-road milestone. Keep the separately scheduled full-matrix policy; do not automatically run all39×two cases during daytime design.
5. Require existing physical/source/clock/accuracy/covariance/comfort/scoring gates, >=99% moving camera-command availability and >=99.7% empirical uncertainty coverage, plus the new density/reaction conditions. A heavy scene that loses camera eligibility is a reported failure/controlled-unavailability finding, never evidence for successful heavy-traffic exit capability.
6. Run focused route/lane-change/traffic/geometry/source checks, required full Python/isolated timing before publication, and native tests if native code changes. Keep the existing 129 native dependency pins when reusing the qualified player. New CLI work includes a same-commit runbook entry.
7. Export labeled front/overhead clips only after captures stop, selecting visible interactions from measured passing clips. Label the count and traffic level accurately; never describe these fixed-lane reactive actors as validated cut-in or general unpredictable traffic. Correct the earlier sparse-dash/faded-paint wording in current coverage notes without changing historical criteria or results.
8. Update current plans and memory, commit owned changes and a verified improvement lesson, push the isolated branch and verify exact-head CI. Full release or original-road qualification after any shared controller/observer change remains a separate frozen campaign.

## Limits

Traffic actors and rear/side knowledge remain explicit simulator assistance. Actors react longitudinally in fixed lanes; arbitrary cut-ins, multi-agent lane selection and branch rear/side sensing are not established. No new on-ramp authority, faded-paint capability or all-weather/real-road claim follows. Keep physical success separate from safe refusal, scene construction validity and presentation.

## First functional candidate and next candidate

The first source-valid awake moderate, heavy, blocked and light drives are retained under the external round2-private plan. Both new density levels pass density/reactivity criteria, but requested exits fail; rolling-start lint, source availability and station uncertainty also fail. The light control fails at the first committed lane change: its estimated station briefly revises below the commit station and the reference incorrectly falls through to the target-lane center, jumping3.6m and triggering the emergency stop.

Candidate2 fixes this shared reference boundary: a committed path keeps its origin and matched derivatives before its start under a station revision, then resumes the original profile, with the original completion semantics. Six regression cases reproduce the defect, including abort derivatives. Validate the unchanged light control first, then assess new traffic cases. Expand shared path/source/harness checks and retain full original-road qualification as pending for this changed writer. Do not change scene geometry, densities, expected outcomes or safety/perception gates to relabel the failed first candidate.

The acquisition launcher also implicitly rebuilt the previously frozen archive before its first interrupted run. Two of seven changed files were recovered exactly; five original binary/data/signature files remain unavailable. Historical recordings, source and original pins are untouched; the archived app cannot be claimed byte-identical or replayable. Preserve the incident receipt and rebuilt app. All subsequent acquisition uses an isolated private player, explicit build skipping, a clean native-tree/stamp preflight and prospectively pinned producer bytes.

### Prospectively revised queue construction

Before the next traffic acquisition, replace the unsupported rolling start with a stationary queue release. Ego starts0m/s. Every actor starts0m/s with the existing accel_at_time desired-speed ramp at2m/s2 (also preserves the default native IDM max acceleration2); other IDM parameters remain unchanged. The three frontmost platoon heads have terminal desired speed9moderate/6heavy; following actors desire12/9. This creates a braking/following wave without spawning moving followers behind a parked ego. Actor stations, counts, insertion slot, requested outcomes, durations and all acceptance bars remain unchanged. Candidate1 rolling recordings stay failed, with no rolling-mode qualification claim. Candidate2 light control passes with the path-origin fix; the queue scenes get a new frozen plan and fresh captures.

### Candidate3: explicit available-slot construction

Candidate2 passes source/uncertainty/comfort/density and the light control, but moderate makes only one preparation, heavy cannot change below the existing minimum maneuver speed, and blocked reaches1036m by120s instead of the existing1050m outcome. Keep all three NOT_MET verdicts. For the final bounded candidate, prospectively construct the positive-condition gaps: moderate lane1/lane2 initial center slot130m; heavy lane2 slot140m. Other actors still occupy all three lanes and must satisfy the unchanged measured nearby thresholds. Set heavy platoon heads7.5m/s (following actors still desire9) to keep this positive construction above the unchanged6m/s lane-change floor; apply the same heavy flow to the blocked/mainline controls, with blocked target spacings still25m. Counts, geometry, durations, outcomes and all gates stay fixed.

These positive fixtures demonstrate exits with deliberately large insertion slots amid surrounding traffic. They do not demonstrate tight-gap insertion, arbitrary traffic, cut-ins or queued traffic below the planner's minimum speed. Stop after this final candidate and report any remaining functional gaps; do not keep reshaping scenes until the campaign appears green. A shared writer changed, so original-road release qualification remains separately pending.

## Verified targeted result

All12 final cases pass across awake/asleep acquisition: both available-slot exits, heavy blocked refusal, both density mainline controls and the unchanged light exit. Source pins are intact. All four positive exits independently show native exit-lane followers braking for at least1.18seconds while the ego body overlaps that lane. Minimum moving native camera-command availability99.6852046%, every empirical3sigma dimension100%, minimum scored layer98.8910999, maximum lateral estimation error0.02949753m. Full Python7,302pass/16skip/8xfail, isolated timing4pass+existingXPASS. No native source/model/configuration/gain/limit change. Prior44native tests are reused only as unchanged-source evidence; the private rebuilt producer has fresh targeted physical checks.

The89second front/overhead montage includes moderate preparation and exit, genuinely tight heavy blocked flow, and the heavy available-slot exit, with speed/maneuver labels and explicit slot sizes. It is actual recorded footage, not additional qualification evidence. All12new raw recordings are published as independent APFS clones. All108historical qualifying recordings remain byte-identical. Interrupted and functional failures remain in the evidence bundle.

Targeted driving checks are complete. Shared-writer original-road release qualification and exact-final-head CI are distinct remaining gates; exact-head CI is verified in an external publication receipt. This branch remains for review, with no merge or default rollout. The five unrecovered original app files remain an explicit archival limitation.
