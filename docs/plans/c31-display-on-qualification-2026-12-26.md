# B05 / C31 — qualification with the display on

**Last updated:** 2026-12-27 — operating-profile implementation candidate. Previous: 2026-12-26 — user-authorized display-on scope.

Status: **operating-profile candidate implemented; complete validation and qualification pending**.
[Implementation and native evidence](../../data/reports/o4_display_on_runtime_2026_12_27/README.md). The user
disabled automatic display sleep/locking, requested deferring screen-off checks,
and asked to update qualification accordingly. This prospectively narrows B05's
supported operating conditions; it does not mark omitted tests as passing.

## End goal and supported conditions

Complete coordinated simulator traffic exits at current speeds with the physical
display on, the current user's console unlocked, the pinned display-synchronized
player, and the existing qualified camera/source/timing conditions. A useful
opportunity leads to timely lane preparation and a physical exit; an unsafe or
unavailable opportunity leads to safe refusal, mainline continuation or the
existing qualified recovery. B06 on-ramps follows B05. B12 higher speeds remains
separate. Keep the existing 13 m/s ego operating ceiling and all road limits;
this plan authorizes no speed increase or universal 60 fps claim.

Call the new profile `b05_current_speed_display_on_v1`. It excludes display-off,
locked-console, unsupported display/topology/clock and degraded-timing operation.
Disabled automatic sleep is an operator setting, not proof that these conditions
cannot occur. Verify the supported conditions from actual observations throughout
each capture and wherever new coordinated admission is allowed. Keep the current
awake cadence classifier and numeric bars unchanged.

The numerical predictor, all open/hold/close hypotheses, source/error bounds,
full 12 s horizons, body separation, current-gap confirmation, braking, perception,
uncertainty, comfort and scoring gates remain unchanged. Camera-supported lane
feedback, mapped own station and simulator GT traffic assistance remain explicit;
this is not rear/side-sensor or real-road qualification.

## What changes, and what remains pending

| Evidence or campaign | Display-on plan | Credit boundary |
|---|---|---|
| Current targeted designs | Four awake cases: behind recovery, ahead departure, coupled keep, off/no-request | All four pass on frozen `5bc697a890672eb2cbcfcabad72d1cea6be7107f`; retain their exact source scope |
| Current four asleep designs | Deferred; idle launcher stopped and disabled before any asleep capture | Zero asleep passes; do not restart the retained stopped campaign unchanged |
| Independent response qualification | 18 core + 6 coupled = **24 fresh awake whole drives** | Replaces the planned 36 core + 12 coupled two-regime campaign only for the new profile |
| Existing broader release inventory | **59 awake rows**: 39 regression, 8 exit, 10 comparison-arm, 2 probe | All existing awake arms/durations retained; 59 asleep rows remain deferred |
| New coordination families | Every existing causal/preparation family, awake | Additional exact cases/comparisons must be registered before capture; 59 is not the final release total |
| Screen-off support | Outside this milestone's supported profile | Requires a future prospective extension and its own evidence |

The [coverage plan](../../data/reports/o4_display_on_qualification_plan_2026_12_26/coverage-plan.json)
enumerates all 24 required response keys and maps all 118 historical release rows
to either the 59 retained awake rows or 59 deferred asleep rows. It is planning
data, not an executable registration, acquisition permission or model receipt.
The original inventories, registrations, failures and stopped launchers remain
unaltered. Older two-regime requirements in historical checkpoints describe that
original scope; this plan owns the newly authorized display dimension only.

## 1. Implement the explicit operating-profile boundary

Before freezing new independent data, add the profile to registration, collector,
qualification receipt and both Python/native admission. Bind it to the exact
source, model/configuration, player, native operating inputs, display/clock
contract and complete required coverage. Keep legacy receipt readers strict:
current `driver_response_holdout_qualification_v2` evidence still needs its full
two-regime coverage. Use a separately versioned scoped contract; never make a
24-case receipt look like an old 48-case result or globally delete asleep checks.

Reject absent, unknown, altered, broader or mismatched profile/receipt identity.
An awake-only receipt cannot grant display-off authority. Defaults remain off;
no missing receipt may fall through to unqualified coordinated admission.

Check physical display/console/clock support before a new coordinated maneuver.
On lost or uncertain support, prohibit new coordinated admission and preserve
the existing active-maneuver/safety owner. Define and test the continuation,
reachable recovery or stop path; do not drop steering or invent a forced abort
because the display guard changed. If fresh inputs cannot support that path,
the existing stale-input/native safety policy must own the response. The profile
cannot be released until this handoff is demonstrated in the relevant harness.
Capture validity monitoring alone is not a runtime safety implementation.

Use deterministic harness fault injection for display-off, console lock, missing
observations, topology/clock changes, timing/freshness loss, expired receipts and
restoration, including during an active maneuver. No deliberate physical
screen-off drive is required by this profile. Restoration must require fresh
valid source/admission evidence; it must not revive an expired command or receipt.

## 2. Complete affected code checks and selective awake designs

Implement the scoped reader/collector/runtime boundary before the independent
freeze so installing its eventual matching receipt does not change the producer.
Exercise malformed/missing/foreign scope, incomplete or duplicate coverage,
cross-regime receipt use, old/development raw reuse, native/Python disagreement,
changed source/configuration, defaults/off and rollback in affected tests.
Run the repository-required Python, isolated timing, scoring/comfort, affected
native/build/probe checks and exact-tree CI for actual executable changes.

The four current awake reports are source-bound development evidence, not
independent holdouts. They contain 158,718 correlated positive future comparisons
with zero original-envelope violations; the off/no-request case separately proves
absence and earns no forecast count. Preserve the complete reports and hashes.
They do not establish a display-loss runtime guard or statistical independence.

Audit evidence reuse against the new candidate's actual relevant source and
acquisition pins. Documentation alone requires no driving rerun. If scope/admission
implementation changes those pins, prospectively register fresh affected awake
designs with new IDs at the original 350 s durations; do not silently transfer
the four old passes. Start with the changed behavior, its negatives and keep/off
controls, expanding only when shared changes warrant it. Preserve the old STOP
and every failure. No unchanged functional retry is permitted.

## 3. Freeze and run the 24 independent awake drives separately overnight

| Set | Display | Truth response | Initial applied-episode role | Executed trajectory | Required drives |
|---|---|---|---|---|---:|
| Core | awake | open / hold / close | ahead / behind | keep / departure / recovery | 18 |
| Coupled | awake | open / hold / close | ahead / behind | keep with actual following and changing ego speed | 6 |

Retain all 24-actor registries, responder identity, physical world mechanisms,
actual accepted/applied indications, independent first-source/role selection,
physical departure/return and settling proofs. All actors remain continuously
present. Keep original 350 s whole-drive durations and complete 12 s future
coverage. Mode labels, actor presence or a passing component simulation do not
substitute for observed mechanisms. Require every registered case to pass;
one missing or failed core/coupled case prevents the receipt.

Generate a new prospective registration, case IDs, source bundles and complete
development-exclusion ledger before acquisition. Include all current awake
designs and previous failed/invalid/diagnostic recordings in the exclusion ledger.
No old raw file is relabeled into this campaign. Pin exact helpers, graders,
assets, operating profile, durations and the matching preinstalled receipt reader.

Reserve 4 GiB per case plus the unchanged 15 GiB free floor: **111 GiB at full
24-case admission**, subject to the actual SSD UUID and before/after/live checks.
This is not a reservation for the later release matrix. No cleanup/deletion is
authorized by this plan. Recalculate capacity from actual free space at admission.

Run sequential captures in a separately saved overnight job, 20:00–08:00
America/New_York, with the strict 08:00 capture cutoff and existing 01:30–05:30
jobs protected. Keep the full 1,900 s per-case admission/watchdog allowance;
resume only untouched cases in the immutable matrix. Keep the display on and
console unlocked, using owned awake assertions rather than changing user settings.
Jump disconnection is not required solely for a removed asleep arm; all existing
remote/display-interaction and exclusive-host acquisition rules still apply.
No tests, builds, heavy analysis, encoding or competing screen use during capture.
Stop at the first functional failure and retain original raw/reports. Register
environment-only replacements prospectively under the existing rules.

## 4. Bind the matching receipt and demonstrate current traffic exits

Only after all 24 holdouts pass may the scoped receipt enable the matching frozen
runtime's supported admission. Verify native/Python parity, receipt/profile
identity, off/default/rollback, and command provenance before new enabled driving.

Prospectively bind awake cases for all 12 existing coordination families:
blocked initial target lane with useful pre-window opportunity; identical-world
feature-off comparison; current-gap-safe but future-unsafe evolution; fast target
rear car; genuine own-lane follower constraining slowdown; actual post-commit
recovery; blocked platoon; late request; available gap; no request/mainline;
multi-lane preparation parity; curved preparation parity. Retain relevant paired
arms. Declare supported new admission versus unchanged-owner parity before runs.

For positive exits, prove the same initially blocking car actually passes while
ego slows/matches, then commit at the first complete eligible opportunity after
the existing confirmation and physically take the exit. Preserve traffic-density
and lane-placement gates; a disappearing actor or traffic confined to the left
cannot earn a blocked heavy-traffic claim. Measure unnecessary waiting from the
already specified complete-candidate eligibility origin, not an instantaneous
gap. Unsafe cases must demonstrate the appropriate refusal/continuation/recovery;
safe avoidance is not evidence that post-commit recovery was exercised.

## 5. Complete the scoped broader release and publish

Build the new release registration from all 59 retained awake inventory rows,
plus precisely registered awake coordination additions. Preserve all ten existing
comparison arms, both probes, case durations, non-display conditions and numeric
gates. Historical absolute paths/player apps are inventory references only:
export current assets and use the new pinned private player/distinct backup.
Never halve counts without the explicit row mapping or delete a difficult family.
Freeze the final complete count and expected outcome per case before that run.

Require the complete applicable release, runtime/default/rollback checks,
published source-bound raw/receipts/failures, explicit simulator assistance and
exact-final-head CI. Report the result as **B05 qualified for
`b05_current_speed_display_on_v1`**, only when all those requirements pass.
Keep `driving_release_complete: false` until then. Screen-off/locked operation,
higher speeds and on-ramps receive no credit from that statement.

## Immediate next implementation step

The isolated candidate implements the scoped receipt, live admission/safety
handoff and original-row operating-support audit. Complete its remaining code/CI
checks and new source-bound private build/probe, then prospectively register four
fresh awake designs. The new native/model-source identity prevents transferring
the four historical 5bc passes to this candidate.
The old waiting-for-Jump dependency is retired for this new scope. Neither this
plan edit nor its inventory mapping starts a capture, installs a job, changes a
runtime default or completes B05.

## Connected-host preflight correction (2026-12-27)

The requested Jump-present setup has not passed: the original current player
measures31.58584renderHz with camera/native support PASS. Actual display60Hz;
whole-Root host API copying costs7.8245ms median. A separate console-property
candidate preserves typed/current lock/login checks, adds double-read coherence
and passes315native tests. Connected whole-player cadence, full candidate checks
and new private build remain pending. Do not remove the acquisition guard until
a source/player-bound connected preflight actually passes. All original numeric
criteria, raw failures and qualification requirements remain unchanged.
