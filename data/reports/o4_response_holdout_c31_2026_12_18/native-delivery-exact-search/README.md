# C31 native delivery repair and matched response-off control

The retained 350 s awake failure measured 81.5330% moving camera-command
availability and failed its render/cadence gate. The complete objective remains
open. The pushed reader candidate 2b865475 has green CI345, 9,269 Mac Python
checks, four isolated timing checks plus the existing XPASS, and 83 goldens.
Those checks do not validate the native changes in this candidate.

A separately declared no-lane-change diagnostic preserves the road geometry,
24 actor parameters and Python/model inputs. Named timing identified about
295 ms per wall second in sampled road searches and another 30 ms in segment
queries. Inclusive nested regions must not be summed. The isolated exact-search
prototype raised render cadence from 51.695 to 59.194 Hz over the same 10–55 s
windows. Mean sampled and segment queries were respectively 102.06 and 66.81
times faster. This is diagnostic evidence, not the original positive departure
workload or a camera/exit qualification result.

TrackPath now indexes every original sample in conservative bounding boxes.
Queries retain the original binary32 distance arithmetic, earliest-index ties,
non-finite fallback and adjacent-segment projection. Public list mutations,
including edits that retain count or follow iterator exhaustion, invalidate the
geometry index. No observed vehicle state is cached. The final native suite
passes 263 cases, including exact legacy index/station parity on random grades,
curves, crossings, actual 8,001-point road and mutations. The 96 affected Python
contracts pass. Original first Python invocation used the unrelated main
checkout environment and failed collection on missing shapely; its log remains.

The original planned OFF control was invalid: its native startup guard rejected
the lane-change-enabled matched world, leaving zero actors. That raw, receipt
and validity addendum remain unchanged. The new explicit source-bound launcher
declaration AV_RESPONSE_NO_REQUEST_CONTROL=1 installs a native no-request lock.
It admits the exact authored positive world only with no experimental or
qualified owner and no signal probe. Before any command mutation it rejects
other targets, every indication/hold, route changes, qualification metadata,
teleports and ground-truth driving. The actual car and reporter also reject
direct signal/target injection, and the lock cannot be unbound. Ordinary
original-lane controls and their deadlines are unchanged. Missing declaration
still rejects reactive lane-change worlds; startup rejection now quits instead
of continuing with no traffic. This lock gives no maneuver or model authority.

All diagnostic attempts remain preserved. The first named positive prototype
correctly refused its absent native-tree stamp. The geometry prototype wrapper
reported native_ended_early during ordinary launcher teardown: both processes
exited 0, raw provenance ended at the original 60 s duration and the player
logged the explicit stack shutdown. Its original wrapper failure is retained;
the separate read-only addendum supports component-cost diagnosis only. No
qualifying receipt or unchanged retry was issued. All recorded actor rows in
the two separately declared no-lane-change diagnostics contain all 24 actors.

Next gates: fresh changed-native private player and loaded operating probe,
required full Mac/isolated timing/goldens and exact-head CI, append every new raw
to development exclusions, then new eight-case inputs and full preflight. Run
350 s awake/asleep designs sequentially, stopping at the first functional
failure. Full independent 36+12 qualification remains separately frozen and
scheduled overnight after selective success. Response-aware traffic exits,
remaining B05 release evidence and on-ramps retain their existing order. No
default promotion, merge or goal completion is claimed.
