# C31 inactive native control history

Source review before new captures found that the prior no-request lock still
could not provide the original OFF source audit. CarController copied/used
indication state only after EverRequested; AVBridge also omitted that history
unless an indication had been requested. The preserved 24-actor OFF diagnostic
confirms every native indication row is empty, including rows after the strict
60 s startup prefix. Changing a grader to accept missing moving history would
hide this gap; its existing requirements stay unchanged.

Only the explicit native no-request control now copies and records the actual
receive/copy/physics source with inactive indication fields. It uses the same
current source-availability, control-ownership and original deadline checks as
the existing indication path. Before the first real source, the exact native
startup default remains. EverRequested stays false; target=-1, side=0, event
count=0. Expiry and manual ownership loss remain unavailable. Reusing an identity
cannot renew its original deadline. Default and positive indication behavior,
physical controls, model bounds, scenarios, durations and graders are unchanged.

All 270 native cases pass with original XML/log/source pins. Seven strict Python
interop checks use the original native-emitted fresh, expired and startup
packets; missing identities and hidden/expired activity still fail. The prior
96 affected Python results remain under their original source hashes. The
superseded 1c33370f Mac run was intentionally stopped before changing source,
exit130; original partial logs and stop reason are preserved, with no readiness
credit. Its original private build/loaded probe and CI346 are historical only.

Fresh changed-native private build/loaded probe, full current Mac/isolated
timing/83goldens and exact-head CI remain pending. Then append all new raws to
development exclusions, freeze new eight-case inputs and run sequential350s
awake/asleep designs, stopping on the first functional failure. Full36+12
independent qualification stays separately frozen/scheduled overnight after
selective success. B05 response-aware traffic exits and remaining release
controls remain open before on-ramps, defaults or merge. No drive or model
qualification is claimed from these unit packets or diagnostic recordings.
