# Explicit unlocked-console evidence — December 23, 2026

The user unlocked the Mac for the two awake drives. The original parser still
waits because macOS omits `CGSSessionScreenIsLocked` after unlock. The same actual
IORegistry sample supplies explicit `IOConsoleLocked=false`, a unique matching
on-console UID and `kCGSessionLoginDoneKey=true`. The original parser rejects it;
the corrected parser recognizes that explicit unlocked state. No absent field is
assumed false, authentication is not attempted and security settings are untouched.

The Root flag is accepted only from the same container as the current console
users, with one unambiguous current login. Malformed flags, missing identity,
unfinished login and unrelated Root evidence remain unavailable. Either explicit
true marker denies awake admission, including screen-saver/password-grace states.
Existing per-session boolean evidence remains supported.

All 106 affected checks pass, including 18 new flag/identity/grace-state cases.
The actual live comparison is retained in `actual-console.json`; original targeted
output is in `tests.log`. All 64 numerical model/runtime sources and native inputs
remain unchanged. Full corrected-source Mac checks and exact-head CI are pending
at this source commit. Native 275 and valid eight-design evidence retain their
original source scope; a parser check is not driving or model qualification.

The old four-drive worker had zero attempts and no capture directory. It was
retired while waiting, with its original registration and interruption retained.
A new checked-source acquisition must run the original full 350-second recovery
and departure checks in awake and asleep modes, stopping on first failure. Jump
Desktop stays connected through the awake checks and disconnects before asleep.
No source, render, camera, uncertainty, physical, comfort or scoring gate changes.

The independent 48-drive campaign still requires four actual new passes before
installation, followed by the genuine matching receipt, current traffic exits and
full B05 release. Existing nightly jobs, protected windows and overnight 8 a.m.
capture cutoff remain unchanged. Actor/rear/side state remains simulator assistance.
