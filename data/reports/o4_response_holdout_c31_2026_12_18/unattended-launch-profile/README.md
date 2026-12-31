# Unattended launch diagnosis, 2026-12-21

The original corrected-entrypoint candidate passed full Mac checks and CI367.
Its first independent 350-second sleeping drive acquired a complete original raw,
but made no meaningful progress: 7.37 Hz, zero moving rows and no applied signal.
It stopped for review; 0/48 qualified, 47 unrun. Preserve that STOP and raw.

A prospectively saved 120-second development A/B/A changed only the launchd
resource classification. Standard/Interactive/Standard produced 8.30/23.17/8.08
Hz; median native render times were 66.62/18.22/73.10 ms. Median perception work
stayed around 10 ms. The reversal supports a launch environment cause.
All three clips woke at native player startup and are display-invalid. They earn
no sleeping, whole-road or independent qualification credit.

The candidate explicitly installs and verifies `ProcessType=Interactive`, the
complete service arguments/environment, and the current actual launchd PID/class.
Verification runs before freezing and before each independent capture.
Sleeping acquisition now finishes display wake before launching the player,
waits for two advancing native front camera frames, sleeps every online display,
and writes original power/startup witnesses before starting the controller or
recorder. The grader checks original HDF clocks against that marker. No recorded
driving is trimmed; full 350-second drives and every original gate remain.

An actual non-driving probe verified native initialization, advancing camera,
and 12 seconds continuously asleep with no wakes/interactions. The first two
probe errors are retained. No controller/recorder ran in that probe. The current
helper additionally validates the original witness and HDF clocks; fresh real
driving checks are required before unattended qualification is requeued.

`originals-inventory.json` binds 336 preserved original diagnostic files,
compressed byte-for-byte, and external raw hashes. `diagnosis.json` records the
measured comparison and its limits. The original failed independent case and
all diagnostic recordings must enter the development ledger; fresh independent
IDs retain all 36 core plus 12 coupled coverage keys and existing world assets.

The perception model, numerical controller/response sources and native tree are
unchanged. The eight earlier design passes remain evidence for their frozen
source, not qualification of these launch changes. Full candidate Mac/CI and
targeted full-duration awake/asleep drives remain pending at this source commit.
B05 and B06 are open; this report issues no model or driving release.
