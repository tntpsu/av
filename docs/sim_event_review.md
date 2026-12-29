# Replay a highway encounter from a development recording

The offline review tool turns four registered C33 design drives into a catalog of encounters. Each entry leads back to the original camera footage, controller outputs, observed actor response and recorded reasons for the maneuver. All four drives share a development-review lineage. Keep them together and outside model training and independent qualification.

From the repository root, with the project's Python environment active and the recording SSD mounted, run:

```sh
python -m tools.sim_event_catalog inventory
python -m tools.sim_event_catalog mine --output catalog.json
python -m tools.sim_event_catalog replay catalog.json EVENT_ID --output replay-directory --video
```

Choose an ID from the catalog's `events` list. Use a new output name each time. The optional `--case CASE_ID` on `mine` selects one registered episode. To read the same archived bytes at a different location, pass `--captures PATH` before the command. The layout below that root follows the original capture set. Mining reads only the registered design files and writes one JSON file. Replay exports the selected trace and, when requested, a front-camera MP4 with speed and maneuver labels. A completed replay contains `complete.json`. An interrupted export may leave an incomplete directory.

## Reading an event

- **Actor response started** marks the first observed transition of a response-capable actor from idle to a nonzero response phase. The numeric actor ID comes from the recorded simulator observation for that vehicle epoch. The clip title identifies the registered response actor. It does not identify an object in camera pixels or establish that actor caused a maneuver.
- **Lane change started** and **lane change abort** mark entry into the controller's changing and abort states. Read `decision.maneuver_reason` and `decision.return_reason` at the trigger row for the controller's account. A missing or differently timed decision is marked unavailable. Physical completion and root cause need independent evidence.
- **Lane keeping control** is an eight-second comparison sampled from disjoint eligible windows with moving ego, traffic present, no target-lane indication, idle observed response and continuous lane keeping. The catalog gives the sample's selection probability for that episode. These deliberately selected comparisons cannot estimate real-world event prevalence.

The catalog retains up to 20 seconds on either side of a trigger. Overlapping windows are merged when the resulting span fits 60 seconds. Gaps and source discontinuities bound the context. Each trigger stores the original row, physics time, playback time and vehicle and camera frame identities. In `trace.json`, `actors` contains the response-capable subset of the declared total `actor_count`. The speed, station, phase and role are simulator-assisted. Steering, throttle and brake are recorded controller outputs. Camera and vehicle clocks are recorded separately.

## Source and replay checks

The versioned registry positively identifies eligible recording content and its original development acquisition and design assessment. Missing registration, changed bytes, conflicting partitions and known independent hashes fail before event extraction. Every unlisted source is ineligible, including earlier or future holdouts absent from the explicit deny list. An archive mount or a file name alone cannot grant admission.

Replay reopens the registered source, verifies its full recording checksum, runs the detector again and compares both the catalog entry and the selected sample trace. A saved movie uses the existing drive exporter and needs FFmpeg. It requires a saved front-camera frame at the start and coverage through the window. The tool never starts a simulator or restores controller state. The state simulation below can separately reproduce the traffic actor’s response from the initial conditions.

For focused checks, run `python -m pytest tests/test_sim_event_catalog.py tests/test_drive_video.py tests/test_physics_clock.py tests/test_driver_response_contract.py`.

## Run the same encounter with a different driver policy

Select an actor-response onset from the ahead-departure, behind-recovery or coupled-keep development recording. Run the experiment from the repository root, supplying the original case directory that contains its registered validation, activation and departure JSON files.

```sh
python -m tools.sim_event_experiment catalog.json EVENT_ID \
  --case-dir PATH_TO_ORIGINAL_CASE --output experiment.json
```

The tool verifies the catalog against the raw recording, checks the embedded track and case files against their registered checksums, then constructs a fresh fixed-lane traffic simulation for each run. All 24 vehicles start at their declared stations. Our car starts at rest. Traffic uses the scenario's constant initial driving speeds. The geometry of the new encounter determines when a lane indication starts. The recorded onset time and subsequent actor speeds are used only for comparison.

Four runs share the initial conditions and deterministic inputs. Two use the original response policy to check repeatability. A third switches the responding actor between opening and closing the gap. In the fourth, that actor ignores the same indication. The report retains each result checksum, actor and ego samples, simulated signal time, recorded first observed response, signed speed change at eight seconds, code identity and source lineage. A comparison that fails its checks is saved with a nonzero exit status.

The experiment measures whether the actor responds in the same relative position and changes speed in the same direction. The 0.25 m/s minimum change comes from the existing component test. It reports timing and speed differences directly. The model uses the development harness's signal selection, nominal 20 ms steps, radar and longitudinal controllers, and a point-mass model for ego. It holds ego in its lane. Evaluating camera feedback, the actual signal delivery time, or the car's decision to enter the exit lane requires a separate Unity simulation.
