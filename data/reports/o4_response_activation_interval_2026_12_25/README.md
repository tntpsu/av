# Application-epoch response geometry: diagnostic evidence

Original source: `0f43939bd559c4b7d4330b4707aea7ab203663ad`.
Original case: `c31power20261224r1_awake_behind_recovery`.
Original result: **NOT_MET**, zero completed forecasts, no independent credit.

The complete original recording remains on the SSD:
`/Volumes/KINGSTON/AV/captures/c31-power-log-design-20261224-r1/c31power20261224r1_awake_behind_recovery/recordings/recording_20261224_053015.h5`.
Its SHA-256 is
`f96098d3e331c8d93c0e4d7dc3ec349167d37eba86ba725891248b8a03304216`.
The original acquisition receipt reports valid acquisition, zero wakes and zero
external display interactions. Physical/source/return diagnostics pass; none
substitutes for missing prediction coverage.

- [Original reproduction](original-reproduction.json) binds the exact original
  history rejection, raw identity and two camera-row indices.
- [Original whole-case report](original-design-report.json) retains the failure.
- [Original prediction report](original-prediction-report.json) retains the zero
  forecasts and zero scored future points; zero violations is not a success.
- [Original physical return assessment](original-physical-return-assessment.json)
  separately records the demonstrated return.
- [Extracted source regression](../../../tests/fixtures/response_activation_application_20261224.json)
  contains only the two original raw/camera decision inputs and domain. It is
  development data, not an independent drive or synthetic replacement recording.

The candidate intersects speed/position enclosures at the already received native
application epoch. All 159 focused checks pass, including 16 new contracts and an
independent Decimal integration oracle over 2,400 varying-speed paths. The first
extra test run had one enum-assertion error; its original log remains in the local
diagnostic directory together with the corrected passing run. All original
uncertainty/source/range/clock/error/comfort gates and all three hypotheses remain.

Local complete logs are retained in
`c31-response-activation-diagnosis-20261225-r1` in the task workspace. Native build
inputs are unchanged, but the model source changes; this candidate still needs
full Mac/CI checks, fresh awake/asleep design drives and separate independent
qualification. No model receipt, exit release or B05 completion is issued here.

[Correction plan and remaining milestone requirements](../../../docs/plans/c31-response-activation-interval-2026-12-25.md).
