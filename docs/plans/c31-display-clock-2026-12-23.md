# C31 physical-display pacing experiment

End goal: obtain the existing awake render cadence on the physical 1080p/60 Hz mini monitor, then complete the original full-duration awake/asleep checks before independent prediction qualification and traffic-exit integration. This experiment does not close B05.

The original full350s recovery on d462aad2 remains NOT_MET solely for display regime (56.4689 Hz versus58.6 required), despite valid acquisition and passing physical recovery/source/mechanism/prediction. Correctly declared stationary diagnostics on the unlocked console also run55.85–56.09 Hz before the controller starts; activating the same player does not materially change pacing. The user confirms a physical mini monitor. At20:25UTC the console is locked again while its display is on. These facts do not establish the original timing cause.

The native startup currently sets vSyncCount=0 and targetFrameRate=60. Unity6.4 documents targetFrameRate as software timing and recommends display synchronization when smooth desktop pacing is required: https://docs.unity3d.com/6000.4/Documentation/ScriptReference/Application-targetFrameRate.html . Test this hypothesis with an explicit native --render-clock display option. The default remains the original software policy; no physics timestep, clock source, vehicle/controller/sensor/model parameter, qualification threshold or historical raw file changes. Reapply the explicit display setting after each camera's quality-level reset. Invalid or duplicated mode requests fail before any driving permission.

1. Run fresh native contracts, including unchanged default behavior, real camera quality reset, invalid requests and unchanged fixed physics step.
2. Build a new private player and a distinct verified backup. Retain source hashes, original native operating probe and all process logs. Never launch the backup or modify the earlier active private player.
3. Once the player is ready, request unlock and compare software/display modes while stationary, using the exact original source-bound scene declarations. Keep full driving unstarted unless actual clock evidence supports the hypothesis. Retain both outcomes; no qualification credit.
4. If the measured clock meets the existing awake requirement, integrate an explicit awake-capture launch selection and source-bound startup witness. Preserve the sleeping mode and all physical/source/freshness/comfort/error gates.
5. Complete affected required code checks and exact-source CI. Freeze the appropriate fresh targeted driving cases, preserving prior evidence only within its verified source scope; stop on the first original failure.
6. Notify the user to disconnect Jump only after both actual awake checks pass. Complete the required asleep checks, then separately register the independent48 overnight campaign and continue B05. No unchanged functional retry or default promotion.

Parent b57f2d2e is code-ready:9873Mac/4isolated timing/83goldens, exact-tree CI373/all stepsPASS/9587Linux. Its code-ready receipt does not qualify this changed native player. All earlier failed acquisitions, invalid stationary diagnostics and incomplete local test environment remain retained.
