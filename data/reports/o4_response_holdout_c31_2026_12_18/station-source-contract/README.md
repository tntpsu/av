# C31 explicit sampled-station source contract

The original full Mac run on7662ac8a failed one source-contract check:
TestUnitySourcePins.test_the_continuous_branch_is_the_shared_projection.
It passed9,276 other checks with16known skips and8xfails. Original full log,
process receipt and exact source remain preserved; timing/goldens did not run.

The geometry optimization had directly indexed Distances with the exact-search
helper. Restore the named bestIdx local and the explicit original sampled
station return. The nearest point, float station and continuous projection are
unchanged; the existing source-contract test is unchanged. This restores its
visible legacy sampled-branch contract instead of relaxing the test.

All35 affected station/source/strict native-Python interop checks now pass.
All270 native checks pass again on the actual corrected native source; original
inactive native packets remain byte-identical to the committed fixture. The
source-contract test should have been selected in the initial targeted set.

Required full Mac/isolated timing/83goldens, fresh source-bound native private
build/loaded probe and new exact-head CI remain pending. Original7662/1c source
checks and native players remain historical and cannot qualify changed bytes.
No new native drive has been acquired. Original failed350s capture, seven unrun
cases and all diagnostic failures remain unchanged. After the code gates pass,
freeze new eight-case source-bound350sawake/asleep designs; only after selective
success freeze/schedule the separate independent36+12 qualification overnight.
The complete B05 traffic-exit objective remains open; no merge/defaults/on-ramps.
