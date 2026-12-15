# Traffic exit candidate 8: remove repeated actor validation overhead

The previous candidate's first shadow drive failed after a native Unity hitch left a 0.4-second own-sensor gap. Its strict observer correctly stopped using the state. That failure and its raw SSD recording remain preserved. This candidate does not loosen the observer or claim to have explained the native hitch.

This change preserves every actor check while avoiding unused scalar conversion and generator dispatch. Lane centers are calculated once within each assessment from its validated lane frame. No dynamic forecast, authority or observation is cached across jobs. Every original 50 ms point, passing horizon, current-job source/hash/epoch/deadline check, confirmation and final owner remains.

Twenty original SHA-bound C6 packets, including four passing candidates, retain exactly equal full primary/recovery traces and assessments. Sequential measurements under an active remote-display workload were 42.7895 ms before and 40.8861 ms after; these are diagnostic measurements, without isolated or native performance credit. Native qualification remains required.

An immutable-profile arithmetic prototype showed too little benefit and was retired. A native upload scheduling prototype was also retired: a corrected actual Unity play-mode probe measured zero child-completion delay in both versions. The initial two probe harness failures are retained alongside the final probe. No native source change or qualification credit is carried from them.

Status: implementation and saved-input parity only. Required code checks, six fresh model checks, enabled traffic exit, safety/control families and the separately frozen full release remain pending. B05 is active before on-ramp execution.
