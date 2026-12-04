Segmentation masks (model output, classes 0 / 1 / 2) recorded on 2026-12-02 on `highway_3lane` (a straight three-lane road, the car in the
middle lane) with `perception.record_segmentation_mask: true` — the O5 opener (T-PERC-MULTILANE-CV-FALLBACK, T-PERC-LANE-ASSIGNMENT). Both ego-lane
dividers are class 2 (the right one continuous, the left one only in its dash rows); class 1 is a 6-row hood-edge artefact below the fit band
(the 12-02 reading "both class 1" was wrong — corrected 12-03). The fixture pins the decoder behaviour on them (tests/test_perception_lane_assignment.py).
Not a recording stamp: the frames are indices into that scratch recording, which is not in the pool.
