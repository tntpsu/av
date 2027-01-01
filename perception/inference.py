"""
Perception inference pipeline for lane detection.
"""

import torch
import numpy as np
import cv2
from typing import List, Optional, Tuple
from pathlib import Path
import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import perf_counter, thread_time

from .device_utils import resolve_torch_device
from .models.lane_detection import LaneDetectionModel, SimpleLaneDetector, load_pretrained_model
from .models.segmentation_model import load_segmentation_model

logger = logging.getLogger(__name__)


class SegmentationPrefetch:
    """Overlap the pure network pass with I/O, never the stateful lane fit.

    One producer offers the newest raw image and a single controller consumes
    a selected image. No queue of speculative work. Keep two associations so a
    newer arrival cannot immediately displace the one the controller just took.
    """

    def __init__(self, predict):
        self._predict = predict
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="front-mask")
        self._lock = Lock()
        self._recent = deque(maxlen=2)
        self._last = None
        self._closed = False
        self._selected = None
        self.timing = {"selected_masks": 0, "on_demand": 0, "peaks": {}}

    def _run(self, pixels, submitted):
        start = perf_counter()
        cpu_start = thread_time()
        mask = self._predict(pixels)
        return mask, submitted, start, perf_counter(), thread_time() - cpu_start

    def offer(self, image):
        with self._lock:
            if self._closed or (self._last is not None and not self._last.done()):
                return
            # Own the bytes until the worker finishes. Frame IDs can restart,
            # and a mutable array may have been reused by a capture backend.
            pixels = image.copy()
            self._last = self._executor.submit(self._run, pixels, perf_counter())
            self._recent.append((image, pixels, self._last))

    def take(self, image):
        selected = perf_counter()
        with self._lock:
            if self._closed:
                raise RuntimeError("Closed segmentation prefetch")
            for original, pixels, future in reversed(self._recent):
                if original is image and pixels.dtype == image.dtype and np.array_equal(pixels, image):
                    break
            else:
                # A skipped offer or an image from the synchronous path must
                # run on its own pixels, on the same single model thread.
                future = self._last = self._executor.submit(self._run, image.copy(), perf_counter())
                self.timing["on_demand"] += 1
        mask, submitted, start, finish, cpu = future.result()
        self._selected = (submitted, start, finish, cpu, selected, perf_counter())
        return mask, max(0., min(finish, selected) - start) * 1000.

    def record_fit(self):
        """Bounded diagnostics on the controller thread. Wait and prediction can overlap."""
        fitted = perf_counter()
        submitted, start, finish, cpu, selected, ready = self._selected
        self._selected = None
        self.timing["selected_masks"] += 1
        sample = dict(submitted_mono_s=submitted, selected_mono_s=selected, fitted_mono_s=fitted,
                      queue_ms=(start - submitted) * 1000., predict_ms=(finish - start) * 1000.,
                      worker_cpu_ms=cpu * 1000., wait_ms=(ready - selected) * 1000.,
                      fit_ms=(fitted - ready) * 1000.)
        peaks = self.timing["peaks"]
        for stage in ("queue_ms", "predict_ms", "wait_ms", "fit_ms"):
            if stage not in peaks or sample[stage] > peaks[stage][stage]:
                peaks[stage] = sample

    def close(self):
        with self._lock:
            self._closed = True
            self._recent.clear()
            self._last = None
        self._executor.shutdown(wait=True, cancel_futures=True)


class LaneDetectionInference:
    """Lane detection inference pipeline."""
    
    def __init__(self, model_path: Optional[str] = None, use_gpu: bool = True,
                 prefer_mps: bool = True,
                 fallback_to_cv: bool = True,
                 segmentation_model_path: Optional[str] = None,
                 segmentation_mode: bool = False,
                 segmentation_input_size: Tuple[int, int] = (320, 640),
                 segmentation_fit_min_row_ratio: float = 0.45,
                 segmentation_fit_max_row_ratio: float = 0.75,
                 segmentation_ransac_enabled: bool = False,
                 segmentation_ransac_residual_px: float = 6.0,
                 segmentation_ransac_min_inliers: int = 10,
                 segmentation_ransac_max_trials: int = 40,
                 lane_assignment: str = "class_median",
                 model_fallback_confidence_hard_threshold: float = 0.1,
                 model_fallback_zero_lane_confidence_threshold: float = 0.6):
        """
        Initialize lane detection inference.

        Args:
            model_path: Path to trained model checkpoint
            use_gpu: Whether to use GPU if available (CUDA or MPS)
            prefer_mps: On Mac, try Apple MPS before falling back to CPU
            fallback_to_cv: Fallback to traditional CV if model fails
            segmentation_input_size: (height, width) for segmentation resize (``perception.segmentation_input_size`` in YAML).
        """
        self.device = resolve_torch_device(use_gpu=bool(use_gpu), prefer_mps=bool(prefer_mps))
        self.fallback_to_cv = fallback_to_cv
        self.segmentation_mode = segmentation_mode
        self.mask_prefetch = None
        self.last_mask_overlap_ms = 0.
        self.segmentation_input_size = segmentation_input_size
        if self.segmentation_mode:
            logger.info(
                "Segmentation resize target (H, W) = %s",
                self.segmentation_input_size,
            )
        self.segmentation_fit_min_row_ratio = float(segmentation_fit_min_row_ratio)
        self.segmentation_fit_max_row_ratio = float(segmentation_fit_max_row_ratio)
        self.segmentation_ransac_enabled = bool(segmentation_ransac_enabled)
        self.segmentation_ransac_residual_px = float(segmentation_ransac_residual_px)
        self.segmentation_ransac_min_inliers = int(segmentation_ransac_min_inliers)
        self.segmentation_ransac_max_trials = int(segmentation_ransac_max_trials)
        # T-PERC-LANE-ASSIGNMENT (2026-12-03): class_median = one line per class (legacy); nearest_pair = line candidates clustered regardless of class,
        # the nearest left / right of the image centre taken as the ego lane (see _mask_to_lane_data_nearest_pair)
        self.lane_assignment = str(lane_assignment or "class_median")
        self.last_num_lines_detected: Optional[int] = None
        self.last_lane_candidates_x_near: List[float] = []
        self.model_fallback_confidence_hard_threshold = float(
            model_fallback_confidence_hard_threshold
        )
        self.model_fallback_zero_lane_confidence_threshold = float(
            model_fallback_zero_lane_confidence_threshold
        )
        
        # Segmentation model (optional)
        self.segmentation_model = None
        self.segmentation_model_loaded = False
        self.last_segmentation_debug = None
        self.last_segmentation_ransac_used = {"left": False, "right": False}
        if self.segmentation_mode:
            if segmentation_model_path and Path(segmentation_model_path).exists():
                self.segmentation_model = load_segmentation_model(segmentation_model_path, self.device)
                self.segmentation_model_loaded = True
                logger.info(f"Loaded segmentation model from {segmentation_model_path}")
            else:
                logger.warning("Segmentation mode enabled but no checkpoint found - will use CV fallback")
        
        # Track if lane model is trained (has checkpoint)
        self.model_trained = model_path is not None and Path(model_path).exists()
        
        # Load lane model (unless segmentation mode is requested)
        if not self.segmentation_mode:
            if self.model_trained:
                self.model = load_pretrained_model(model_path)
                logger.info(f"Loaded trained model from {model_path}")
            else:
                self.model = LaneDetectionModel()
                logger.info("Using untrained model - will force CV fallback")
            self.model.to(self.device)
            self.model.eval()
        
        # Fallback detector
        if fallback_to_cv:
            self.cv_detector = SimpleLaneDetector()
        
        # Track last detection method for recording
        self.last_detection_method = "ml"  # Default to ML
        
        # Image preprocessing parameters
        self.input_height = 320
        self.input_width = 800

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for model input.
        
        Args:
            image: Input RGB image
        
        Returns:
            Preprocessed tensor [1, 3, H, W]
        """
        # Resize
        img_resized = cv2.resize(image, (self.input_width, self.input_height))
        
        # Normalize to [0, 1]
        img_normalized = img_resized.astype(np.float32) / 255.0
        
        # Convert to tensor and add batch dimension
        img_tensor = torch.from_numpy(img_normalized).permute(2, 0, 1).unsqueeze(0)
        
        return img_tensor.to(self.device)
    
    def postprocess(self, lane_coeffs: List[Optional[np.ndarray]], 
                   original_shape: Tuple[int, int]) -> List[Optional[np.ndarray]]:
        """
        Postprocess lane detection results.
        
        Args:
            lane_coeffs: List of polynomial coefficients
            original_shape: Original image shape (height, width)
        
        Returns:
            Processed lane coefficients
        """
        # Scale coefficients to original image size
        scale_h = original_shape[0] / self.input_height
        scale_w = original_shape[1] / self.input_width
        
        processed_lanes = []
        for coeffs in lane_coeffs:
            if coeffs is None:
                processed_lanes.append(None)
                continue
            
            # Adjust coefficients for scaling
            # For polynomial y = ax^2 + bx + c, we need to scale
            # This is approximate - full scaling would require recomputing
            scaled_coeffs = coeffs.copy()
            scaled_coeffs[0] *= (scale_w / (scale_h ** 2))  # x^2 term
            scaled_coeffs[1] *= (scale_w / scale_h)  # x term
            scaled_coeffs[2] *= scale_w  # constant term
            
            processed_lanes.append(scaled_coeffs)
        
        return processed_lanes
    
    def detect(self, image: np.ndarray) -> Tuple[List[Optional[np.ndarray]], float]:
        """
        Detect lane lines in image.
        
        Args:
            image: Input RGB image
        
        Returns:
            Tuple of (lane_coefficients, confidence)
        """
        original_shape = image.shape[:2]
        
        # Segmentation inference path
        if self.segmentation_mode:
            if not self.segmentation_model_loaded:
                if self.fallback_to_cv:
                    logger.info("Segmentation model missing, using CV fallback")
                    self.last_detection_method = "cv"
                    try:
                        cv_lanes = self.cv_detector.detect(image, return_debug=False)
                        cv_lanes_detected = sum(1 for c in cv_lanes if c is not None)
                        logger.info(f"CV fallback: detected {cv_lanes_detected} lanes")
                        return cv_lanes, 0.5
                    except Exception as cv_error:
                        logger.error(f"CV fallback failed: {cv_error}")
                return [None, None], 0.0
            return self._detect_with_segmentation(image)

        # If lane model is untrained, skip ML inference and go straight to CV fallback
        if not self.model_trained and self.fallback_to_cv:
            logger.info("Model untrained, using CV fallback")
            self.last_detection_method = "cv"
            try:
                cv_lanes = self.cv_detector.detect(image, return_debug=False)
                cv_lanes_detected = sum(1 for c in cv_lanes if c is not None)
                logger.info(f"CV fallback: detected {cv_lanes_detected} lanes")
                return cv_lanes, 0.5
            except Exception as cv_error:
                logger.error(f"CV fallback failed: {cv_error}")
                return [None, None], 0.0
        
        try:
            # Preprocess
            img_tensor = self.preprocess(image)
            
            # Inference
            with torch.no_grad():
                cls_logits, exist_logits = self.model(img_tensor)
            
            # Decode lanes
            lane_coeffs = self.model.decode_lanes(cls_logits, exist_logits)
            
            # Postprocess
            lane_coeffs = self.postprocess(lane_coeffs, original_shape)
            
            # Calculate confidence (average of existence probabilities)
            exist_probs = torch.sigmoid(exist_logits)
            confidence = exist_probs.mean().item()
            
            # Count detected lanes
            lanes_detected = sum(1 for c in lane_coeffs if c is not None)
            
            # Check if we should use CV fallback:
            # 1. Model confidence is very low (< 0.1), OR
            # 2. No lanes detected but confidence is moderate (untrained model giving false confidence)
            if (
                confidence < self.model_fallback_confidence_hard_threshold
                or (
                    lanes_detected == 0
                    and confidence < self.model_fallback_zero_lane_confidence_threshold
                )
            ):
                # Model likely untrained or not working, try CV fallback
                if self.fallback_to_cv:
                    try:
                        logger.info(f"ML model detected {lanes_detected} lanes (conf={confidence:.2f}), trying CV fallback")
                        cv_lanes = self.cv_detector.detect(image, return_debug=False)
                        cv_lanes_detected = sum(1 for c in cv_lanes if c is not None)
                        if cv_lanes_detected > 0:
                            logger.info(f"CV fallback: detected {cv_lanes_detected} lanes (ML detected {lanes_detected})")
                            self.last_detection_method = "cv"
                            return cv_lanes, 0.5
                        else:
                            logger.debug("CV fallback found no lanes - may need parameter tuning")
                    except Exception as cv_error:
                        logger.error(f"CV fallback failed: {cv_error}")
            
            self.last_detection_method = "ml"
            return lane_coeffs, confidence
        
        except Exception as e:
            logger.error(f"Model inference failed: {e}")
            import traceback
            traceback.print_exc()
            
            # Fallback to traditional CV
            if self.fallback_to_cv:
                try:
                    logger.info("Falling back to CV due to model inference error")
                    lane_coeffs = self.cv_detector.detect(image, return_debug=False)
                    cv_lanes_detected = sum(1 for c in lane_coeffs if c is not None)
                    logger.info(f"CV fallback detected {cv_lanes_detected} lanes")
                    self.last_detection_method = "cv"
                    return lane_coeffs, 0.5  # Lower confidence for CV fallback
                except Exception as cv_error:
                    logger.error(f"CV fallback also failed: {cv_error}")
            
            self.last_detection_method = "ml"  # Even if failed, we tried ML
            return [None, None], 0.0

    def _predict_mask(self, image: np.ndarray) -> np.ndarray:
        """Read-only model pass. No lane selection or diagnostic mutation."""
        target_w, target_h = self.segmentation_input_size[1], self.segmentation_input_size[0]
        resized = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        tensor = (
            torch.from_numpy(resized.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device)
        )
        with torch.no_grad():
            logits = self.segmentation_model(tensor)
            pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        # Mask out bottom 20% (car hood) — matches CV detector ROI and training label prep
        hood_start = int(pred.shape[0] * 0.80)
        pred[hood_start:, :] = 0
        return pred

    def _detect_with_segmentation(
        self, image: np.ndarray
    ) -> Tuple[List[Optional[np.ndarray]], float]:
        """Fit lanes and update diagnostics only for the selected image."""
        original_shape = image.shape[:2]
        prefetch = getattr(self, "mask_prefetch", None)
        if prefetch is None:
            pred = self._predict_mask(image)
            self.last_mask_overlap_ms = 0.
        else:
            pred, self.last_mask_overlap_ms = prefetch.take(image)
        lane_coeffs, fit_left, fit_right, mask_resized = self._mask_to_lane_data(
            pred, original_shape
        )
        self.last_segmentation_debug = {
            "fit_points_left": fit_left,
            "fit_points_right": fit_right,
            "mask": mask_resized,
            "ransac_used": dict(self.last_segmentation_ransac_used),
        }
        # Confidence based on lane pixel coverage (mask is sparse, so raw mean is tiny).
        total_pixels = float(pred.size)
        lane_pixels = float(np.sum(pred > 0))
        lane_ratio = lane_pixels / total_pixels if total_pixels > 0 else 0.0
        confidence = min(1.0, lane_ratio / 0.01)  # 1% lane coverage -> confidence 1.0
        self.last_detection_method = "segmentation"
        if prefetch is not None:
            prefetch.record_fit()
        return lane_coeffs, confidence

    # T-PERC-LANE-ASSIGNMENT (2026-12-03). Pixel heuristics derived from the lane geometry in the image, not tuned: at the fit band's near rows a
    # 3.6 m lane spans ≈ 0.26 of the width on this camera (the mask read of 12-02: dividers at 0.37 / 0.63), so pixels on one row closer than
    # LANE_CLUSTER_GAP_FRAC · w are one line; between two sampled rows a line drifts less than LANE_TRACK_ASSOC_FRAC · w plus 10 % of the row
    # gap (perspective + curvature); a dashed line's gap is bridged up to LANE_TRACK_MAX_GAP_FRAC of the band.
    LANE_CLUSTER_GAP_FRAC = 0.05
    LANE_TRACK_ASSOC_FRAC = 0.04
    LANE_TRACK_MAX_GAP_FRAC = 0.35

    def _mask_to_lane_data_nearest_pair(
        self, mask_resized: np.ndarray, h: int, w: int, min_row: int, max_row: int, row_step: int, min_rows: int, min_pixels_per_row: int
    ) -> Tuple[List[Optional[np.ndarray]], List[List[float]], List[List[float]], np.ndarray]:
        """The ego lane's two lines from the mask REGARDLESS of class (T-PERC-LANE-ASSIGNMENT, 2026-12-03).

        The legacy decoder takes the per-row median of all class-1 pixels as "the left line" and of all class-2 pixels as "the right line". On the
        three-lane road (mask read 12-02, corrected 12-03) the model paints BOTH dividers of the ego lane class 2 — the right one continuously, the left
        one only in its dash rows — and class 1 only as a hood-edge artefact outside the fit band; the class-2 median therefore follows the continuous
        right line and the left dashes are lost, one line reaches the orchestrator, and its single-line path completes a 7.0 m lane. Here every row's
        lane pixels (any class) are split into clusters at gaps, the clusters are tracked down the fit band into line
        candidates (bottom-up, the near rows first; a dashed gap is bridged by extrapolating the track), each candidate is fitted like the legacy
        line, and the nearest candidate left of the image centre and the nearest right of it are the ego lane. The number of candidates is
        recorded (`perception/num_lines_detected`). One line per class on a two-line road gives the same pair as the legacy decoder."""
        # Only the opt-in shadow decoder abstains on a shared cluster.
        reject_shared = getattr(self, "lane_assignment", None) == "nearest_pair_unambiguous"
        self.last_shared_lane_clusters = 0
        lane = mask_resized > 0
        gap_px = max(4.0, self.LANE_CLUSTER_GAP_FRAC * w)
        assoc_px = max(4.0, self.LANE_TRACK_ASSOC_FRAC * w)
        max_gap_rows = max(float(row_step), self.LANE_TRACK_MAX_GAP_FRAC * max(1, max_row - min_row))
        tracks: List[dict] = []
        for y in range(max_row - 1, min_row - 1, -row_step):
            xs = np.flatnonzero(lane[y])
            if xs.size < min_pixels_per_row:
                continue
            for g in np.split(xs, np.flatnonzero(np.diff(xs) > gap_px) + 1):
                if g.size < min_pixels_per_row:
                    continue
                # flatnonzero and split retain increasing pixel order. Read both
                # middle ranks directly, including even-width stripes with holes.
                x_med = (int(g[(g.size - 1) // 2]) + int(g[g.size // 2])) * .5
                cls = int(np.bincount(mask_resized[y, g].astype(np.int64)).argmax())
                best, best_d = None, None
                # Adjacent pixel gaps can each be small enough to join while
                # the whole group spans two distinct markings near convergence.
                # A single median there can jump between two supported tracks.
                wide = reject_shared and int(g[-1]) - int(g[0]) > gap_px
                intervals = [] if wide else None
                for t in tracks:
                    y_last, x_last = t["pts"][-1]
                    dy = y_last - y
                    if dy <= 0 or dy > max_gap_rows:
                        continue
                    baseline = t["pts"][-2][0] - y_last if len(t["pts"]) >= 2 else 0
                    if baseline:
                        x0 = t["pts"][-2][1]
                        x_pred = x_last + (x_last - x0) / baseline * dy
                    else:
                        x_pred = x_last
                    d = abs(x_pred - x_med)
                    if d > assoc_px + 0.1 * dy:
                        continue
                    if wide and baseline > 0 and g[0] <= x_pred <= g[-1]:
                        # Two measured centers each carry half a pixel of
                        # rounding. Extrapolating by dy / baseline amplifies
                        # that bound, plus half a pixel for the new median.
                        uncertainty = 1.0 + dy / baseline
                        intervals.append((d - uncertainty, d + uncertainty))
                    if best_d is None or d < best_d:
                        best, best_d = t, d
                if wide and len(intervals) > 1:
                    smallest_upper = min(upper for _, upper in intervals)
                    if sum(lo <= smallest_upper for lo, _ in intervals) > 1:
                        # No update or new track. Keep support and gap limits.
                        self.last_shared_lane_clusters += 1
                        continue
                if best is None:
                    tracks.append({"pts": [(float(y), x_med)], "cls": {cls: 1}})
                else:
                    best["pts"].append((float(y), x_med))
                    best["cls"][cls] = best["cls"].get(cls, 0) + 1
        cands: List[dict] = []
        for t in tracks:
            if len(t["pts"]) < min_rows:
                continue
            arr = np.array(t["pts"], dtype=float)                                   # [y, x], the legacy fit convention
            coeffs = None
            if self.segmentation_ransac_enabled:
                coeffs = self._ransac_polyfit(arr, degree=2, residual_threshold=self.segmentation_ransac_residual_px,
                                              min_inliers=self.segmentation_ransac_min_inliers, max_trials=self.segmentation_ransac_max_trials)
            if coeffs is None:
                try:
                    coeffs = np.polyfit(arr[:, 0], arr[:, 1], deg=2)
                except Exception:
                    coeffs = None
            if coeffs is None:
                continue
            # The side and the ranking read where the line was SEEN, not an extrapolation of its fit: a dashed divider observed only in the upper band
            # swings 150 px when its quadratic is evaluated at the band's bottom (C1 12-02: both candidates read right of centre on 21 of 104 frames).
            # Its lowest observed point is projected to the anchor row along the straight line through the vanishing point (the centre column at the
            # horizon row, a level camera): x_a = x_c + (x_obs − x_c) · (y_anchor − y_h) / (y_obs − y_h). A candidate seen only at the horizon is no lane line.
            y_obs, x_obs = float(arr[:, 0].max()), float(arr[arr[:, 0].argmax(), 1])
            y_h, y_anchor, x_c = 0.5 * h, float(max_row - 1), 0.5 * w
            if y_obs - y_h < 0.05 * h:
                continue
            x_near = x_c + (x_obs - x_c) * (y_anchor - y_h) / (y_obs - y_h)
            cands.append({"coeffs": coeffs, "x_near": float(x_near), "pts": arr, "cls": max(t["cls"], key=t["cls"].get)})
        centre = w / 2.0
        lefts = [c for c in cands if c["x_near"] < centre]
        rights = [c for c in cands if c["x_near"] >= centre]
        left = max(lefts, key=lambda c: c["x_near"]) if lefts else None
        right = min(rights, key=lambda c: c["x_near"]) if rights else None
        self.last_num_lines_detected = len(cands)
        self.last_lane_candidates_x_near = sorted(c["x_near"] for c in cands)
        self.last_segmentation_ransac_used = {"left": bool(left is not None and self.segmentation_ransac_enabled),
                                              "right": bool(right is not None and self.segmentation_ransac_enabled)}
        fit_left = [[float(x), float(y)] for y, x in left["pts"]] if left is not None else []       # the legacy [x, y] convention
        fit_right = [[float(x), float(y)] for y, x in right["pts"]] if right is not None else []
        return [left["coeffs"] if left is not None else None, right["coeffs"] if right is not None else None], fit_left, fit_right, mask_resized

    def _mask_to_lane_coeffs(
        self, mask: np.ndarray, original_shape: Tuple[int, int]
    ) -> List[Optional[np.ndarray]]:
        """Convert a label mask into lane polynomial coefficients."""
        lane_coeffs, _, _, _ = self._mask_to_lane_data(mask, original_shape)
        return lane_coeffs

    def _ransac_polyfit(
        self,
        points: np.ndarray,
        degree: int,
        residual_threshold: float,
        min_inliers: int,
        max_trials: int,
    ) -> Optional[np.ndarray]:
        """Robust polynomial fit with simple RANSAC.
        
        Fits x = f(y) for lane detection (x is lateral, y is forward distance).
        Residuals are calculated in x-direction (lateral) to reject outliers.
        
        Note: points array convention is [y, x] where:
        - points[:, 0] = y values (image row, forward distance) - independent variable
        - points[:, 1] = x values (image column, lateral position) - dependent variable
        """
        if points.shape[0] < degree + 1:
            return None

        best_inliers = 0
        best_coeffs = None
        rng = np.random.default_rng()
        # CORRECTED: Match the points array convention [y, x]
        ys = points[:, 0]  # y values (image row, forward distance) - independent variable
        xs = points[:, 1]  # x values (image column, lateral position) - dependent variable

        for _ in range(max_trials):
            sample_idx = rng.choice(points.shape[0], size=degree + 1, replace=False)
            try:
                # Fit x = f(y) - lateral position as function of forward distance
                coeffs = np.polyfit(ys[sample_idx], xs[sample_idx], deg=degree)
            except Exception:
                continue

            # Calculate residuals in x-direction (lateral) to reject outliers
            residuals = np.abs(xs - np.polyval(coeffs, ys))
            inlier_mask = residuals <= residual_threshold
            inlier_count = int(np.sum(inlier_mask))
            if inlier_count > best_inliers:
                best_inliers = inlier_count
                best_coeffs = coeffs
                if best_inliers == points.shape[0]:
                    break

        if best_coeffs is None or best_inliers < min_inliers:
            return None

        # Calculate residuals in x-direction
        inlier_residuals = np.abs(xs - np.polyval(best_coeffs, ys))
        inliers = inlier_residuals <= residual_threshold
        if np.sum(inliers) < min_inliers:
            return None
        try:
            # Fit x = f(y) with inliers only
            return np.polyfit(ys[inliers], xs[inliers], deg=degree)
        except Exception:
            return None

    def _mask_to_lane_data(
        self, mask: np.ndarray, original_shape: Tuple[int, int]
    ) -> Tuple[List[Optional[np.ndarray]], List[List[float]], List[List[float]], np.ndarray]:
        """Convert a label mask into lane polynomial coefficients + fit points."""
        h, w = original_shape
        mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        lane_coeffs: List[Optional[np.ndarray]] = []
        fit_points_left: List[List[float]] = []
        fit_points_right: List[List[float]] = []
        row_step = 5
        min_rows = 6
        min_pixels_per_row = 2

        min_row_ratio = float(np.clip(self.segmentation_fit_min_row_ratio, 0.0, 0.95))
        max_row_ratio = float(np.clip(self.segmentation_fit_max_row_ratio, min_row_ratio + 0.02, 1.0))
        min_row = int(h * min_row_ratio)
        max_row = int(h * max_row_ratio)
        if getattr(self, "lane_assignment", "class_median") in ("nearest_pair", "nearest_pair_unambiguous"):
            return self._mask_to_lane_data_nearest_pair(mask_resized, h, w, min_row, max_row, row_step, min_rows, min_pixels_per_row)
        self.last_num_lines_detected = None
        ransac_used = {"left": False, "right": False}
        for lane_label in (1, 2):
            ys, xs = np.where(mask_resized == lane_label)
            if len(xs) == 0:
                lane_coeffs.append(None)
                continue
            points = []
            for y in range(min_row, max_row, row_step):
                row_xs = xs[ys == y]
                if len(row_xs) < min_pixels_per_row:
                    continue
                x_med = float(np.median(row_xs))
                points.append([y, x_med])
                if lane_label == 1:
                    fit_points_left.append([x_med, float(y)])
                else:
                    fit_points_right.append([x_med, float(y)])
            if len(points) < min_rows:
                lane_coeffs.append(None)
                continue
            points_arr = np.array(points)
            coeffs = None
            if self.segmentation_ransac_enabled:
                coeffs = self._ransac_polyfit(
                    points_arr,
                    degree=2,
                    residual_threshold=self.segmentation_ransac_residual_px,
                    min_inliers=self.segmentation_ransac_min_inliers,
                    max_trials=self.segmentation_ransac_max_trials,
                )
                if coeffs is not None:
                    if lane_label == 1:
                        ransac_used["left"] = True
                    else:
                        ransac_used["right"] = True
            if coeffs is None:
                try:
                    coeffs = np.polyfit(points_arr[:, 0], points_arr[:, 1], deg=2)
                except Exception:
                    coeffs = None
            lane_coeffs.append(coeffs)
        self.last_segmentation_ransac_used = ransac_used
        return lane_coeffs, fit_points_left, fit_points_right, mask_resized
    
    def visualize(self, image: np.ndarray, lane_coeffs: List[Optional[np.ndarray]], 
                  color: Tuple[int, int, int] = (0, 255, 0), thickness: int = 3) -> np.ndarray:
        """
        Visualize detected lane lines on image.
        
        Args:
            image: Input RGB image
            lane_coeffs: Lane polynomial coefficients
            color: Lane line color (BGR)
            thickness: Line thickness
        
        Returns:
            Image with lane lines drawn
        """
        vis_image = image.copy()
        h, w = image.shape[:2]
        
        for coeffs in lane_coeffs:
            if coeffs is None:
                continue
            
            # Generate points along lane
            y_points = np.linspace(h // 2, h, 50)
            x_points = np.polyval(coeffs, y_points)
            
            # Filter valid points
            valid_mask = (x_points >= 0) & (x_points < w)
            x_points = x_points[valid_mask]
            y_points = y_points[valid_mask]
            
            if len(x_points) < 2:
                continue
            
            # Draw lane line
            points = np.array([x_points, y_points], dtype=np.int32).T
            cv2.polylines(vis_image, [points], isClosed=False, color=color, thickness=thickness)
        
        return vis_image


if __name__ == "__main__":
    # Test inference
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python -m perception.inference <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    detector = LaneDetectionInference()
    lane_coeffs, confidence = detector.detect(image_rgb)
    
    print(f"Detected lanes with confidence: {confidence:.2f}")
    for i, coeffs in enumerate(lane_coeffs):
        if coeffs is not None:
            print(f"Lane {i}: {coeffs}")
    
    # Visualize
    vis_image = detector.visualize(image_rgb, lane_coeffs)
    vis_image_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
    
    cv2.imshow("Lane Detection", vis_image_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

