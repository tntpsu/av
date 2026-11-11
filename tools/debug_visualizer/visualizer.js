/**
 * Main visualizer application.
 * Orchestrates frame loading, display, and user interactions.
 */

// Stale reasons that are expected/designed behaviour and should not trigger warnings.
// left_lane_low_visibility: normal when passing a centre-lane dash (backup hold keeps trajectory stable).
// Keep in sync with BENIGN_STALE_REASONS in backend/layer_health.py
const BENIGN_STALE_REASONS = new Set(['left_lane_low_visibility']);

/**
 * Recording API URL. Uses window.PHILVIZ_API_BASE (e.g. http://localhost:5001/api)
 * from data_loader.js when the UI is served from another origin; otherwise same-origin /api.
 * @param {string} pathAndQuery - path starting with /recording/... including optional ?query
 */
function philvizRecordingApiUrl(pathAndQuery) {
    const base = (typeof window !== 'undefined' && window.PHILVIZ_API_BASE) || '';
    const prefix = (base || '/api').replace(/\/$/, '');
    const p = pathAndQuery.startsWith('/') ? pathAndQuery : `/${pathAndQuery}`;
    return `${prefix}${p}`;
}

class Visualizer {
    constructor() {
        this.dataLoader = new DataLoader();
        this.overlayRenderer = new OverlayRenderer(document.getElementById('overlay-canvas'));
        this.debugOverlayRenderer = null; // Will be set up for debug canvas
        
        this.currentFrameIndex = 0;
        this.frameCount = 0;
        this.currentRecording = null;  // Track current recording filename
        this.currentRecordingMeta = null;
        this.availableRecordings = [];
        this.selectedGateBundleId = null;
        this.pendingDiagnosticsFocus = null;
        this.comparePinnedRecording = localStorage.getItem('philviz_pinned_compare_recording') || null;
        this.isPlaying = false;
        this.playSpeed = 1.0;
        this.playInterval = null;
        
        this.currentFrameData = null;
        this.previousPerceptionData = null;  // Track previous frame's perception data for change calculations
        this.currentLongitudinalMetrics = null;
        this.currentImage = null;
        this.currentTopdownImage = null;
        this.lastValidY8m = undefined;  // Cache last valid camera_8m_screen_y value
        this.groundTruthDistance = 7;  // Tunable distance for ground truth conversion (calibrated to account for camera pitch/height)
        this.generatedDebugCache = {};  // Cache for on-demand generated debug images
        this.lastUnityTime = null;
        this.lastUnityFrameIndex = null;
        this.lastUnityFrameCount = null;
        this.lastCameraTimestamp = null;
        this.availableSignals = [];
        this.chart = null;
        this.chartXAxisKey = null;
        this.chartTimeSeries = null;
        this.chartUsesTime = false;
        this.chartCursorValue = null;
        this.chartCursorIndex = null;
        this.chartCurvatureSeries = null;
        this.chartSeriesData = null;
        this.chartSeriesNames = [];
        this.chartXMin = null;
        this.chartXMax = null;
        this.chartSavedViews = this.loadChartViews();
        this.lastChartViewName = this.loadLastChartViewName();
        this.cameraGridHeightKey = 'debugVisualizer.cameraGridHeight';
        this.panelSplitLeftWidthKey = 'debugVisualizer.panelSplitLeftWidthPx';
        this.checkboxStateKey = 'debugVisualizer.checkboxState';
        this.topdownOrthoHalfSize = 12.0;
        this.topdownAvailable = true;
        this.showInformationalIssues = false;
        this.curveEntryStartDistanceM = 34.0;
        this.curveEntryWindowDistanceM = 8.0;
        this.distanceFromStartSeries = null;
        this.distanceFromStartSeriesSource = 'none';
        this.rightLaneCenterBaseline = null;
        this.rightLaneCenterSource = 'none';
        this.rightLaneCenterAlertThresholdM = 0.35;
        this.expectedTrackKey = 's_loop';
        this.trackCurveWindows = null;
        this.topdownSmoothedTrajectory = null;
        this.topdownSmoothedFrameIndex = null;
        this.topdownSmoothingAlpha = 0.45;
        this.topdownCalibratedProjectionReady = false;
        this.topdownProjectionToggleTouched = false;
        this.projectionDiagnostics = {};
        this.distanceScaleStartOffsetMeters = 2.0;
        this.projectionNearFieldBlendEnabled = true;
        this.projectionNearFieldGroundYOffsetMeters = -0.3;
        this.projectionNearFieldBlendDistanceMeters = 10.0;
        this.projectionNearFieldSettingsKey = 'debugVisualizer.projectionNearFieldSettings';
        this.frameLoadRequestId = 0;
        
        this.setupEventListeners();
        this.loadRecordings();
    }

    escapeHtml(value) {
        return String(value ?? '')
            .replaceAll('&', '&amp;')
            .replaceAll('<', '&lt;')
            .replaceAll('>', '&gt;')
            .replaceAll('"', '&quot;')
            .replaceAll("'", '&#39;');
    }

    restoreCheckboxState() {
        try {
            const raw = localStorage.getItem(this.checkboxStateKey);
            if (!raw) return;
            const saved = JSON.parse(raw);
            if (!saved || typeof saved !== 'object') return;
            document.querySelectorAll('input[type="checkbox"][id]').forEach((el) => {
                if (Object.prototype.hasOwnProperty.call(saved, el.id)) {
                    el.checked = Boolean(saved[el.id]);
                }
            });
        } catch (error) {
            console.warn('Could not restore checkbox state:', error);
        }
    }

    persistCheckboxState() {
        try {
            const state = {};
            document.querySelectorAll('input[type="checkbox"][id]').forEach((el) => {
                state[el.id] = Boolean(el.checked);
            });
            localStorage.setItem(this.checkboxStateKey, JSON.stringify(state));
        } catch (error) {
            console.warn('Could not persist checkbox state:', error);
        }
    }

    restoreProjectionNearFieldSettings() {
        try {
            const raw = localStorage.getItem(this.projectionNearFieldSettingsKey);
            if (!raw) return;
            const saved = JSON.parse(raw);
            if (!saved || typeof saved !== 'object') return;
            if (Object.prototype.hasOwnProperty.call(saved, 'enabled')) {
                this.projectionNearFieldBlendEnabled = Boolean(saved.enabled);
            }
            if (Object.prototype.hasOwnProperty.call(saved, 'offset')) {
                const v = Number(saved.offset);
                if (Number.isFinite(v)) this.projectionNearFieldGroundYOffsetMeters = v;
            }
            if (Object.prototype.hasOwnProperty.call(saved, 'distance')) {
                const v = Number(saved.distance);
                if (Number.isFinite(v) && v > 0.1) this.projectionNearFieldBlendDistanceMeters = v;
            }
        } catch (error) {
            console.warn('Could not restore projection near-field settings:', error);
        }
    }

    persistProjectionNearFieldSettings() {
        try {
            localStorage.setItem(this.projectionNearFieldSettingsKey, JSON.stringify({
                enabled: Boolean(this.projectionNearFieldBlendEnabled),
                offset: Number(this.projectionNearFieldGroundYOffsetMeters),
                distance: Number(this.projectionNearFieldBlendDistanceMeters),
            }));
        } catch (error) {
            console.warn('Could not persist projection near-field settings:', error);
        }
    }

    ensureCheckboxTooltips() {
        // Provide at least a basic hover tooltip for any checkbox missing one.
        document.querySelectorAll('label').forEach((label) => {
            const cb = label.querySelector('input[type="checkbox"][id]');
            if (!cb) return;
            const text = (label.textContent || '').replace(/\s+/g, ' ').trim();
            if (text && !label.getAttribute('title')) {
                label.setAttribute('title', text);
            }
            if (text && !cb.getAttribute('title')) {
                cb.setAttribute('title', label.getAttribute('title') || text);
            }
        });
    }

    computeTurnSign(points, xKey = 'x', yKey = 'y') {
        if (!Array.isArray(points) || points.length < 2) return 'unknown';
        const valid = points
            .map((p) => ({ x: Number(p?.[xKey]), y: Number(p?.[yKey]) }))
            .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y))
            .sort((a, b) => a.y - b.y);
        if (valid.length < 2) return 'unknown';
        const first = valid[0];
        const last = valid[Math.min(valid.length - 1, Math.max(1, Math.floor(valid.length * 0.4)))];
        const dx = last.x - first.x;
        if (Math.abs(dx) < 1e-3) return 'straight';
        return dx > 0 ? 'right' : 'left';
    }

    getDistanceScaleSegments(stepMeters = 5, maxMeters = 30) {
        const traj = this.currentFrameData?.trajectory;
        if (!traj) return [];
        const sourcePoints = (Array.isArray(traj.oracle_points) && traj.oracle_points.length > 1)
            ? traj.oracle_points
            : this.getDisplayTrajectoryPoints(traj.trajectory_points || []);

        const center = this.toForwardMonotonicPath(sourcePoints);
        if (center.length < 2) return [];

        const gt = this.currentFrameData?.ground_truth || {};
        const left = Number(gt.left_lane_line_x ?? gt.left_lane_x);
        const right = Number(gt.right_lane_line_x ?? gt.right_lane_x);
        const laneWidth = (
            Number.isFinite(left) && Number.isFinite(right) && (right - left) > 1.0 && (right - left) < 8.0
        ) ? (right - left) : 3.6;
        const halfWidth = laneWidth * 0.5;

        const cumulativeS = [0];
        for (let i = 1; i < center.length; i++) {
            const dx = center[i].x - center[i - 1].x;
            const dy = center[i].y - center[i - 1].y;
            cumulativeS.push(cumulativeS[i - 1] + Math.hypot(dx, dy));
        }
        const totalS = cumulativeS[cumulativeS.length - 1];
        if (!Number.isFinite(totalS) || totalS <= 0) return [];

        const sampleAtDistance = (sTarget) => {
            const s = Math.max(0, Math.min(totalS, sTarget));
            let i = 1;
            while (i < cumulativeS.length && cumulativeS[i] < s) i++;
            const i1 = Math.min(i, center.length - 1);
            const i0 = Math.max(0, i1 - 1);
            const segLen = Math.max(1e-6, cumulativeS[i1] - cumulativeS[i0]);
            const t = (s - cumulativeS[i0]) / segLen;

            const cx = center[i0].x + (center[i1].x - center[i0].x) * t;
            const cy = center[i0].y + (center[i1].y - center[i0].y) * t;
            const tx = center[i1].x - center[i0].x;
            const ty = center[i1].y - center[i0].y;
            const tNorm = Math.hypot(tx, ty) || 1.0;
            const nx = ty / tNorm; // right normal in vehicle frame
            const ny = -tx / tNorm;

            const rx = cx + nx * halfWidth;
            const ry = cy + ny * halfWidth;
            const tickHalf = 0.22;
            return {
                s,
                a: { x: rx - nx * tickHalf, y: ry - ny * tickHalf },
                b: { x: rx + nx * tickHalf, y: ry + ny * tickHalf },
            };
        };

        const segments = [];
        const startOffset = Math.max(0, Number(this.distanceScaleStartOffsetMeters) || 0);
        for (let displayS = 0; displayS <= maxMeters + 1e-6; displayS += stepMeters) {
            const sourceS = startOffset + displayS;
            if (sourceS <= totalS + 1e-6) {
                const seg = sampleAtDistance(sourceS);
                seg.s = displayS;
                segments.push(seg);
            }
        }
        return segments;
    }

    drawMainDistanceScaleFromWorldFiducials(stepMeters = 5, maxMeters = 30) {
        const vehicle = this.currentFrameData?.vehicle || {};
        const anchorsRaw = Array.isArray(vehicle.right_lane_fiducials_world_points)
            ? vehicle.right_lane_fiducials_world_points
            : [];
        const anchors = anchorsRaw
            .map((p) => ({ x: Number(p?.x), y: Number(p?.y), z: Number(p?.z) }))
            .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z));
        if (anchors.length < 2) return false;

        const spacingMeters = Math.max(0.5, Number(vehicle.right_lane_fiducials_spacing_meters) || 5.0);
        const startOffset = Math.max(0, Number(this.distanceScaleStartOffsetMeters) || 0);
        const maxSourceS = (anchors.length - 1) * spacingMeters;
        let drawn = 0;

        const sampleAnchorAtDistance = (sourceS) => {
            const s = Math.max(0, Math.min(maxSourceS, sourceS));
            const idxFloat = s / spacingMeters;
            const i0 = Math.max(0, Math.min(anchors.length - 1, Math.floor(idxFloat)));
            const i1 = Math.max(0, Math.min(anchors.length - 1, Math.ceil(idxFloat)));
            const t = i1 === i0 ? 0 : (idxFloat - i0);
            const p0 = anchors[i0];
            const p1 = anchors[i1];
            const x = p0.x + (p1.x - p0.x) * t;
            const y = p0.y + (p1.y - p0.y) * t;
            const z = p0.z + (p1.z - p0.z) * t;
            const t0 = anchors[Math.max(0, i0 - 1)];
            const t1 = anchors[Math.min(anchors.length - 1, i1 + 1)];
            let tx = t1.x - t0.x;
            let tz = t1.z - t0.z;
            const norm = Math.hypot(tx, tz);
            if (!Number.isFinite(norm) || norm < 1e-3) {
                tx = p1.x - p0.x;
                tz = p1.z - p0.z;
            }
            const tn = Math.hypot(tx, tz) || 1.0;
            const nx = tz / tn;   // right normal in world XZ plane
            const nz = -tx / tn;
            return { x, y, z, nx, nz };
        };

        for (let displayS = 0; displayS <= maxMeters + 1e-6; displayS += stepMeters) {
            const sourceS = startOffset + displayS;
            if (sourceS > maxSourceS + 1e-6) continue;
            const p = sampleAnchorAtDistance(sourceS);
            // Draw hash marks outward from the right edge (outside-only), not straddling across the edge.
            // Choose sign in image-space to prevent occasional far-field left-flips.
            const edgeOffsetMeters = 0.02;
            const tickLengthMeters = 0.44;
            const edgeWorld = { x: p.x, y: p.y, z: p.z };
            const plusProbeWorld = { x: p.x + (p.nx * 0.2), y: p.y, z: p.z + (p.nz * 0.2) };
            const minusProbeWorld = { x: p.x - (p.nx * 0.2), y: p.y, z: p.z - (p.nz * 0.2) };
            let outwardSign = 1.0;
            const plusProj = this.projectWorldPointsToImage([edgeWorld, plusProbeWorld]);
            const minusProj = this.projectWorldPointsToImage([edgeWorld, minusProbeWorld]);
            if (
                Array.isArray(plusProj) && plusProj.length >= 2 &&
                Array.isArray(minusProj) && minusProj.length >= 2 &&
                Number.isFinite(Number(plusProj[1]?.x)) &&
                Number.isFinite(Number(minusProj[1]?.x))
            ) {
                // For right-edge hashes, outside should appear to image-right.
                outwardSign = Number(plusProj[1].x) >= Number(minusProj[1].x) ? 1.0 : -1.0;
            }
            const aWorld = {
                x: p.x + (p.nx * edgeOffsetMeters * outwardSign),
                y: p.y,
                z: p.z + (p.nz * edgeOffsetMeters * outwardSign),
            };
            const bWorld = {
                x: p.x + (p.nx * (edgeOffsetMeters + tickLengthMeters) * outwardSign),
                y: p.y,
                z: p.z + (p.nz * (edgeOffsetMeters + tickLengthMeters) * outwardSign),
            };
            const projected = this.projectWorldPointsToImage([aWorld, bWorld]);
            if (!projected || projected.length < 2) continue;
            this.overlayRenderer.drawImagePath(projected, '#ffffff', displayS === 0 ? 3 : 2);
            drawn += 1;
        }

        return drawn > 0;
    }

    drawMainDistanceScale() {
        const showScale = Boolean(document.getElementById('toggle-distance-scale')?.checked);
        if (!showScale) return;
        if (Boolean(this.currentOverlaySnapRisk)) return;
        if (this.drawMainDistanceScaleFromWorldFiducials(5, 30)) return;
        const segments = this.getDistanceScaleSegments(5, 30);
        if (!segments.length) return;
        for (const seg of segments) {
            const projected = this.projectTrajectoryToImage([seg.a, seg.b]);
            if (!projected || projected.length < 2) continue;
            this.overlayRenderer.drawImagePath(projected, '#ffffff', seg.s === 0 ? 3 : 2);
        }
    }


    async buildFailureFrameStateCard(summary) {
        const failureDetected = summary?.executive_summary?.failure_detected;
        const failureFrame = summary?.executive_summary?.failure_frame;
        if (!failureDetected || failureFrame === null || failureFrame === undefined) {
            return null;
        }

        try {
            const frameData = await this.dataLoader.loadFrameData(Number(failureFrame));
            const perception = frameData?.perception || {};
            const control = frameData?.control || {};
            const trajectory = frameData?.trajectory || {};
            const groundTruth = frameData?.ground_truth || {};

            const left = Number(perception.left_lane_line_x);
            const right = Number(perception.right_lane_line_x);
            const hasLeft = Number.isFinite(left);
            const hasRight = Number.isFinite(right);
            const perceptionCenter = hasLeft && hasRight ? (left + right) / 2.0 : null;
            const gtCenter = Number.isFinite(Number(groundTruth.lane_center_x))
                ? Number(groundTruth.lane_center_x)
                : null;
            const mismatch = (perceptionCenter !== null && gtCenter !== null)
                ? Math.abs(perceptionCenter - gtCenter)
                : null;

            return {
                failureFrame: Number(failureFrame),
                perception: {
                    numLanesDetected: perception.num_lanes_detected,
                    leftLaneX: hasLeft ? left : null,
                    rightLaneX: hasRight ? right : null,
                    centerX: perceptionCenter,
                    usingStaleData: Boolean(perception.using_stale_data),
                    staleReason: perception.stale_data_reason || control.stale_reason || null,
                },
                groundTruth: {
                    laneCenterX: gtCenter,
                    pathCurvature: Number.isFinite(Number(groundTruth.path_curvature))
                        ? Number(groundTruth.path_curvature)
                        : null,
                },
                trajectory: {
                    refX: Number.isFinite(Number(trajectory?.reference_point?.x))
                        ? Number(trajectory.reference_point.x)
                        : null,
                    refHeading: Number.isFinite(Number(trajectory?.reference_point?.heading))
                        ? Number(trajectory.reference_point.heading)
                        : null,
                },
                control: {
                    lateralError: Number.isFinite(Number(control.lateral_error))
                        ? Number(control.lateral_error)
                        : null,
                    steering: Number.isFinite(Number(control.steering))
                        ? Number(control.steering)
                        : null,
                },
                gtVsPerceptionCenterMismatchM: mismatch,
            };
        } catch (error) {
            console.warn('Could not build failure-frame state card:', error);
            return null;
        }
    }

    setupEventListeners() {
        // Restore persisted checkbox preferences before wiring listeners.
        this.restoreCheckboxState();
        this.restoreProjectionNearFieldSettings();
        this.ensureCheckboxTooltips();

        // Recording selection
        document.getElementById('load-btn').addEventListener('click', () => this.loadSelectedRecording());
        const recordingSelect = document.getElementById('recording-select');
        if (recordingSelect) {
            recordingSelect.addEventListener('focus', () => this.loadRecordings());
            recordingSelect.addEventListener('click', () => this.loadRecordings());
        }
        
        // Frame navigation
        document.getElementById('frame-slider').addEventListener('input', (e) => {
            this.goToFrame(parseInt(e.target.value));
        });
        document.getElementById('prev-frame-btn').addEventListener('click', () => this.prevFrame());
        document.getElementById('next-frame-btn').addEventListener('click', () => this.nextFrame());
        document.getElementById('play-pause-btn').addEventListener('click', () => this.togglePlay());
        
        // Speed control
        document.getElementById('speed-slider').addEventListener('input', (e) => {
            this.playSpeed = parseFloat(e.target.value);
            document.getElementById('speed-value').textContent = `${this.playSpeed}x`;
            if (this.isPlaying) {
                this.startPlayback();
            }
        });
        
        // Keyboard shortcuts
        document.addEventListener('keydown', (e) => {
            if (e.key === 'ArrowLeft') this.prevFrame();
            if (e.key === 'ArrowRight') this.nextFrame();
            if (e.key === ' ') {
                e.preventDefault();
                this.togglePlay();
            }
        });
        
        // Polynomial Inspector
        const polyInspectorBtn = document.getElementById('polynomial-inspector-btn');
        if (polyInspectorBtn) {
            polyInspectorBtn.addEventListener('click', () => this.analyzePolynomialFitting());
        }
        
        // Generate Debug Overlays button
        const generateDebugBtn = document.getElementById('generate-debug-btn');
        if (generateDebugBtn) {
            generateDebugBtn.addEventListener('click', () => this.generateDebugOverlays());
        }
        
        // Tab switching
        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                const tab = btn.dataset.tab;
                this.switchTab(tab);
            });
        });
        
        // Overlay toggles
        document.getElementById('toggle-lanes').addEventListener('change', () => this.updateOverlays());
        const fitPointsToggle = document.getElementById('toggle-fit-points');
        if (fitPointsToggle) {
            fitPointsToggle.addEventListener('change', () => this.updateOverlays());
        }
        document.getElementById('toggle-trajectory').addEventListener('change', () => this.updateOverlays());
        const oracleTrajectoryToggle = document.getElementById('toggle-oracle-trajectory');
        if (oracleTrajectoryToggle) {
            oracleTrajectoryToggle.addEventListener('change', () => this.updateOverlays());
        }
        const distanceScaleToggle = document.getElementById('toggle-distance-scale');
        if (distanceScaleToggle) {
            distanceScaleToggle.addEventListener('change', () => this.updateOverlays());
        }
        const rightLaneFiducialsToggle = document.getElementById('toggle-right-lane-fiducials');
        if (rightLaneFiducialsToggle) {
            rightLaneFiducialsToggle.addEventListener('change', () => this.updateOverlays());
        }
        const nearfieldBlendToggle = document.getElementById('toggle-main-nearfield-blend');
        if (nearfieldBlendToggle) {
            nearfieldBlendToggle.checked = Boolean(this.projectionNearFieldBlendEnabled);
            nearfieldBlendToggle.addEventListener('change', () => {
                this.projectionNearFieldBlendEnabled = Boolean(nearfieldBlendToggle.checked);
                this.persistProjectionNearFieldSettings();
                this.updateOverlays();
            });
        }
        const nearfieldOffsetSlider = document.getElementById('nearfield-y-offset-slider');
        const nearfieldOffsetValue = document.getElementById('nearfield-y-offset-value');
        if (nearfieldOffsetSlider) {
            nearfieldOffsetSlider.value = String(this.projectionNearFieldGroundYOffsetMeters);
            if (nearfieldOffsetValue) {
                nearfieldOffsetValue.textContent = this.projectionNearFieldGroundYOffsetMeters.toFixed(2);
            }
            nearfieldOffsetSlider.addEventListener('input', () => {
                const v = Number(nearfieldOffsetSlider.value);
                if (Number.isFinite(v)) {
                    this.projectionNearFieldGroundYOffsetMeters = v;
                    if (nearfieldOffsetValue) nearfieldOffsetValue.textContent = v.toFixed(2);
                    this.persistProjectionNearFieldSettings();
                    this.updateOverlays();
                }
            });
        }
        const nearfieldBlendDistanceSlider = document.getElementById('nearfield-blend-distance-slider');
        const nearfieldBlendDistanceValue = document.getElementById('nearfield-blend-distance-value');
        if (nearfieldBlendDistanceSlider) {
            nearfieldBlendDistanceSlider.value = String(this.projectionNearFieldBlendDistanceMeters);
            if (nearfieldBlendDistanceValue) {
                nearfieldBlendDistanceValue.textContent = this.projectionNearFieldBlendDistanceMeters.toFixed(1);
            }
            nearfieldBlendDistanceSlider.addEventListener('input', () => {
                const v = Number(nearfieldBlendDistanceSlider.value);
                if (Number.isFinite(v) && v > 0.1) {
                    this.projectionNearFieldBlendDistanceMeters = v;
                    if (nearfieldBlendDistanceValue) nearfieldBlendDistanceValue.textContent = v.toFixed(1);
                    this.persistProjectionNearFieldSettings();
                    this.updateOverlays();
                }
            });
        }
        const plannerOnlyTrajectoryToggle = document.getElementById('toggle-planner-only-trajectory');
        if (plannerOnlyTrajectoryToggle) {
            plannerOnlyTrajectoryToggle.addEventListener('change', () => this.updateOverlays());
        }
        const topdownSmoothToggle = document.getElementById('toggle-topdown-pose-smooth');
        if (topdownSmoothToggle) {
            topdownSmoothToggle.addEventListener('change', () => {
                this.topdownSmoothedTrajectory = null;
                this.topdownSmoothedFrameIndex = null;
                this.updateTopdownOverlay();
            });
        }
        const topdownCalibratedToggle = document.getElementById('toggle-topdown-calibrated-projection');
        if (topdownCalibratedToggle) {
            topdownCalibratedToggle.addEventListener('change', () => {
                this.topdownProjectionToggleTouched = true;
                this.updateTopdownOverlay();
            });
        }
        document.getElementById('toggle-reference').addEventListener('change', () => this.updateOverlays());
        document.getElementById('toggle-ground-truth').addEventListener('change', () => this.updateOverlays());
        const roiToggle = document.getElementById('toggle-perception-roi');
        if (roiToggle) {
            roiToggle.addEventListener('change', () => this.updateOverlays());
        }
        const segFitRoiToggle = document.getElementById('toggle-seg-fit-roi');
        if (segFitRoiToggle) {
            segFitRoiToggle.addEventListener('change', () => this.updateOverlays());
        }
        
        // Ground truth distance dropdown
        const gtDistanceSelect = document.getElementById('gt-distance-select');
        gtDistanceSelect.addEventListener('change', (e) => {
            this.groundTruthDistance = parseFloat(e.target.value);
            this.updateOverlays(); // Redraw overlays with new distance
        });
        
        // Frame jump input
        const frameJumpInput = document.getElementById('frame-jump-input');
        const frameJumpBtn = document.getElementById('frame-jump-btn');
        frameJumpBtn.addEventListener('click', () => {
            const frameNum = parseInt(frameJumpInput.value);
            if (!isNaN(frameNum) && frameNum >= 0 && frameNum < this.frameCount) {
                this.goToFrame(frameNum);
                frameJumpInput.value = ''; // Clear input after jumping
            } else {
                alert(`Invalid frame number. Please enter a number between 0 and ${this.frameCount - 1}`);
            }
        });
        // Also allow Enter key to jump
        frameJumpInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') {
                frameJumpBtn.click();
            }
        });
        
        // Debug overlay toggles
        const combinedToggle = document.getElementById('toggle-combined');
        if (combinedToggle) {
            combinedToggle.addEventListener('change', () => this.updateDebugOverlays());
        }
        const edgesToggle = document.getElementById('toggle-edges');
        if (edgesToggle) {
            edgesToggle.addEventListener('change', () => this.updateDebugOverlays());
        }
        const yellowMaskToggle = document.getElementById('toggle-yellow-mask');
        if (yellowMaskToggle) {
            yellowMaskToggle.addEventListener('change', () => this.updateDebugOverlays());
        }
        const histogramToggle = document.getElementById('toggle-histogram');
        if (histogramToggle) {
            histogramToggle.addEventListener('change', () => this.updateDebugOverlays());
        }
        document.getElementById('toggle-seg-mask').addEventListener('change', () => this.updateOverlays());
        document.getElementById('toggle-seg-fit-points').addEventListener('change', () => this.updateOverlays());

        // Chart controls
        const chartPlotBtn = document.getElementById('chart-plot-btn');
        if (chartPlotBtn) {
            chartPlotBtn.addEventListener('click', () => this.plotSelectedSignals());
        }
        const chartClearBtn = document.getElementById('chart-clear-btn');
        if (chartClearBtn) {
            chartClearBtn.addEventListener('click', () => this.clearChart());
        }
        const chartSaveBtn = document.getElementById('chart-save-btn');
        if (chartSaveBtn) {
            chartSaveBtn.addEventListener('click', () => this.saveChartView());
        }
        const chartLoadBtn = document.getElementById('chart-load-btn');
        if (chartLoadBtn) {
            chartLoadBtn.addEventListener('click', () => this.loadSelectedChartView());
        }
        const chartSavedViewsSelect = document.getElementById('chart-saved-views-select');
        if (chartSavedViewsSelect) {
            chartSavedViewsSelect.addEventListener('change', () => this.loadSelectedChartView());
        }
        const chartOverwriteBtn = document.getElementById('chart-overwrite-btn');
        if (chartOverwriteBtn) {
            chartOverwriteBtn.addEventListener('click', () => this.overwriteSelectedChartView());
        }
        const chartDeleteBtn = document.getElementById('chart-delete-btn');
        if (chartDeleteBtn) {
            chartDeleteBtn.addEventListener('click', () => this.deleteSelectedChartView());
        }
        const chartZoomInBtn = document.getElementById('chart-zoom-in-btn');
        if (chartZoomInBtn) {
            chartZoomInBtn.addEventListener('click', () => this.zoomChart(0.5));
        }
        const chartZoomOutBtn = document.getElementById('chart-zoom-out-btn');
        if (chartZoomOutBtn) {
            chartZoomOutBtn.addEventListener('click', () => this.zoomChart(2.0));
        }
        const chartZoomResetBtn = document.getElementById('chart-zoom-reset-btn');
        if (chartZoomResetBtn) {
            chartZoomResetBtn.addEventListener('click', () => this.resetChartZoom());
        }
        const chartSearch = document.getElementById('chart-signal-search');
        if (chartSearch) {
            chartSearch.addEventListener('input', () => this.renderSignalList());
        }
        const quickApplyViewBtn = document.getElementById('quick-apply-view-btn');
        if (quickApplyViewBtn) {
            quickApplyViewBtn.addEventListener('click', () => this.applyQuickSelectedChartView());
        }
        const quickSavedViewsSelect = document.getElementById('quick-saved-views-select');
        if (quickSavedViewsSelect) {
            quickSavedViewsSelect.addEventListener('change', () => this.applyQuickSelectedChartView());
        }

        const legendToggleBtn = document.getElementById('legend-toggle-btn');
        if (legendToggleBtn) {
            legendToggleBtn.addEventListener('click', () => this.toggleLegend());
        }

        this.setupPanelResize();
        this.setupCameraGridResize();

        // CV tools visibility toggle
        const cvToolsToggle = document.getElementById('toggle-cv-tools');
        const cvDebugTools = document.getElementById('cv-debug-tools');
        const cvDataOverlays = document.getElementById('cv-data-overlays');
        const cvDebugOverlayControls = document.getElementById('cv-debug-overlay-controls');
        const setCvToolsVisible = (show) => {
            if (cvDebugTools) {
                cvDebugTools.style.display = show ? 'block' : 'none';
            }
            if (cvDataOverlays) {
                cvDataOverlays.style.display = show ? 'block' : 'none';
            }
            if (cvDebugOverlayControls) {
                cvDebugOverlayControls.style.display = show ? 'block' : 'none';
            }
            if (!show) {
                const combined = document.getElementById('toggle-combined');
                const edges = document.getElementById('toggle-edges');
                const yellow = document.getElementById('toggle-yellow-mask');
                const fitPoints = document.getElementById('toggle-fit-points');
                const histogram = document.getElementById('toggle-histogram');
                if (combined) combined.checked = false;
                if (edges) edges.checked = false;
                if (yellow) yellow.checked = false;
                if (fitPoints) fitPoints.checked = false;
                if (histogram) histogram.checked = false;
                this.updateDebugOverlays();
                this.updateOverlays();
            }
        };
        if (cvToolsToggle) {
            cvToolsToggle.checked = false;
            setCvToolsVisible(false);
            cvToolsToggle.addEventListener('change', (e) => {
                setCvToolsVisible(e.target.checked);
            });
        }
        
        // Opacity control
        const opacitySlider = document.getElementById('opacity-slider');
        if (opacitySlider) {
            opacitySlider.addEventListener('input', (e) => {
                const opacity = parseInt(e.target.value) / 100;
                const opacityValue = document.getElementById('opacity-value');
                if (opacityValue) {
                    opacityValue.textContent = e.target.value;
                }
                const debugCanvas = document.getElementById('debug-overlay-canvas');
                if (debugCanvas) {
                    debugCanvas.style.opacity = opacity;
                }
            });
        }
        
        // Export buttons
        document.getElementById('export-frame-btn').addEventListener('click', () => this.exportFrame());
        document.getElementById('export-video-btn').addEventListener('click', () => this.exportVideo());
        
        // Analyze to Failure checkbox
        const analyzeToFailureCheckbox = document.getElementById('analyze-to-failure');
        if (analyzeToFailureCheckbox) {
            analyzeToFailureCheckbox.addEventListener('change', () => {
                if (this.currentRecording) {
                    // Reload summary, issues, and diagnostics when checkbox changes
                    this.loadSummary();
                    this.loadIssues();
                    this.loadDiagnostics();
                }
            });
        }
        const entryStartDistanceInput = document.getElementById('diag-entry-start-distance');
        const entryWindowDistanceInput = document.getElementById('diag-entry-window-distance');
        [entryStartDistanceInput, entryWindowDistanceInput].forEach((input) => {
            if (!input) return;
            input.addEventListener('change', () => {
                if (this.currentRecording) {
                    this.loadSummary();
                    this.loadDiagnostics();
                }
            });
        });

        // Persist all checkbox preferences so reload/open keeps current selections.
        document.querySelectorAll('input[type="checkbox"][id]').forEach((el) => {
            el.addEventListener('change', () => this.persistCheckboxState());
        });
    }

    async loadRecordings() {
        try {
            const recordings = await this.dataLoader.loadRecordings();
            this.availableRecordings = Array.isArray(recordings) ? recordings : [];
            
            const select = document.getElementById('recording-select');
            if (!select) {
                console.error('Recording select element not found!');
                return;
            }
            
            const currentValue = select.value || this.currentRecording || '';
            select.innerHTML = '<option value="">Select recording...</option>';
            
            if (!recordings || recordings.length === 0) {
                const option = document.createElement('option');
                option.value = '';
                option.textContent = 'No recordings available';
                option.disabled = true;
                select.appendChild(option);
                return;
            }
            
            recordings.forEach(rec => {
                const option = document.createElement('option');
                option.value = rec.filename;
                const prov = rec.recording_provenance || {};
                const orEmpty = (v) => {
                    const s = String(v || '').trim();
                    return (s === 'unknown' || s === '') ? '' : s;
                };
                const trackId = orEmpty(prov.track_id || rec.track_id);
                const version = orEmpty(prov.software_version || rec.software_version);
                const sha = orEmpty(prov.git_sha_short || rec.git_sha_short);
                const replayType = orEmpty(prov.replay_type || rec.replay_type);
                const parts = [rec.filename];
                if (trackId) parts.push(trackId);
                if (version || sha || replayType) {
                    parts.push(version || '-', sha || '-', replayType || '-');
                }
                option.textContent = parts.join(' | ');
                select.appendChild(option);
            });

            if (currentValue && recordings.some(rec => rec.filename === currentValue)) {
                select.value = currentValue;
            }
            const comparePane = document.getElementById('compare-tab');
            if (comparePane && comparePane.classList.contains('active')) {
                await this.loadCompare();
            }
        } catch (error) {
            console.error('Error in loadRecordings:', error);
            const select = document.getElementById('recording-select');
            if (select) {
                select.innerHTML = '<option value="">Error loading recordings</option>';
            }
        }
    }

    async loadSelectedRecording() {
        const select = document.getElementById('recording-select');
        const filename = select.value;
        if (!filename) return;
        
        try {
            this.currentRecording = filename;  // Store current recording filename
            this.frameLoadRequestId += 1; // Invalidate in-flight frame loads from prior recording
            this.clearCanvas('camera-canvas');
            this.clearCanvas('topdown-canvas');
            this.currentImage = null;
            this.currentTopdownImage = null;
            this.frameCount = await this.dataLoader.loadRecording(filename);
            try {
                this.currentRecordingMeta = await this.dataLoader.loadRecordingMeta(filename);
            } catch (e) {
                this.currentRecordingMeta = null;
            }
            this.updateRecordingMetaBadges();
            // The curve-window expectation follows the RECORDING's track (2026-11-11): the bottom bar used to read
            // "s_loop: STRAIGHT -> next C1" on every file whatever track it was.
            const prov = this.currentRecordingMeta?.metadata?.recording_provenance;
            await this.loadTrackCurveWindows(String(prov?.track_id || this.expectedTrackKey));
            await this.loadDistanceFromStartSeries();
            await this.loadRightLaneCenterBaseline();
            this.topdownAvailable = Boolean(this.currentRecordingMeta?.topdown_available ?? true);
            this.setTopdownAvailability(this.topdownAvailable);
            document.getElementById('frame-count').textContent = this.frameCount;
            document.getElementById('frame-slider').max = this.frameCount - 1;
            this.currentFrameIndex = 0;
            this.lastUnityTime = null;
            this.lastUnityFrameIndex = null;
            this.lastUnityFrameCount = null;
            this.lastCameraTimestamp = null;
            this.topdownSmoothedTrajectory = null;
            this.topdownSmoothedFrameIndex = null;
            await this.goToFrame(0);
            await this.loadSummary();  // Load summary when recording is loaded
            await this.loadCompare();  // Keep compare tab in sync with current baseline
            await this.loadIssues();  // Load issues when recording is loaded
            await this.loadDiagnostics();  // Load diagnostics when recording is loaded
            await this.loadTrajectoryLayerLocalizationSummary();
            await this.loadSignalsList();
            this.updateQuickChartValuesTable();
        } catch (error) {
            console.error('Error loading recording:', error);
            alert('Failed to load recording: ' + error.message);
        }
    }

    humanizeRecordingType(value) {
        const v = String(value || 'unknown');
        return v.replaceAll('_', ' ');
    }

    updateRecordingMetaBadges() {
        const typeBadge = document.getElementById('recording-type-badge');
        const topdownBadge = document.getElementById('topdown-badge');
        const meta = this.currentRecordingMeta || {};
        if (typeBadge) {
            const parts = [`type: ${this.humanizeRecordingType(meta.recording_type || 'unknown')}`];
            if (meta.source_recording) parts.push(`src: ${meta.source_recording}`);
            if (meta.perception_lock_source_recording) parts.push(`perc lock: ${meta.perception_lock_source_recording}`);
            if (meta.lock_source_recording) parts.push(`lock: ${meta.lock_source_recording}`);
            if (meta.control_lock_source_recording) parts.push(`ctrl lock: ${meta.control_lock_source_recording}`);
            typeBadge.textContent = parts.join(' | ');
            typeBadge.style.display = 'inline-flex';
            typeBadge.title = parts.join('\n');
        }
        const framesBadge = document.getElementById('scoring-frames-badge');
        if (framesBadge) {
            const sf = meta.scoring_frames || null;
            if (sf && !sf.error) {
                const lat = sf.lateral_error || {};
                const tb = sf.time_base || {};
                const ool = sf.out_of_lane || {};
                const hd = sf.heading || {};
                const fmt = (v) => (Number.isFinite(Number(v)) ? Number(v).toFixed(3) : '-');
                framesBadge.textContent = `lat: ${lat.frame || '-'} · clock: ${tb.mode || '-'} · ool: ${ool.frame || '-'} · hdg: ${hd.source || '-'}`;
                framesBadge.title = [
                    `Lateral error frame: ${lat.frame} (${lat.field})`,
                    `  scored RMSE ${fmt(lat.scored?.rmse_m)} m · lookahead ref_x RMSE ${fmt(lat.lookahead?.rmse_m)} m`,
                    `Time base: ${tb.mode} (${tb.field}; recorded/base ratio ${fmt(tb.recorded_over_base_ratio)})`,
                    `Out-of-lane frame: ${ool.frame || 'n/a'} (${ool.source || 'no GT lines'}; half-width ${fmt(ool.half_width_m)} m)`,
                    `Heading source: ${hd.source} (${hd.field || '-'})`,
                    'Source: tools/scoring_registry.py via backend/scoring_frames.py — same resolution as the scorer.',
                ].join('\n');
                const legacy = lat.frame !== 'at_car' || (tb.mode !== 'recorded_verified' && tb.mode !== 'unity_time');
                framesBadge.style.color = legacy ? '#ffb74d' : '#a5d6a7';
                framesBadge.style.borderColor = legacy ? '#8d6e00' : '#2e7d32';
                framesBadge.style.display = 'inline-flex';
            } else {
                framesBadge.style.display = 'none';
            }
        }
        const invBadge = document.getElementById('invariants-badge');
        if (invBadge) {
            const inv = meta.invariants || null;
            if (inv && !inv.error) {
                const fails = inv.FAIL || 0, warns = inv.WARN || 0;
                invBadge.textContent = fails ? `contracts: ${fails} FAIL${warns ? ` · ${warns} WARN` : ''}`
                    : warns ? `contracts: ${warns} WARN` : 'contracts: OK';
                const ids = [...(inv.fail_ids || []).map((x) => `FAIL ${x}`), ...(inv.warn_ids || []).map((x) => `WARN ${x}`)];
                invBadge.title = [
                    `Recording invariant lint: ${inv.PASS || 0} pass · ${warns} warn · ${fails} fail · ${inv.SKIP || 0} skip`,
                    ...ids,
                    'A FAIL is a convention/clock/frame defect in the recording — read it before any lateral number.',
                    `Details: /api/recording/${encodeURIComponent(this.currentRecording || '')}/invariants (add ?score=1 for the layer arithmetic check)`,
                ].join('\n');
                const col = fails ? ['#ef9a9a', '#b71c1c', '#2a1f1f'] : warns ? ['#ffb74d', '#8d6e00', '#2a261f'] : ['#a5d6a7', '#2e7d32', '#1f2a1f'];
                invBadge.style.color = col[0];
                invBadge.style.borderColor = col[1];
                invBadge.style.background = col[2];
                invBadge.style.display = 'inline-flex';
            } else {
                invBadge.style.display = 'none';
            }
        }
        if (topdownBadge) {
            const hasTop = Boolean(meta.topdown_available);
            topdownBadge.textContent = hasTop ? 'top-down: available' : 'top-down: unavailable';
            topdownBadge.style.color = hasTop ? '#4caf50' : '#ffb74d';
            topdownBadge.style.display = 'inline-flex';
        }
    }

    async loadDistanceFromStartSeries() {
        this.distanceFromStartSeries = null;
        this.distanceFromStartSeriesSource = 'none';
        if (!this.currentRecording) return;
        try {
            const data = await this.dataLoader.loadTimeSeries(
                ['vehicle/road_center_reference_t', 'derived/distance_m'],
                'derived/scoring_time_s'
            );
            const tSeries = data?.signals?.['vehicle/road_center_reference_t'] || null;
            const trackTotal = Number(this.trackCurveWindows?.total_length_m);
            const tSeriesFinite = Array.isArray(tSeries)
                ? tSeries
                    .map((x) => Number(x))
                    .filter((x) => Number.isFinite(x))
                : [];
            const hasTrackProgressVariation = tSeriesFinite.length > 1 && (() => {
                const first = tSeriesFinite[0];
                for (let i = 1; i < tSeriesFinite.length; i += 1) {
                    if (Math.abs(tSeriesFinite[i] - first) > 1e-6) return true;
                }
                return false;
            })();
            if (
                Array.isArray(tSeries)
                && Number.isFinite(trackTotal)
                && trackTotal > 0
                && hasTrackProgressVariation
            ) {
                this.distanceFromStartSeries = tSeries.map((tRaw) => {
                    const t = Number(tRaw);
                    if (!Number.isFinite(t)) return null;
                    if (t > 1.5) {
                        const d = ((t % trackTotal) + trackTotal) % trackTotal;
                        return d;
                    }
                    const tNorm = ((t % 1.0) + 1.0) % 1.0;
                    return tNorm * trackTotal;
                });
                this.distanceFromStartSeriesSource = 'track_progress';
            } else {
                this.distanceFromStartSeries = data?.signals?.['derived/distance_m'] || null;
                if (this.distanceFromStartSeries && Array.isArray(tSeries) && !hasTrackProgressVariation) {
                    this.distanceFromStartSeriesSource = 'integrated_speed_fallback_track_progress_flat';
                } else {
                    this.distanceFromStartSeriesSource = this.distanceFromStartSeries ? 'integrated_speed' : 'none';
                }
            }
        } catch (error) {
            console.warn('Could not load derived distance series:', error);
            this.distanceFromStartSeries = null;
            this.distanceFromStartSeriesSource = 'none';
        }
    }

    async loadRightLaneCenterBaseline() {
        this.rightLaneCenterBaseline = null;
        this.rightLaneCenterSource = 'none';
        if (!this.currentRecording) return;
        try {
            const data = await this.dataLoader.loadTimeSeries(
                ['vehicle/road_frame_lane_center_error', 'control/lateral_error'],
                'derived/scoring_time_s'
            );
            const laneCenterSeries = data?.signals?.['vehicle/road_frame_lane_center_error'] || null;
            const lateralErrorSeries = data?.signals?.['control/lateral_error'] || null;
            const pickedSeries = Array.isArray(laneCenterSeries) ? laneCenterSeries : lateralErrorSeries;
            if (!Array.isArray(pickedSeries) || pickedSeries.length === 0) return;
            const finite = pickedSeries
                .slice(0, Math.min(60, pickedSeries.length))
                .map((x) => Number(x))
                .filter((x) => Number.isFinite(x));
            if (finite.length === 0) return;
            finite.sort((a, b) => a - b);
            const mid = Math.floor(finite.length / 2);
            this.rightLaneCenterBaseline = finite.length % 2
                ? finite[mid]
                : 0.5 * (finite[mid - 1] + finite[mid]);
            this.rightLaneCenterSource = Array.isArray(laneCenterSeries)
                ? 'vehicle/road_frame_lane_center_error'
                : 'control/lateral_error';
        } catch (error) {
            console.warn('Could not load right-lane center baseline:', error);
            this.rightLaneCenterBaseline = null;
            this.rightLaneCenterSource = 'none';
        }
    }

    async loadTrackCurveWindows(trackName = this.expectedTrackKey) {
        this.trackCurveWindows = null;
        try {
            const data = await this.dataLoader.loadTrackCurveWindows(trackName);
            if (data && Array.isArray(data.curve_windows) && Number.isFinite(Number(data.total_length_m))) {
                this.trackCurveWindows = data;
                this.expectedTrackKey = String(data.track_key || trackName);
                return;
            }
        } catch (error) {
            console.warn(`Could not load track curve windows for ${trackName}:`, error);
        }
    }

    getExpectedCurveState(distanceMeters) {
        const tw = this.trackCurveWindows;
        if (!tw || !Array.isArray(tw.curve_windows) || !Number.isFinite(Number(tw.total_length_m))) {
            return null;
        }
        const total = Number(tw.total_length_m);
        if (!Number.isFinite(distanceMeters) || total <= 0) return null;

        const dNorm = ((Number(distanceMeters) % total) + total) % total;
        for (const c of tw.curve_windows) {
            const start = Number(c.start_m);
            const end = Number(c.end_m);
            if (Number.isFinite(start) && Number.isFinite(end) && dNorm >= start && dNorm < end) {
                return {
                    inCurve: true,
                    curveIndex: Number(c.curve_index) || null,
                    start,
                    end,
                    distanceNorm: dNorm,
                };
            }
        }

        let best = null;
        for (const c of tw.curve_windows) {
            const start = Number(c.start_m);
            if (!Number.isFinite(start)) continue;
            let delta = start - dNorm;
            if (delta < 0) delta += total;
            if (best === null || delta < best.delta) {
                best = { curveIndex: Number(c.curve_index) || null, start, delta };
            }
        }
        return {
            inCurve: false,
            distanceNorm: dNorm,
            nextCurveIndex: best ? best.curveIndex : null,
            nextCurveStart: best ? best.start : null,
            nextCurveDelta: best ? best.delta : null,
        };
    }

    updateExpectedCurveDisplays(frameIndex) {
        const frameDistanceElem = document.getElementById('frame-distance-from-start');
        const expectedElem = document.getElementById('frame-expected-curve-window');
        const d = this.distanceFromStartSeries && frameIndex < this.distanceFromStartSeries.length
            ? Number(this.distanceFromStartSeries[frameIndex])
            : null;
        if (frameDistanceElem) {
            frameDistanceElem.textContent = (d !== null && Number.isFinite(d))
                ? d.toFixed(2)
                : '-';
            frameDistanceElem.title = this.distanceFromStartSeriesSource === 'track_progress'
                ? 'Distance from track progress (road_center_reference_t)'
                : (this.distanceFromStartSeriesSource === 'integrated_speed_fallback_track_progress_flat'
                    ? 'Distance from integrated speed (track progress was flat in this recording)'
                    : (this.distanceFromStartSeriesSource === 'integrated_speed'
                        ? 'Distance from integrated speed (derived)'
                        : 'Distance source unavailable'));
        }
        if (!expectedElem) return;
        const state = this.getExpectedCurveState(d);
        if (!state) {
            expectedElem.textContent = '-';
            return;
        }
        if (state.inCurve) {
            expectedElem.textContent = `${this.expectedTrackKey}: CURVE C${state.curveIndex} (${state.start.toFixed(2)}-${state.end.toFixed(2)}m)`;
        } else if (state.nextCurveStart !== null && state.nextCurveDelta !== null) {
            expectedElem.textContent = `${this.expectedTrackKey}: STRAIGHT -> next C${state.nextCurveIndex} in ${state.nextCurveDelta.toFixed(2)}m (@${state.nextCurveStart.toFixed(2)}m)`;
        } else {
            expectedElem.textContent = `${this.expectedTrackKey}: STRAIGHT`;
        }
    }

    async loadTrajectoryLayerLocalizationSummary() {
        const setField = (id, value) => {
            const el = document.getElementById(id);
            if (el) el.textContent = value;
        };
        if (!this.currentRecording) return;
        const clipLimit = Number(this.summaryConfig?.trajectory?.x_clip_limit_m);
        try {
            const summary = await this.dataLoader.loadTrajectoryLayerLocalization(
                this.currentRecording,
                Number.isFinite(clipLimit) ? clipLimit : null
            );
            const b0 = Number(summary?.bands?.['0-8m']?.lateral_error_abs_m?.mean);
            const b1 = Number(summary?.bands?.['8-12m']?.lateral_error_abs_m?.mean);
            const b2 = Number(summary?.bands?.['12-20m']?.lateral_error_abs_m?.mean);
            const hint = String(summary?.localization_hint || '-');
            const clipRate = Number(summary?.x_clip_any_rate);
            const preclipP95 = Number(summary?.preclip_abs_max_p95_m);
            const dominantBand = (() => {
                const vals = [
                    { k: '0-8m', v: b0 },
                    { k: '8-12m', v: b1 },
                    { k: '12-20m', v: b2 },
                ].filter((x) => Number.isFinite(x.v));
                if (!vals.length) return '-';
                vals.sort((a, b) => b.v - a.v);
                return vals[0].k;
            })();
            setField('trajectory-layer-summary-hint', hint);
            setField('trajectory-layer-summary-dominant-band', dominantBand);
            setField('trajectory-layer-summary-xclip-rate', Number.isFinite(clipRate) ? `${(clipRate * 100).toFixed(1)}%` : '-');
            setField('trajectory-layer-summary-err-0-8m', Number.isFinite(b0) ? `${b0.toFixed(2)} m` : '-');
            setField('trajectory-layer-summary-err-8-12m', Number.isFinite(b1) ? `${b1.toFixed(2)} m` : '-');
            setField('trajectory-layer-summary-err-12-20m', Number.isFinite(b2) ? `${b2.toFixed(2)} m` : '-');
            setField('trajectory-layer-summary-preclip-p95', Number.isFinite(preclipP95) ? `${preclipP95.toFixed(2)} m` : '-');
        } catch (error) {
            console.warn('Could not load trajectory layer localization summary:', error);
            setField('trajectory-layer-summary-hint', 'error');
            setField('trajectory-layer-summary-dominant-band', '-');
            setField('trajectory-layer-summary-xclip-rate', '-');
            setField('trajectory-layer-summary-err-0-8m', '-');
            setField('trajectory-layer-summary-err-8-12m', '-');
            setField('trajectory-layer-summary-err-12-20m', '-');
            setField('trajectory-layer-summary-preclip-p95', '-');
        }
    }
    
    async loadSummary() {
        if (!this.currentRecording) return;
        
        const summaryContent = document.getElementById('summary-content');
        if (!summaryContent) return;
        
        summaryContent.innerHTML = '<p style="color: #888; text-align: center; padding: 2rem;">Loading summary...</p>';
        
        try {
            // Check if "Analyze to Failure" checkbox is checked
            const analyzeToFailure = document.getElementById('analyze-to-failure')?.checked || false;
            const url = `/api/recording/${this.currentRecording}/summary${analyzeToFailure ? '?analyze_to_failure=true' : ''}`;
            const response = await fetch(url);
            
            // Also load diagnostics for quick diagnosis (respect analyze_to_failure checkbox)
            let diagnostics = null;
            let topdownDiagnostics = null;
            try {
                const entryStartDistance = parseFloat(document.getElementById('diag-entry-start-distance')?.value || `${this.curveEntryStartDistanceM}`);
                const entryWindowDistance = parseFloat(document.getElementById('diag-entry-window-distance')?.value || `${this.curveEntryWindowDistanceM}`);
                const diagParams = new URLSearchParams();
                if (analyzeToFailure) diagParams.set('analyze_to_failure', 'true');
                if (Number.isFinite(entryStartDistance)) diagParams.set('curve_entry_start_distance_m', String(entryStartDistance));
                if (Number.isFinite(entryWindowDistance)) diagParams.set('curve_entry_window_distance_m', String(entryWindowDistance));
                const diagUrl = `/api/recording/${this.currentRecording}/diagnostics?${diagParams.toString()}`;
                const diagResponse = await fetch(diagUrl);
                if (diagResponse.ok) {
                    diagnostics = await diagResponse.json();
                }
            } catch (e) {
                console.warn('Could not load diagnostics:', e);
            }
            try {
                const tdResp = await fetch(`/api/recording/${this.currentRecording}/topdown-diagnostics`);
                if (tdResp.ok) {
                    topdownDiagnostics = await tdResp.json();
                }
            } catch (e) {
                console.warn('Could not load top-down diagnostics:', e);
            }
            if (!response.ok) {
                throw new Error(`HTTP ${response.status}: ${await response.text()}`);
            }
            
            const summary = await response.json();
            this.summaryConfig = summary.config || null;
            
            if (summary.error) {
                summaryContent.innerHTML = `<p style="color: #ff6b6b; text-align: center; padding: 2rem;">Error: ${summary.error}</p>`;
                return;
            }

            const failureStateCard = await this.buildFailureFrameStateCard(summary);
            
            // Build summary HTML
            let html = '<div style="padding: 1rem;">';
            
            // Perception Questions Runner
            html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
            html += '<h3 style="margin-top: 0; color: #4a90e2;">Perception Questions (Q1-Q8)</h3>';
            html += '<div style="display: flex; gap: 0.5rem; align-items: center; margin-bottom: 0.75rem;">';
            html += '<button id="run-perception-questions-btn" style="padding: 0.45rem 0.9rem; background: #4a90e2; color: white; border: none; border-radius: 4px; cursor: pointer;">Run Q Script</button>';
            html += '<span id="run-perception-questions-status" style="color: #a0a0a0; font-size: 0.9rem;">Run analyzer for this recording from PhilViz.</span>';
            html += '</div>';
            html += '<div id="run-perception-questions-parsed" style="margin-bottom: 0.5rem; color: #d0d0d0; font-size: 0.9rem;"></div>';
            html += '<pre id="run-perception-questions-output" style="display: none; white-space: pre-wrap; max-height: 260px; overflow-y: auto; padding: 0.75rem; border-radius: 4px; background: #1a1a1a; color: #d8d8d8; font-size: 0.82rem;"></pre>';
            html += '</div>';

            // Executive Summary
            html += '<div style="background: #2a2a2a; padding: 1.5rem; border-radius: 8px; margin-bottom: 1.5rem;">';
            html += '<h2 id="summary-section-executive" style="margin-top: 0; color: #4a90e2;">Executive Summary</h2>';

            if (summary.executive_summary.failure_detected) {
                html += `<div style="background: #3a1a1a; padding: 0.75rem; border-radius: 4px; border-left: 3px solid #ff6b6b; margin: 0.6rem 0 1rem;">`;
                html += `<strong style="color: #ff6b6b;">⚠️ Failure Detected:</strong> `;
                html += `Car went out of lane at frame ${summary.executive_summary.failure_frame} and stayed out (using ${summary.executive_summary.failure_detection_source || 'unknown'} data). `;
                if (summary.executive_summary.analyzed_to_failure) {
                    html += `<span style="color: #4caf50;">All metrics below are calculated only up to this point.</span>`;
                } else {
                    html += `<span style="color: #ffa500;">Check "Analyze to Failure" to scope metrics to the good portion.</span>`;
                }
                html += `</div>`;
            }

            html += `<div style="font-size: 2rem; font-weight: bold; color: ${summary.executive_summary.overall_score >= 80 ? '#4caf50' : summary.executive_summary.overall_score >= 60 ? '#ffa500' : '#ff6b6b'}; margin: 1rem 0;">`;
            html += `Overall Score: ${summary.executive_summary.overall_score.toFixed(1)}/100</div>`;

            const provenance = summary.recording_provenance || summary?.metadata?.recording_provenance || null;
            if (provenance) {
                const provPairs = [
                    ['Candidate', provenance.candidate_label || 'unknown'],
                    ['Version', provenance.software_version || 'unknown'],
                    ['Git', provenance.git_sha_short || provenance.git_sha_full || 'unknown'],
                    ['Replay', provenance.replay_type || 'unknown'],
                    ['Policy', provenance.policy_profile || 'unknown'],
                    ['Track', provenance.track_id || 'unknown'],
                ];
                html += '<div style="margin: 0.5rem 0 1rem; padding: 0.6rem; background: #1a1a1a; border-radius: 4px; font-size: 0.85rem;">';
                html += '<strong style="color: #9bdcff;">Recording Provenance</strong><br/>';
                html += provPairs.map(([k, v]) => `<span style="color:#888;">${k}:</span> ${this.escapeHtml(String(v))}`).join(' | ');
                html += '</div>';
            }
            
            if (summary.layer_scores && summary.layer_score_breakdown) {
                const scoreBD = summary.executive_summary?.score_breakdown ?? {};
                const layerWeights = scoreBD.layer_weights ?? {};
                const layerContribs = scoreBD.layer_weighted_contributions ?? {};
                const overallBase = Number(scoreBD.overall_base_score ?? summary.executive_summary?.overall_score ?? 0);
                const capReason = scoreBD.cap_reason ?? null;
                const finalScore = Number(summary.executive_summary?.overall_score ?? 0);

                html += '<div style="margin-top: 0.8rem; display: grid; grid-template-columns: repeat(auto-fit,minmax(220px,1fr)); gap: 0.5rem;">';
                const layerOrder = ['Safety', 'Trajectory', 'Control', 'Perception', 'LongitudinalComfort', 'SignalIntegrity'];
                layerOrder.forEach((layer) => {
                    const score = Number(summary.layer_scores[layer]);
                    if (!Number.isFinite(score)) return;
                    const color = score >= 80 ? '#4caf50' : (score >= 60 ? '#ffa500' : '#ff6b6b');
                    const breakdown = summary.layer_score_breakdown[layer];
                    const totalDeduction = Number(breakdown?.total_deduction ?? (100 - score));
                    const wt = Number(layerWeights[layer] ?? 0) * 100;
                    const contrib = Number(layerContribs[layer] ?? 0);
                    html += '<div style="background:#1a1a1a; border-radius:4px; padding:0.5rem 0.6rem;">';
                    html += `<div style="display:flex; justify-content:space-between;"><strong style="color:#9bdcff;">${this.escapeHtml(layer)}</strong><span style="color:${color};">${score.toFixed(1)}</span></div>`;
                    html += `<div style="font-size:0.8rem; color:#9fb3c8;">Base 100 − ${Number.isFinite(totalDeduction) ? totalDeduction.toFixed(1) : '–'} = ${score.toFixed(1)}</div>`;
                    if (wt > 0) {
                        html += `<div style="font-size:0.78rem; color:#7f8c98;">Wt ${wt.toFixed(1)}% → contributes <span style="color:#c8d8e8;">${contrib.toFixed(2)} pts</span></div>`;
                    }
                    const deductions = Array.isArray(breakdown?.deductions) ? breakdown.deductions : [];
                    const activeDeductions = deductions.filter((d) => Number(d?.value || 0) > 0.01).slice(0, 3);
                    if (activeDeductions.length > 0) {
                        html += '<div style="margin-top:0.25rem; font-size:0.78rem; color:#a8b4c0;">';
                        activeDeductions.forEach((d) => {
                            html += `<div>− ${this.escapeHtml(String(d.name || 'Deduction'))}: ${Number(d.value).toFixed(1)} <span style="color:#7f8c98;">(${this.escapeHtml(String(d.limit || 'n/a'))})</span></div>`;
                        });
                        html += '</div>';
                    }
                    html += '</div>';
                });
                html += '</div>';

                // Weighted-total footer
                const capNote = (capReason && capReason !== 'none')
                    ? ` <span style="color:#ffa500;">→ capped: ${this.escapeHtml(String(capReason))}</span>`
                    : '';
                html += `<div style="margin-top:0.4rem; padding:0.35rem 0.6rem; background:#111; border-radius:4px; font-size:0.82rem; color:#9fb3c8;">`;
                html += `Weighted total: <strong style="color:#c8d8e8;">${overallBase.toFixed(2)}</strong>${capNote}`;
                html += ` → <strong style="color:${finalScore >= 80 ? '#4caf50' : (finalScore >= 60 ? '#ffa500' : '#ff6b6b')};">${finalScore.toFixed(1)} / 100</strong>`;
                html += `</div>`;
            }
            
            // Show analysis scope indicator
            let scope_indicator = '';
            if (summary.executive_summary.analyzed_to_failure && summary.executive_summary.failure_detected) {
                scope_indicator = `<span style="color: #4caf50; font-weight: bold;">📊 Metrics calculated up to failure point (frame ${summary.executive_summary.failure_frame})</span>`;
            } else if (summary.executive_summary.failure_detected) {
                scope_indicator = `<span style="color: #ffa500;">📊 Metrics calculated for full drive (failure occurred at frame ${summary.executive_summary.failure_frame})</span>`;
            } else {
                scope_indicator = `<span style="color: #a0a0a0;">📊 Metrics calculated for full drive</span>`;
            }
            
            const centeredness = summary.path_tracking?.time_in_lane_centered;
            const centerednessText = centeredness !== undefined && centeredness !== null
                ? ` | Centeredness (±0.5m): ${centeredness.toFixed(1)}%`
                : '';
            html += `<div style="color: #a0a0a0; margin-bottom: 1rem;">Drive Duration: ${summary.executive_summary.drive_duration.toFixed(1)}s | Frames: ${summary.executive_summary.total_frames} | Success Rate: ${summary.executive_summary.success_rate.toFixed(1)}%${centerednessText}</div>`;
            
            html += '<h3 style="margin: 1rem 0 0.5rem; color: #9bdcff;">System Health</h3>';
            // Unity timing health
            const unityGapMax = summary.system_health?.unity_time_gap_max ?? null;
            const unityGapCount = summary.system_health?.unity_time_gap_count ?? null;
            if (unityGapMax !== null && unityGapCount !== null) {
                const gapColor = unityGapCount > 0 || unityGapMax > 0.2 ? '#ff6b6b' : '#4caf50';
                const gapStatus = unityGapCount > 0 || unityGapMax > 0.2 ? '⚠️ Hitch Detected' : '✓ No Hitch';
                html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Unity Timing Health</h3>';
                html += '<table style="width: 100%; color: #e0e0e0;">';
                html += `<tr><td>Status:</td><td style="text-align: right; color: ${gapColor};">${gapStatus}</td></tr>`;
                html += `<tr><td>Max Unity Time Gap:</td><td style="text-align: right; color: ${gapColor};">${unityGapMax.toFixed(3)}s</td></tr>`;
                html += `<tr><td>Gaps > 0.2s:</td><td style="text-align: right; color: ${gapColor};">${unityGapCount}</td></tr>`;
                html += '</table></div>';
            }

            html += `<div style="margin-bottom: 1rem; padding: 0.5rem; background: #2a2a2a; border-radius: 4px;">${scope_indicator}</div>`;

            html += '<div style="display:flex; flex-wrap:wrap; gap:0.4rem; margin-bottom: 0.4rem;">';
            const navTargets = [
                ['Executive', 'summary-section-executive'],
                ['Transport', 'summary-section-transport-contracts'],
                ['SpeedIntent', 'summary-section-speed-intent'],
                ['RunIntent', 'summary-section-run-intent'],
                ['ACCComfort', 'summary-section-acc-comfort-contract'],
                ['Perception', 'summary-section-perception'],
                ['Trajectory', 'summary-section-trajectory'],
                ['PathTracking', 'summary-section-path-tracking'],
                ['PassengerComfort', 'summary-section-passenger-comfort'],
                ['ControllerDiag', 'summary-section-controller-diagnostics'],
                ['Longitudinal', 'summary-section-longitudinal'],
                ['Safety', 'summary-section-safety'],
                ['Timing', 'summary-section-latency-sync'],
                ['Diagnostics', 'summary-section-diagnostics'],
            ];
            navTargets.forEach(([label, target]) => {
                html += `<button onclick="document.getElementById('${target}')?.scrollIntoView({behavior:'smooth', block:'start'})" style="padding:0.25rem 0.55rem; background:#1a1a1a; color:#cfd8dc; border:1px solid #444; border-radius:4px; cursor:pointer; font-size:0.8rem;">${label}</button>`;
            });
            html += '</div>';

            if (failureStateCard) {
                const p = failureStateCard.perception;
                const gt = failureStateCard.groundTruth;
                const tr = failureStateCard.trajectory;
                const ctrl = failureStateCard.control;
                const staleColor = p.usingStaleData ? '#ff6b6b' : '#4caf50';
                html += '<div style="margin-top: 1rem; background: #1f2430; border: 1px solid #3b4252; padding: 1rem; border-radius: 8px;">';
                html += '<h3 style="margin-top: 0; color: #9bdcff;">Failure-Frame Upstream State</h3>';
                html += '<table style="width: 100%; color: #e0e0e0; font-size: 0.9rem;">';
                html += `<tr><td>Failure Frame</td><td style="text-align: right;"><strong>${failureStateCard.failureFrame}</strong></td></tr>`;
                html += `<tr><td>Lanes Detected</td><td style="text-align: right;">${p.numLanesDetected ?? '-'}</td></tr>`;
                html += `<tr><td>Perception Left/Right</td><td style="text-align: right;">${p.leftLaneX !== null ? p.leftLaneX.toFixed(3) : '-'} / ${p.rightLaneX !== null ? p.rightLaneX.toFixed(3) : '-'}</td></tr>`;
                html += `<tr><td>Perception Center vs GT Center</td><td style="text-align: right;">${p.centerX !== null ? p.centerX.toFixed(3) : '-'} / ${gt.laneCenterX !== null ? gt.laneCenterX.toFixed(3) : '-'}</td></tr>`;
                html += `<tr><td>GT-Perception Center Mismatch</td><td style="text-align: right;">${failureStateCard.gtVsPerceptionCenterMismatchM !== null ? failureStateCard.gtVsPerceptionCenterMismatchM.toFixed(3) + 'm' : '-'}</td></tr>`;
                html += `<tr><td>Using Stale Perception</td><td style="text-align: right; color: ${staleColor};">${p.usingStaleData ? 'YES' : 'NO'}</td></tr>`;
                html += `<tr><td>Stale Reason</td><td style="text-align: right;">${this.escapeHtml(p.staleReason || '-')}</td></tr>`;
                html += `<tr><td>Trajectory Ref X / Heading</td><td style="text-align: right;">${tr.refX !== null ? tr.refX.toFixed(3) : '-'} / ${tr.refHeading !== null ? tr.refHeading.toFixed(3) : '-'}</td></tr>`;
                html += `<tr><td>Control Lateral Error / Steering</td><td style="text-align: right;">${ctrl.lateralError !== null ? ctrl.lateralError.toFixed(3) : '-'} / ${ctrl.steering !== null ? ctrl.steering.toFixed(3) : '-'}</td></tr>`;
                html += '</table>';
                html += `<div style="margin-top: 0.75rem;"><button style="padding: 0.3rem 0.8rem; background: #4a90e2; color: white; border: none; border-radius: 4px; cursor: pointer;" onclick="window.visualizer.jumpToFrame(${failureStateCard.failureFrame})">Jump to Failure Frame →</button></div>`;
                html += '</div>';
            }
            
            if (summary.executive_summary.key_issues && summary.executive_summary.key_issues.length > 0) {
                html += '<div style="margin-top: 1rem;"><strong style="color: #ff6b6b;">Key Issues:</strong><ul style="margin: 0.5rem 0; padding-left: 1.5rem; color: #ff6b6b;">';
                summary.executive_summary.key_issues.forEach(issue => {
                    html += `<li>${issue}</li>`;
                });
                html += '</ul></div>';
            }
            html += '</div>';
            
            // Quick Diagnosis Section (if diagnostics available)
            if (diagnostics && !diagnostics.error && diagnostics.diagnosis) {
                const diag = diagnostics.diagnosis;
                const primaryIssue = diag.primary_issue || 'unknown';
                const trajScore = diag.trajectory_score || 0;
                const ctrlScore = diag.control_score || 0;

                let diagnosisColor = '#4caf50';
                let diagnosisText = 'No dominant root-cause signal';
                if (primaryIssue === 'trajectory') {
                    if (trajScore < 70) {
                        diagnosisColor = '#ff6b6b';
                        diagnosisText = 'Trajectory-limited symptoms detected';
                    } else if (trajScore < 80) {
                        diagnosisColor = '#ffa500';
                        diagnosisText = 'Trajectory may be contributing';
                    }
                } else if (primaryIssue === 'control') {
                    if (ctrlScore < 70) {
                        diagnosisColor = '#ff6b6b';
                        diagnosisText = 'Control-limited symptoms detected';
                    } else if (ctrlScore < 80) {
                        diagnosisColor = '#ffa500';
                        diagnosisText = 'Control may be contributing';
                    }
                }

                html += `<div id="summary-section-diagnostics" style="background: #2a2a2a; padding: 0.75rem 1rem; border-radius: 8px; margin-bottom: 1.25rem; border-left: 4px solid ${diagnosisColor}; display:flex; justify-content:space-between; align-items:center; gap:0.75rem;">`;
                html += `<div style="color: #e0e0e0; font-size: 0.92rem;"><strong style="color:${diagnosisColor};">Diagnostics pointer:</strong> ${this.escapeHtml(diagnosisText)}. Deep root-cause remains in Diagnostics tab.</div>`;
                html += '<button onclick="window.visualizer.switchTab(\'diagnostics\')" style="padding: 0.4rem 0.8rem; background: #4a90e2; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.85rem; white-space: nowrap;">Open Diagnostics →</button>';
                html += '</div>';
            }

            const withLimitHint = (text, color, limitText) => {
                const isNonGreen = color && color !== '#4caf50' && color !== '#e0e0e0' && color !== '#888';
                if (!isNonGreen || !limitText) return text;
                return `${text} <span style="color:#a0a0a0;">(limit: ${limitText})</span>`;
            };

            const latencySync = summary.latency_sync || null;
            if (latencySync && typeof latencySync === 'object') {
                const e2e = latencySync.e2e || {};
                const e2eStats = e2e.stats_ms || {};
                const e2eP95 = Number(e2eStats.p95);
                const e2eLimit = Number(e2e.limit_p95_ms);
                const e2eAvailable = String(e2e.availability || '').toLowerCase() === 'available'
                    && Number.isFinite(e2eP95);
                const e2ePass = e2e.pass === true;
                let e2eColor = '#888';
                let e2eText = 'N/A';
                if (e2eAvailable) {
                    e2eColor = e2ePass ? '#4caf50' : '#ff6b6b';
                    e2eText = `${e2eP95.toFixed(1)} ms`;
                    if (!e2ePass && Number.isFinite(e2eLimit)) {
                        e2eText += ` (limit: <=${e2eLimit.toFixed(1)} ms)`;
                    }
                }

                const sync = latencySync.sync_alignment || {};
                const syncWindow = Number(sync.alignment_window_ms);
                const syncRateLimit = Number(sync.contract_misaligned_rate_limit);
                const trajP95 = Number(sync?.dt_cam_traj_ms?.p95);
                const ctrlP95 = Number(sync?.dt_cam_control_ms?.p95);
                const misalignedRate = Number(sync.contract_misaligned_rate);
                const syncAvailability = String(sync.availability || '').toLowerCase();
                const syncAvailable = syncAvailability === 'available';
                const syncPass = sync.pass === true;
                const syncOverallStatus = String(latencySync?.overall?.status || '').toLowerCase();
                let syncColor = '#888';
                let syncText = 'N/A';
                let syncDetailsText = 'N/A';
                if (syncAvailable) {
                    const syncParts = [];
                    if (Number.isFinite(trajP95)) syncParts.push(`traj p95 ${trajP95.toFixed(1)} ms`);
                    if (Number.isFinite(ctrlP95)) syncParts.push(`control p95 ${ctrlP95.toFixed(1)} ms`);
                    if (Number.isFinite(misalignedRate)) syncParts.push(`misaligned ${(misalignedRate * 100).toFixed(2)}%`);
                    if (Number.isFinite(syncWindow)) syncParts.push(`limit p95 <=${syncWindow.toFixed(1)} ms`);
                    if (Number.isFinite(syncRateLimit)) syncParts.push(`limit rate <=${(syncRateLimit * 100).toFixed(2)}%`);
                    if (syncParts.length > 0) {
                        syncDetailsText = syncParts.join(' | ');
                    }
                    if (syncPass) {
                        syncColor = '#4caf50';
                        syncText = 'GOOD';
                    } else {
                        syncColor = '#ff6b6b';
                        const failed = [];
                        if (Number.isFinite(trajP95) && Number.isFinite(syncWindow) && trajP95 > syncWindow) {
                            failed.push(`dt_cam_traj_p95 ${trajP95.toFixed(1)} ms (limit: <=${syncWindow.toFixed(1)} ms)`);
                        }
                        if (Number.isFinite(ctrlP95) && Number.isFinite(syncWindow) && ctrlP95 > syncWindow) {
                            failed.push(`dt_cam_control_p95 ${ctrlP95.toFixed(1)} ms (limit: <=${syncWindow.toFixed(1)} ms)`);
                        }
                        if (
                            Number.isFinite(misalignedRate)
                            && Number.isFinite(syncRateLimit)
                            && misalignedRate > syncRateLimit
                        ) {
                            failed.push(
                                `misaligned_rate ${(misalignedRate * 100).toFixed(2)}% (limit: <=${(syncRateLimit * 100).toFixed(2)}%)`
                            );
                        }
                        if (failed.length > 0) {
                            syncText = `POOR - ${failed[0]}`;
                        } else if (syncOverallStatus === 'warn') {
                            syncColor = '#ffa500';
                            syncText = 'WARN';
                        } else {
                            syncText = 'POOR';
                        }
                    }
                } else if (syncOverallStatus === 'warn') {
                    syncColor = '#ffa500';
                    syncText = 'WARN';
                }

                const cadence = latencySync.cadence || {};
                const cadenceStats = cadence.stats_ms || {};
                const cadenceLimits = cadence.limits || {};
                const cadenceP95 = Number(cadenceStats.p95);
                const cadenceMax = Number(cadenceStats.max);
                const cadenceIrregularRate = Number(cadence.irregular_rate);
                const cadenceSevereRate = Number(cadence.severe_irregular_rate);
                const cadenceIrregularLimit = Number(cadenceLimits.irregular_rate_max);
                const cadenceSevereLimit = Number(cadenceLimits.severe_irregular_rate_max);
                const cadenceTuningDtP95Limit = Number(cadenceLimits.dt_p95_ms_max);
                const cadenceTuningDtMaxLimit = Number(cadenceLimits.dt_max_ms_max);
                const cadenceTuningValid = cadence.tuning_valid === true;
                const cadenceAvailability = String(cadence.availability || '').toLowerCase();
                const cadenceAvailable = cadenceAvailability === 'available';
                const cadencePass = cadence.pass === true;
                let cadenceColor = '#888';
                let cadenceText = 'N/A';
                let cadenceDetailsText = 'N/A';
                let tuningColor = '#888';
                let tuningText = 'N/A';
                if (cadenceAvailable) {
                    const cadenceParts = [];
                    if (Number.isFinite(cadenceP95)) cadenceParts.push(`dt p95 ${cadenceP95.toFixed(1)} ms`);
                    if (Number.isFinite(cadenceMax)) cadenceParts.push(`dt max ${cadenceMax.toFixed(1)} ms`);
                    if (Number.isFinite(cadenceIrregularRate)) cadenceParts.push(`irregular ${(cadenceIrregularRate * 100).toFixed(2)}%`);
                    if (Number.isFinite(cadenceSevereRate)) cadenceParts.push(`severe ${(cadenceSevereRate * 100).toFixed(2)}%`);
                    if (Number.isFinite(cadenceIrregularLimit)) cadenceParts.push(`limit irregular <=${(cadenceIrregularLimit * 100).toFixed(2)}%`);
                    if (Number.isFinite(cadenceSevereLimit)) cadenceParts.push(`limit severe <=${(cadenceSevereLimit * 100).toFixed(2)}%`);
                    if (cadenceParts.length > 0) {
                        cadenceDetailsText = cadenceParts.join(' | ');
                    }
                    if (cadencePass) {
                        cadenceColor = '#4caf50';
                        cadenceText = 'GOOD';
                    } else {
                        cadenceColor = '#ff6b6b';
                        const failed = [];
                        if (
                            Number.isFinite(cadenceIrregularRate)
                            && Number.isFinite(cadenceIrregularLimit)
                            && cadenceIrregularRate > cadenceIrregularLimit
                        ) {
                            failed.push(
                                `irregular ${(cadenceIrregularRate * 100).toFixed(2)}% (limit: <=${(cadenceIrregularLimit * 100).toFixed(2)}%)`
                            );
                        }
                        if (
                            Number.isFinite(cadenceSevereRate)
                            && Number.isFinite(cadenceSevereLimit)
                            && cadenceSevereRate > cadenceSevereLimit
                        ) {
                            failed.push(
                                `severe ${(cadenceSevereRate * 100).toFixed(2)}% (limit: <=${(cadenceSevereLimit * 100).toFixed(2)}%)`
                            );
                        }
                        cadenceText = failed.length > 0 ? `POOR - ${failed[0]}` : 'POOR';
                    }
                    tuningColor = cadenceTuningValid ? '#4caf50' : '#ff6b6b';
                    if (Number.isFinite(cadenceTuningDtP95Limit) && Number.isFinite(cadenceTuningDtMaxLimit)) {
                        tuningText = `${cadenceTuningValid ? 'VALID' : 'INVALID'} (dt_p95<=${cadenceTuningDtP95Limit.toFixed(1)} ms, dt_max<=${cadenceTuningDtMaxLimit.toFixed(1)} ms, severe<=${(cadenceSevereLimit * 100).toFixed(2)}%)`;
                    } else {
                        tuningText = cadenceTuningValid ? 'VALID' : 'INVALID';
                    }
                }

                html += '<div id="summary-section-latency-sync" style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1.5rem; border-left: 4px solid #4a90e2;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Latency & Sync</h3>';
                html += '<table style="width: 100%; color: #e0e0e0;">';
                html += `<tr><td>E2E Control Latency (P95):</td><td style="text-align: right; color: ${e2eColor};">${e2eText}</td></tr>`;
                html += `<tr><td>Sync/Alignment Health:</td><td style="text-align: right; color: ${syncColor};">${syncText}</td></tr>`;
                html += `<tr><td style="color:#a0a0a0;">Sync Metrics:</td><td style="text-align: right; color: #a0a0a0;">${syncDetailsText}</td></tr>`;
                html += `<tr><td>Cadence Health:</td><td style="text-align: right; color: ${cadenceColor};">${cadenceText}</td></tr>`;
                html += `<tr><td style="color:#a0a0a0;">Cadence Metrics:</td><td style="text-align: right; color: #a0a0a0;">${cadenceDetailsText}</td></tr>`;
                html += `<tr><td>Tuning Valid:</td><td style="text-align: right; color: ${tuningColor};">${tuningText}</td></tr>`;
                html += '</table>';
                html += '</div>';
            }

            const transportContract = summary.transport_contract || null;
            if (transportContract && typeof transportContract === 'object' && String(transportContract.availability || '').toLowerCase() === 'available') {
                const queue = transportContract.packet_queue_depth || {};
                const payloadQueue = transportContract.payload_queue_depth || {};
                const skipped = transportContract.skipped_unity_frames || {};
                const packetAge = transportContract.packet_age_ms || {};
                const payloadAge = transportContract.payload_oldest_age_ms || {};
                const payloadBytes = transportContract.payload_bytes || {};
                const selectedAge = transportContract.payload_selected_age_ms || {};
                const drained = transportContract.payload_drained_count || {};
                const maxDrainedAge = transportContract.payload_max_drained_age_ms || {};
                const queueAfterSelect = transportContract.payload_server_queue_depth_after_select || {};
                const oldestAfterSelect = transportContract.payload_server_oldest_age_ms_after_select || {};
                const joinWait = transportContract.join_wait_ms || {};
                const packetSupersededCamera = transportContract.packet_superseded_camera_count || {};
                const packetSupersededVehicle = transportContract.packet_superseded_vehicle_count || {};
                const fvDelta = transportContract.front_vehicle_time_delta_ms || {};
                const fvFrameDelta = transportContract.front_vehicle_frame_delta || {};
                const frontAge = transportContract.front_age_ms || {};
                const vehicleAge = transportContract.vehicle_age_ms || {};
                const coherencePassRate = Number(transportContract.coherence_pass_rate);
                const completeButIncoherentRate = Number(transportContract.complete_but_incoherent_rate);
                const sourceContextQueue = transportContract.source_context_queue_depth || {};
                const sourceContextFrameDelta = transportContract.source_context_frame_delta || {};
                const sourceContextTimeDelta = transportContract.source_context_time_delta_ms || {};
                const limits = transportContract.limits || {};
                const completeness = Number(transportContract.packet_completeness_rate);
                const fallbackRate = Number(transportContract.fallback_active_rate);
                const falseCooldownRate = Number(transportContract.false_teleport_cooldown_rate);
                const suppressedRate = Number(transportContract.teleport_guard_suppressed_rate);
                const continuitySuspectRate = Number(transportContract.teleport_continuity_suspect_rate);
                const fallbackColor = Number.isFinite(fallbackRate) && fallbackRate > Number(limits.fallback_active_rate_max_pct ?? 1.0) ? '#ff6b6b' : '#4caf50';
                const completenessColor = Number.isFinite(completeness) && completeness < Number(limits.packet_completeness_rate_min_pct ?? 99.0) ? '#ff6b6b' : '#4caf50';
                html += '<div id="summary-section-transport-contracts" style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1.5rem; border-left: 4px solid #4a90e2;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Transport & Contracts</h3>';
                html += '<table style="width: 100%; color: #e0e0e0;">';
                html += `<tr><td>Packet Mode:</td><td style="text-align: right;">${this.escapeHtml(String(transportContract.packet_mode || 'unknown'))}</td></tr>`;
                html += `<tr><td>Consume Policy / Fresh Rate:</td><td style="text-align: right;">${this.escapeHtml(String(transportContract.consume_policy || 'n/a'))} / ${Number.isFinite(Number(transportContract.payload_selected_fresh_rate)) ? Number(transportContract.payload_selected_fresh_rate).toFixed(1) + '%' : 'N/A'}</td></tr>`;
                html += `<tr><td>Selection Source / Fallback:</td><td style="text-align: right;">${this.escapeHtml(String(transportContract.payload_selection_source_mode || 'n/a'))} / ${this.escapeHtml(String(transportContract.payload_selection_fallback_reason_mode || 'none'))}</td></tr>`;
                html += `<tr><td>Join Source / Key-Present:</td><td style="text-align: right;">${this.escapeHtml(String(transportContract.join_source_mode || 'unknown'))} / ${Number.isFinite(Number(transportContract.join_key_present_rate)) ? Number(transportContract.join_key_present_rate).toFixed(1) + '%' : 'N/A'}</td></tr>`;
                html += `<tr><td>Join Failure / Side / Selected Contract:</td><td style="text-align: right;">${this.escapeHtml(String(transportContract.join_failure_reason_mode || 'none'))} / ${this.escapeHtml(String(transportContract.join_failure_side_mode || 'none'))} / ${this.escapeHtml(String(transportContract.selected_failure_contract_reason_mode || 'none'))}</td></tr>`;
                html += `<tr><td>Selected Stage / Bundle Close:</td><td style="text-align: right;">${this.escapeHtml(String(transportContract.selected_failure_source_stage_mode || 'none'))} / ${this.escapeHtml(String(transportContract.source_bundle_close_reason_mode || 'none'))}</td></tr>`;
                html += `<tr><td>Packet Completeness:</td><td style="text-align: right; color: ${completenessColor};">${Number.isFinite(completeness) ? completeness.toFixed(1) + '%' : 'N/A'}${Number.isFinite(Number(limits.packet_completeness_rate_min_pct)) ? ` <span style="color:#a0a0a0;">(limit: >=${Number(limits.packet_completeness_rate_min_pct).toFixed(1)}%)</span>` : ''}</td></tr>`;
                html += `<tr><td>Packet Fallback Active:</td><td style="text-align: right; color: ${fallbackColor};">${Number.isFinite(fallbackRate) ? fallbackRate.toFixed(1) + '%' : 'N/A'}${Number.isFinite(Number(limits.fallback_active_rate_max_pct)) ? ` <span style="color:#a0a0a0;">(limit: <=${Number(limits.fallback_active_rate_max_pct).toFixed(1)}%)</span>` : ''}</td></tr>`;
                html += `<tr><td>Fallback Reason Mode:</td><td style="text-align: right;">${this.escapeHtml(String(transportContract.fallback_reason_mode || 'none'))}</td></tr>`;
                html += `<tr><td>Coherence Pass / Complete-but-Incoherent / Reason:</td><td style="text-align: right;">${Number.isFinite(coherencePassRate) ? coherencePassRate.toFixed(1) + '%' : 'N/A'} / ${Number.isFinite(completeButIncoherentRate) ? completeButIncoherentRate.toFixed(1) + '%' : 'N/A'} / ${this.escapeHtml(String(transportContract.coherence_reason_mode || 'coherent'))}</td></tr>`;
                html += `<tr><td>Queue Depth (P50/P95/Max):</td><td style="text-align: right;">${Number.isFinite(Number(queue.p50)) ? Number(queue.p50).toFixed(1) : 'N/A'} / ${Number.isFinite(Number(queue.p95)) ? Number(queue.p95).toFixed(1) : 'N/A'} / ${Number.isFinite(Number(queue.max)) ? Number(queue.max).toFixed(1) : 'N/A'}</td></tr>`;
                html += `<tr><td>Payload Queue / Age / Bytes (P95):</td><td style="text-align: right;">${Number.isFinite(Number(payloadQueue.p95)) ? Number(payloadQueue.p95).toFixed(1) : 'N/A'} / ${Number.isFinite(Number(payloadAge.p95)) ? Number(payloadAge.p95).toFixed(1) + ' ms' : 'N/A'} / ${Number.isFinite(Number(payloadBytes.p95)) ? Number(payloadBytes.p95).toFixed(0) : 'N/A'}</td></tr>`;
                html += `<tr><td>Selected Age / Drained / MaxDrainedAge (P95):</td><td style="text-align: right;">${Number.isFinite(Number(selectedAge.p95)) ? Number(selectedAge.p95).toFixed(1) + ' ms' : 'N/A'} / ${Number.isFinite(Number(drained.p95)) ? Number(drained.p95).toFixed(1) : 'N/A'} / ${Number.isFinite(Number(maxDrainedAge.p95)) ? Number(maxDrainedAge.p95).toFixed(1) + ' ms' : 'N/A'}</td></tr>`;
                html += `<tr><td>Queue After Select / Oldest After (P95):</td><td style="text-align: right;">${Number.isFinite(Number(queueAfterSelect.p95)) ? Number(queueAfterSelect.p95).toFixed(1) : 'N/A'} / ${Number.isFinite(Number(oldestAfterSelect.p95)) ? Number(oldestAfterSelect.p95).toFixed(1) + ' ms' : 'N/A'}</td></tr>`;
                html += `<tr><td>Skipped Unity Frames (P50/P95/Max):</td><td style="text-align: right;">${Number.isFinite(Number(skipped.p50)) ? Number(skipped.p50).toFixed(1) : 'N/A'} / ${Number.isFinite(Number(skipped.p95)) ? Number(skipped.p95).toFixed(1) : 'N/A'} / ${Number.isFinite(Number(skipped.max)) ? Number(skipped.max).toFixed(1) : 'N/A'}</td></tr>`;
                html += `<tr><td>Packet Age (P50/P95/Max):</td><td style="text-align: right;">${Number.isFinite(Number(packetAge.p50)) ? Number(packetAge.p50).toFixed(1) : 'N/A'} / ${Number.isFinite(Number(packetAge.p95)) ? Number(packetAge.p95).toFixed(1) : 'N/A'} / ${Number.isFinite(Number(packetAge.max)) ? Number(packetAge.max).toFixed(1) : 'N/A'} ms</td></tr>`;
                html += `<tr><td>Join Wait (P50/P95/Max):</td><td style="text-align: right;">${Number.isFinite(Number(joinWait.p50)) ? Number(joinWait.p50).toFixed(1) : 'N/A'} / ${Number.isFinite(Number(joinWait.p95)) ? Number(joinWait.p95).toFixed(1) : 'N/A'} / ${Number.isFinite(Number(joinWait.max)) ? Number(joinWait.max).toFixed(1) : 'N/A'} ms</td></tr>`;
                html += `<tr><td>Front ↔ Vehicle Δt (P50/P95/Max):</td><td style="text-align: right;">${Number.isFinite(Number(fvDelta.p50)) ? Number(fvDelta.p50).toFixed(1) : 'N/A'} / ${Number.isFinite(Number(fvDelta.p95)) ? Number(fvDelta.p95).toFixed(1) : 'N/A'} / ${Number.isFinite(Number(fvDelta.max)) ? Number(fvDelta.max).toFixed(1) : 'N/A'} ms</td></tr>`;
                html += `<tr><td>Front ↔ Vehicle Δframe (P50/P95/Max):</td><td style="text-align: right;">${Number.isFinite(Number(fvFrameDelta.p50)) ? Number(fvFrameDelta.p50).toFixed(1) : 'N/A'} / ${Number.isFinite(Number(fvFrameDelta.p95)) ? Number(fvFrameDelta.p95).toFixed(1) : 'N/A'} / ${Number.isFinite(Number(fvFrameDelta.max)) ? Number(fvFrameDelta.max).toFixed(1) : 'N/A'}</td></tr>`;
                html += `<tr><td>Front / Vehicle Age (P95):</td><td style="text-align: right;">${Number.isFinite(Number(frontAge.p95)) ? Number(frontAge.p95).toFixed(1) + ' ms' : 'N/A'} / ${Number.isFinite(Number(vehicleAge.p95)) ? Number(vehicleAge.p95).toFixed(1) + ' ms' : 'N/A'}</td></tr>`;
                html += `<tr><td>Source Context Queue / Δframe / Δt (P95):</td><td style="text-align: right;">${Number.isFinite(Number(sourceContextQueue.p95)) ? Number(sourceContextQueue.p95).toFixed(1) : 'N/A'} / ${Number.isFinite(Number(sourceContextFrameDelta.p95)) ? Number(sourceContextFrameDelta.p95).toFixed(1) : 'N/A'} / ${Number.isFinite(Number(sourceContextTimeDelta.p95)) ? Number(sourceContextTimeDelta.p95).toFixed(1) + ' ms' : 'N/A'}</td></tr>`;
                html += `<tr><td>Bundle Deadline / Age / Inflight (P95):</td><td style="text-align: right;">${Number.isFinite(Number((transportContract.source_bundle_deadline_ms || {}).p95)) ? Number((transportContract.source_bundle_deadline_ms || {}).p95).toFixed(1) + ' ms' : 'N/A'} / ${Number.isFinite(Number((transportContract.source_bundle_age_ms || {}).p95)) ? Number((transportContract.source_bundle_age_ms || {}).p95).toFixed(1) + ' ms' : 'N/A'} / ${Number.isFinite(Number((transportContract.source_bundle_inflight_count || {}).p95)) ? Number((transportContract.source_bundle_inflight_count || {}).p95).toFixed(1) : 'N/A'}</td></tr>`;
                html += `<tr><td>Bundle Vehicle Built / Enqueued / Sent:</td><td style="text-align: right;">${Number.isFinite(Number(transportContract.source_bundle_vehicle_state_built_rate)) ? Number(transportContract.source_bundle_vehicle_state_built_rate).toFixed(1) + '%' : 'N/A'} / ${Number.isFinite(Number(transportContract.source_bundle_vehicle_state_enqueued_rate)) ? Number(transportContract.source_bundle_vehicle_state_enqueued_rate).toFixed(1) + '%' : 'N/A'} / ${Number.isFinite(Number(transportContract.source_bundle_vehicle_state_sent_rate)) ? Number(transportContract.source_bundle_vehicle_state_sent_rate).toFixed(1) + '%' : 'N/A'}</td></tr>`;
                html += `<tr><td>Bundle Camera Requested / Sent / Superseded:</td><td style="text-align: right;">${Number.isFinite(Number(transportContract.source_bundle_camera_requested_rate)) ? Number(transportContract.source_bundle_camera_requested_rate).toFixed(1) + '%' : 'N/A'} / ${Number.isFinite(Number(transportContract.source_bundle_camera_sent_rate)) ? Number(transportContract.source_bundle_camera_sent_rate).toFixed(1) + '%' : 'N/A'} / ${Number.isFinite(Number(transportContract.source_bundle_superseded_before_send_rate)) ? Number(transportContract.source_bundle_superseded_before_send_rate).toFixed(1) + '%' : 'N/A'}</td></tr>`;
                html += `<tr><td>Camera Request Attempted / Accepted / Rejected:</td><td style="text-align: right;">${Number.isFinite(Number(transportContract.source_camera_request_attempted_rate)) ? Number(transportContract.source_camera_request_attempted_rate).toFixed(1) + '%' : 'N/A'} / ${Number.isFinite(Number(transportContract.source_camera_request_accepted_rate)) ? Number(transportContract.source_camera_request_accepted_rate).toFixed(1) + '%' : 'N/A'} / ${this.escapeHtml(String(transportContract.source_camera_request_rejected_reason_mode || 'none'))}</td></tr>`;
                html += `<tr><td>Camera Request Skipped / Disposition:</td><td style="text-align: right;">${this.escapeHtml(String(transportContract.source_camera_request_skipped_reason_mode || 'none'))} / ${this.escapeHtml(String(transportContract.source_camera_request_disposition_mode || 'none'))}</td></tr>`;
                html += `<tr><td>Active Eligible / Debug-Unbundled / Contract:</td><td style="text-align: right;">${Number.isFinite(Number(transportContract.active_camera_eligible_rate)) ? Number(transportContract.active_camera_eligible_rate).toFixed(1) + '%' : 'N/A'} / ${Number.isFinite(Number(transportContract.debug_unbundled_capture_rate)) ? Number(transportContract.debug_unbundled_capture_rate).toFixed(1) + '%' : 'N/A'} / ${this.escapeHtml(String(transportContract.camera_capture_contract_reason_mode || 'none'))}</td></tr>`;
                html += `<tr><td>Bundle Abort / Vehicle Send Blocked:</td><td style="text-align: right;">${Number.isFinite(Number(transportContract.source_bundle_aborted_before_vehicle_send_rate)) ? Number(transportContract.source_bundle_aborted_before_vehicle_send_rate).toFixed(1) + '%' : 'N/A'} / ${Number.isFinite(Number(transportContract.source_vehicle_send_blocked_by_camera_request_rate)) ? Number(transportContract.source_vehicle_send_blocked_by_camera_request_rate).toFixed(1) + '%' : 'N/A'} / ${this.escapeHtml(String(transportContract.source_bundle_abort_reason_mode || 'none'))}</td></tr>`;
                html += `<tr><td>Active Excluded / Reason / UnbundledEntered:</td><td style="text-align: right;">${Number.isFinite(Number(transportContract.active_camera_excluded_event_rate)) ? Number(transportContract.active_camera_excluded_event_rate).toFixed(1) + '%' : 'N/A'} / ${this.escapeHtml(String(transportContract.active_camera_excluded_reason_mode || 'none'))} / ${Number.isFinite(Number(transportContract.unbundled_camera_entered_active_path_rate)) ? Number(transportContract.unbundled_camera_entered_active_path_rate).toFixed(1) + '%' : 'N/A'}</td></tr>`;
                html += `<tr><td>Drop / PayloadDrop / Orphan / Timeout Max:</td><td style="text-align: right;">${Number(transportContract.drop_count_max || 0)} / ${Number(transportContract.payload_drop_count_max || 0)} / ${Number(transportContract.orphan_camera_count_max || 0)}c ${Number(transportContract.orphan_vehicle_count_max || 0)}v / ${Number(transportContract.timeout_count_max || 0)}</td></tr>`;
                html += `<tr><td>Join Counters Max:</td><td style="text-align: right;">key=${Number(transportContract.key_match_count_max || 0)} / fallback=${Number(transportContract.unity_fallback_count_max || 0)} / supCam=${Number(transportContract.superseded_camera_count_max || 0)} / supVeh=${Number(transportContract.superseded_vehicle_count_max || 0)}</td></tr>`;
                html += `<tr><td>Per-Packet Supersedes (P95):</td><td style="text-align: right;">cam=${Number.isFinite(Number(packetSupersededCamera.p95)) ? Number(packetSupersededCamera.p95).toFixed(1) : 'N/A'} / veh=${Number.isFinite(Number(packetSupersededVehicle.p95)) ? Number(packetSupersededVehicle.p95).toFixed(1) : 'N/A'}</td></tr>`;
                html += `<tr><td>Post-Jump Cooldown Active:</td><td style="text-align: right;">${Number.isFinite(Number(transportContract.post_jump_cooldown_active_rate)) ? Number(transportContract.post_jump_cooldown_active_rate).toFixed(1) + '%' : 'N/A'}</td></tr>`;
                html += `<tr><td>False Teleport Cooldown:</td><td style="text-align: right; color: ${Number(transportContract.false_teleport_cooldown_count || 0) > 0 ? '#ff6b6b' : '#4caf50'};">${Number(transportContract.false_teleport_cooldown_count || 0)} episodes${Number.isFinite(falseCooldownRate) ? ` (${falseCooldownRate.toFixed(1)}%)` : ''}</td></tr>`;
                html += `<tr><td>Guard Suppressed / Continuity Suspect:</td><td style="text-align: right;">${Number.isFinite(suppressedRate) ? suppressedRate.toFixed(1) + '%' : 'N/A'} / ${Number.isFinite(continuitySuspectRate) ? continuitySuspectRate.toFixed(1) + '%' : 'N/A'}</td></tr>`;
                html += `<tr><td>Teleport Guard Reason Mode:</td><td style="text-align: right;">${this.escapeHtml(String(transportContract.teleport_guard_reason_mode || 'none'))}</td></tr>`;
                html += `<tr><td>Effective Ref Drops:</td><td style="text-align: right;">${Number(transportContract.effective_reference_velocity_drop_count || 0)}${Number.isFinite(Number(transportContract.effective_reference_velocity_drop_rate)) ? ` (${Number(transportContract.effective_reference_velocity_drop_rate).toFixed(1)}%)` : ''}</td></tr>`;
                html += `<tr><td>Warn-Age / StaleDrop Max:</td><td style="text-align: right;">${Number.isFinite(Number(transportContract.payload_warn_age_exceeded_rate)) ? Number(transportContract.payload_warn_age_exceeded_rate).toFixed(1) + '%' : 'N/A'} / ${Number(transportContract.payload_stale_drop_count_max || 0)}</td></tr>`;
                html += '</table>';
                html += '</div>';
            }

            const speedIntent = summary.speed_intent || null;
            if (speedIntent && typeof speedIntent === 'object' && String(speedIntent.availability || '').toLowerCase() === 'available') {
                const desired = speedIntent.desired_target_speed_mps || {};
                const planned = speedIntent.planned_target_speed_mps || {};
                const postLimits = speedIntent.post_limits_target_speed_mps || {};
                const finalTarget = speedIntent.final_target_speed_mps || {};
                const plannerRef = speedIntent.planner_reference_speed_mps || {};
                const effectiveRef = speedIntent.effective_reference_speed_mps || {};
                const brakeReasons = speedIntent.brake_episode_counts_by_reason || {};
                const brakeReasonText = Object.keys(brakeReasons).length
                    ? Object.entries(brakeReasons).map(([k, v]) => `${this.escapeHtml(k)}=${Number(v)}`).join(', ')
                    : 'none';
                html += '<div id="summary-section-speed-intent" style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1.5rem; border-left: 4px solid #4a90e2;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Speed Intent</h3>';
                html += '<table style="width: 100%; color: #e0e0e0;">';
                html += `<tr><td>Desired Target (P50):</td><td style="text-align: right;">${Number.isFinite(Number(desired.p50)) ? Number(desired.p50).toFixed(2) + ' m/s' : 'N/A'}</td></tr>`;
                html += `<tr><td>Planned / Post-Limits / Final (P50):</td><td style="text-align: right;">${Number.isFinite(Number(planned.p50)) ? Number(planned.p50).toFixed(2) : 'N/A'} / ${Number.isFinite(Number(postLimits.p50)) ? Number(postLimits.p50).toFixed(2) : 'N/A'} / ${Number.isFinite(Number(finalTarget.p50)) ? Number(finalTarget.p50).toFixed(2) : 'N/A'} m/s</td></tr>`;
                html += `<tr><td>Planner Ref / Effective Ref (P50):</td><td style="text-align: right;">${Number.isFinite(Number(plannerRef.p50)) ? Number(plannerRef.p50).toFixed(2) : 'N/A'} / <span style="color:${Number(speedIntent.effective_reference_velocity_drop_count || 0) > 0 ? '#ff6b6b' : '#4caf50'};">${Number.isFinite(Number(effectiveRef.p50)) ? Number(effectiveRef.p50).toFixed(2) : 'N/A'}</span> m/s</td></tr>`;
                html += `<tr><td>Effective Reason Mode:</td><td style="text-align: right;">${this.escapeHtml(String(speedIntent.effective_reason_mode || 'unknown'))}</td></tr>`;
                html += `<tr><td>Effective Ref Drops:</td><td style="text-align: right; color: ${Number(speedIntent.effective_reference_velocity_drop_count || 0) > 0 ? '#ff6b6b' : '#4caf50'};">${Number(speedIntent.effective_reference_velocity_drop_count || 0)}${Number.isFinite(Number(speedIntent.effective_reference_velocity_drop_rate)) ? ` (${Number(speedIntent.effective_reference_velocity_drop_rate).toFixed(1)}%)` : ''}</td></tr>`;
                html += `<tr><td>Brake Episodes:</td><td style="text-align: right;">${Number(speedIntent.brake_episode_count || 0)}</td></tr>`;
                html += `<tr><td style="color:#a0a0a0;">Brake Reasons:</td><td style="text-align: right; color:#a0a0a0;">${brakeReasonText}</td></tr>`;
                html += '</table>';
                html += '</div>';
            }

            const runIntent = summary.run_intent || null;
            if (runIntent && typeof runIntent === 'object' && String(runIntent.availability || '').toLowerCase() === 'available') {
                const mismatch = runIntent.intent_mismatch_warning || null;
                html += '<div id="summary-section-run-intent" style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1.5rem; border-left: 4px solid #4a90e2;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Run Intent</h3>';
                html += '<table style="width: 100%; color: #e0e0e0;">';
                html += `<tr><td>Mode:</td><td style="text-align: right;">${this.escapeHtml(String(runIntent.mode || 'unknown'))}</td></tr>`;
                html += `<tr><td>Recording / Replay:</td><td style="text-align: right;">${this.escapeHtml(String(runIntent.recording_type || 'unknown'))} / ${this.escapeHtml(String(runIntent.replay_type || 'unknown'))}</td></tr>`;
                html += `<tr><td>Track / Policy / Candidate:</td><td style="text-align: right;">${this.escapeHtml(String(runIntent.track_id || 'unknown'))} / ${this.escapeHtml(String(runIntent.policy_profile || 'unknown'))} / ${this.escapeHtml(String(runIntent.candidate_label || 'unknown'))}</td></tr>`;
                html += `<tr><td>Road Speed Limit:</td><td style="text-align: right;">${Number.isFinite(Number(runIntent.road_speed_limit_expected_mps)) ? Number(runIntent.road_speed_limit_expected_mps).toFixed(2) + ' m/s' : 'N/A'}</td></tr>`;
                html += `<tr><td>Configured Target Speed:</td><td style="text-align: right;">${Number.isFinite(Number(runIntent.run_target_speed_mps)) ? Number(runIntent.run_target_speed_mps).toFixed(2) + ' m/s' : 'N/A'}</td></tr>`;
                html += `<tr><td>ACC Active / Lead Distance P50:</td><td style="text-align: right;">${Number.isFinite(Number(runIntent.acc_active_rate_pct)) ? Number(runIntent.acc_active_rate_pct).toFixed(1) + '%' : 'N/A'} / ${Number.isFinite(Number(runIntent.lead_vehicle_distance_p50_m)) ? Number(runIntent.lead_vehicle_distance_p50_m).toFixed(1) + ' m' : 'N/A'}</td></tr>`;
                if (mismatch) {
                    html += `<tr><td>Intent Warning:</td><td style="text-align: right; color: #ff6b6b;">${this.escapeHtml(String(mismatch))}</td></tr>`;
                }
                html += '</table>';
                html += '</div>';
            }

            const accComfort = summary.acc_comfort_contract || null;
            if (accComfort && typeof accComfort === 'object' && String(accComfort.availability || '').toLowerCase() === 'available') {
                const jerkPass = Boolean(accComfort.jerk_gate_pass);
                const convergenceIssue = Boolean(accComfort.following_convergence_issue_detected);
                const statusColor = jerkPass && !convergenceIssue ? '#4caf50' : '#ffb74d';
                html += '<div id="summary-section-acc-comfort-contract" style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1.5rem; border-left: 4px solid #4a90e2;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">ACC Comfort Contract</h3>';
                html += '<table style="width: 100%; color: #e0e0e0;">';
                html += `<tr><td>Following Regime:</td><td style="text-align: right; color: ${statusColor};">${this.escapeHtml(String(accComfort.following_regime_mode || 'unknown'))}</td></tr>`;
                html += `<tr><td>Actual / Simple / Dynamic Gap (P50):</td><td style="text-align: right;">${Number.isFinite(Number(accComfort.actual_gap_p50_m)) ? Number(accComfort.actual_gap_p50_m).toFixed(2) : 'N/A'} / ${Number.isFinite(Number(accComfort.target_gap_p50_m)) ? Number(accComfort.target_gap_p50_m).toFixed(2) : 'N/A'} / ${Number.isFinite(Number(accComfort.dynamic_gap_p50_m)) ? Number(accComfort.dynamic_gap_p50_m).toFixed(2) : 'N/A'} m</td></tr>`;
                html += `<tr><td>Gap Error |P50| / |P95|:</td><td style="text-align: right;">${Number.isFinite(Number(accComfort.gap_error_abs_p50_m)) ? Number(accComfort.gap_error_abs_p50_m).toFixed(2) : 'N/A'} / ${Number.isFinite(Number(accComfort.gap_error_abs_p95_m)) ? Number(accComfort.gap_error_abs_p95_m).toFixed(2) : 'N/A'} m</td></tr>`;
                html += `<tr><td>Dynamic / Eq Gap Error P50:</td><td style="text-align: right;">${Number.isFinite(Number(accComfort.dynamic_gap_error_p50_m)) ? Number(accComfort.dynamic_gap_error_p50_m).toFixed(2) : 'N/A'} / ${Number.isFinite(Number(accComfort.equilibrium_gap_error_p50_m)) ? Number(accComfort.equilibrium_gap_error_p50_m).toFixed(2) : 'N/A'} m</td></tr>`;
                html += `<tr><td>Gap > Target (+2/+5/+10m):</td><td style="text-align: right;">${Number.isFinite(Number(accComfort.gap_above_target_plus_2m_rate)) ? Number(accComfort.gap_above_target_plus_2m_rate).toFixed(1) : 'N/A'}% / ${Number.isFinite(Number(accComfort.gap_above_target_plus_5m_rate)) ? Number(accComfort.gap_above_target_plus_5m_rate).toFixed(1) : 'N/A'}% / ${Number.isFinite(Number(accComfort.gap_above_target_plus_10m_rate)) ? Number(accComfort.gap_above_target_plus_10m_rate).toFixed(1) : 'N/A'}%</td></tr>`;
                html += `<tr><td>Track / Close / Policy / Lead / Eq / Detect / Compressed:</td><td style="text-align: right;">${Number.isFinite(Number(accComfort.tracking_rate)) ? Number(accComfort.tracking_rate).toFixed(1) : 'N/A'}% / ${Number.isFinite(Number(accComfort.closing_rate)) ? Number(accComfort.closing_rate).toFixed(1) : 'N/A'}% / ${Number.isFinite(Number(accComfort.policy_limited_tracking_rate)) ? Number(accComfort.policy_limited_tracking_rate).toFixed(1) : 'N/A'}% / ${Number.isFinite(Number(accComfort.lead_limited_tracking_rate)) ? Number(accComfort.lead_limited_tracking_rate).toFixed(1) : 'N/A'}% / ${Number.isFinite(Number(accComfort.equilibrium_limited_tracking_rate)) ? Number(accComfort.equilibrium_limited_tracking_rate).toFixed(1) : 'N/A'}% / ${Number.isFinite(Number(accComfort.detection_limited_following_rate)) ? Number(accComfort.detection_limited_following_rate).toFixed(1) : 'N/A'}% / ${Number.isFinite(Number(accComfort.compressed_rate)) ? Number(accComfort.compressed_rate).toFixed(1) : 'N/A'}%</td></tr>`;
                html += `<tr><td>Lead Speed / Closure Reserve (P50):</td><td style="text-align: right;">${Number.isFinite(Number(accComfort.lead_speed_estimate_p50_mps)) ? Number(accComfort.lead_speed_estimate_p50_mps).toFixed(2) : 'N/A'} / ${Number.isFinite(Number(accComfort.closure_reserve_p50_mps)) ? Number(accComfort.closure_reserve_p50_mps).toFixed(2) : 'N/A'} m/s</td></tr>`;
                html += `<tr><td>Convergence Issue Reason:</td><td style="text-align: right;">${this.escapeHtml(String(accComfort.convergence_issue_reason_mode || 'none'))}</td></tr>`;
                html += `<tr><td>Jerk Gate Metric:</td><td style="text-align: right; color:${jerkPass ? '#4caf50' : '#ff6b6b'};">${this.escapeHtml(String(accComfort.jerk_gate_metric_role || 'unknown'))} = ${Number.isFinite(Number(accComfort.jerk_gate_value_mps3)) ? Number(accComfort.jerk_gate_value_mps3).toFixed(3) + ' m/s³' : 'N/A'}</td></tr>`;
                html += `<tr><td>Jerk Raw / Filtered / Commanded:</td><td style="text-align: right;">${Number.isFinite(Number(accComfort.jerk_p95_raw_mps3)) ? Number(accComfort.jerk_p95_raw_mps3).toFixed(1) : 'N/A'} / ${Number.isFinite(Number(accComfort.jerk_p95_filtered_mps3)) ? Number(accComfort.jerk_p95_filtered_mps3).toFixed(3) : 'N/A'} / ${Number.isFinite(Number(accComfort.jerk_p95_commanded_mps3)) ? Number(accComfort.jerk_p95_commanded_mps3).toFixed(3) : 'N/A'} m/s³</td></tr>`;
                html += `<tr><td>Target ΔP95 / Cmd Accel ΔP95:</td><td style="text-align: right;">${Number.isFinite(Number(accComfort.target_speed_delta_p95_mps)) ? Number(accComfort.target_speed_delta_p95_mps).toFixed(4) + ' m/s' : 'N/A'} / ${Number.isFinite(Number(accComfort.commanded_accel_delta_p95_mps2)) ? Number(accComfort.commanded_accel_delta_p95_mps2).toFixed(4) + ' m/s²' : 'N/A'}</td></tr>`;
                html += `<tr><td>Artifact Likely / Hotspot Mode:</td><td style="text-align: right;">${accComfort.scoring_artifact_likely ? 'YES' : 'NO'} / ${this.escapeHtml(String(accComfort.hotspot_dominant_attribution_mode || 'none'))}</td></tr>`;
                html += '</table>';
                html += '</div>';
            }

            const accDetection = summary.acc_detection_contract || null;
            if (accDetection && typeof accDetection === 'object' && String(accDetection.availability || '').toLowerCase() === 'available') {
                const issueDetected = Boolean(accDetection.issue_detected);
                html += '<div id="summary-section-acc-detection-contract" style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1.5rem; border-left: 4px solid #4a90e2;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">ACC Detection Contract</h3>';
                html += '<table style="width: 100%; color: #e0e0e0;">';
                html += `<tr><td>Issue Detected:</td><td style="text-align: right; color:${issueDetected ? '#ff6b6b' : '#4caf50'};">${issueDetected ? 'YES' : 'NO'}</td></tr>`;
                html += `<tr><td>Detection / Stable / Recent Loss:</td><td style="text-align: right;">${Number.isFinite(Number(accDetection.detection_rate_pct)) ? Number(accDetection.detection_rate_pct).toFixed(1) : 'N/A'}% / ${Number.isFinite(Number(accDetection.stable_detection_rate_pct)) ? Number(accDetection.stable_detection_rate_pct).toFixed(1) : 'N/A'}% / ${Number.isFinite(Number(accDetection.recent_detection_loss_rate_pct)) ? Number(accDetection.recent_detection_loss_rate_pct).toFixed(1) : 'N/A'}%</td></tr>`;
                html += `<tr><td>Loss Events / Max No-Detect Run:</td><td style="text-align: right;">${Number(accDetection.detection_loss_event_count || 0)} / ${Number(accDetection.no_detect_run_length_max || 0)}</td></tr>`;
                html += `<tr><td>Issue Mode / Tuning Valid:</td><td style="text-align: right;">${this.escapeHtml(String(accDetection.issue_mode || 'none'))} / ${accDetection.convergence_tuning_valid ? 'YES' : 'NO'}</td></tr>`;
                html += '</table>';
                html += '</div>';
            }

            const leadContinuity = summary.lead_continuity_contract || null;
            if (leadContinuity && typeof leadContinuity === 'object' && String(leadContinuity.availability || '').toLowerCase() === 'available') {
                const issueDetected = Boolean(leadContinuity.issue_detected);
                html += '<div id="summary-section-lead-continuity-contract" style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1.5rem; border-left: 4px solid #4a90e2;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Lead Continuity Contract</h3>';
                html += '<table style="width: 100%; color: #e0e0e0;">';
                html += `<tr><td>Issue Detected:</td><td style="text-align: right; color:${issueDetected ? '#ff6b6b' : '#4caf50'};">${issueDetected ? 'YES' : 'NO'}</td></tr>`;
                html += `<tr><td>Candidate / Missed Candidate:</td><td style="text-align: right;">${Number.isFinite(Number(leadContinuity.candidate_present_rate_pct)) ? Number(leadContinuity.candidate_present_rate_pct).toFixed(1) : 'N/A'}% / ${Number.isFinite(Number(leadContinuity.missed_candidate_rate_pct)) ? Number(leadContinuity.missed_candidate_rate_pct).toFixed(1) : 'N/A'}%</td></tr>`;
                html += `<tr><td>Reject Mode / Issue Mode:</td><td style="text-align: right;">${this.escapeHtml(String(leadContinuity.reject_reason_mode || 'none'))} / ${this.escapeHtml(String(leadContinuity.issue_mode || 'none'))}</td></tr>`;
                html += `<tr><td>Cone / Same-Lane / Wrong-Lane / Opposite:</td><td style="text-align: right;">${Number.isFinite(Number(leadContinuity.out_of_cone_rate_pct)) ? Number(leadContinuity.out_of_cone_rate_pct).toFixed(1) : 'N/A'}% / ${Number.isFinite(Number(leadContinuity.out_of_cone_same_lane_rate_pct)) ? Number(leadContinuity.out_of_cone_same_lane_rate_pct).toFixed(1) : 'N/A'}% / ${Number.isFinite(Number(leadContinuity.out_of_cone_wrong_lane_rate_pct)) ? Number(leadContinuity.out_of_cone_wrong_lane_rate_pct).toFixed(1) : 'N/A'}% / ${Number.isFinite(Number(leadContinuity.out_of_cone_opposite_direction_rate_pct)) ? Number(leadContinuity.out_of_cone_opposite_direction_rate_pct).toFixed(1) : 'N/A'}%</td></tr>`;
                html += `<tr><td>Azimuth P50/P95:</td><td style="text-align: right;">${Number.isFinite(Number(leadContinuity.target_azimuth_abs_p50_deg)) ? Number(leadContinuity.target_azimuth_abs_p50_deg).toFixed(1) : 'N/A'} / ${Number.isFinite(Number(leadContinuity.target_azimuth_abs_p95_deg)) ? Number(leadContinuity.target_azimuth_abs_p95_deg).toFixed(1) : 'N/A'} deg</td></tr>`;
                html += `<tr><td>Heading Δ P50/P95:</td><td style="text-align: right;">${Number.isFinite(Number(leadContinuity.target_heading_delta_abs_p50_deg)) ? Number(leadContinuity.target_heading_delta_abs_p50_deg).toFixed(1) : 'N/A'} / ${Number.isFinite(Number(leadContinuity.target_heading_delta_abs_p95_deg)) ? Number(leadContinuity.target_heading_delta_abs_p95_deg).toFixed(1) : 'N/A'} deg</td></tr>`;
                html += `<tr><td>Same-Lane Conf P50/P05:</td><td style="text-align: right;">${Number.isFinite(Number(leadContinuity.same_lane_confidence_p50)) ? Number(leadContinuity.same_lane_confidence_p50).toFixed(2) : 'N/A'} / ${Number.isFinite(Number(leadContinuity.same_lane_confidence_p05)) ? Number(leadContinuity.same_lane_confidence_p05).toFixed(2) : 'N/A'}</td></tr>`;
                html += `<tr><td>Lane Offset / Arc Distance P50:</td><td style="text-align: right;">${Number.isFinite(Number(leadContinuity.target_lane_offset_p50_m)) ? Number(leadContinuity.target_lane_offset_p50_m).toFixed(2) : 'N/A'} m / ${Number.isFinite(Number(leadContinuity.target_arc_distance_p50_m)) ? Number(leadContinuity.target_arc_distance_p50_m).toFixed(1) : 'N/A'} m</td></tr>`;
                html += `<tr><td>Assoc Eligible / Track Active / Source:</td><td style="text-align: right;">${Number.isFinite(Number(leadContinuity.association_eligible_rate_pct)) ? Number(leadContinuity.association_eligible_rate_pct).toFixed(1) : 'N/A'}% / ${Number.isFinite(Number(leadContinuity.track_active_rate_pct)) ? Number(leadContinuity.track_active_rate_pct).toFixed(1) : 'N/A'}% / ${this.escapeHtml(String(leadContinuity.track_source_mode || 'none'))}</td></tr>`;
                html += `<tr><td>Raw / Assoc / Hold:</td><td style="text-align: right;">${Number.isFinite(Number(leadContinuity.raw_detect_rate_pct)) ? Number(leadContinuity.raw_detect_rate_pct).toFixed(1) : 'N/A'}% / ${Number.isFinite(Number(leadContinuity.same_lane_association_rate_pct)) ? Number(leadContinuity.same_lane_association_rate_pct).toFixed(1) : 'N/A'}% / ${Number.isFinite(Number(leadContinuity.continuity_hold_rate_pct)) ? Number(leadContinuity.continuity_hold_rate_pct).toFixed(1) : 'N/A'}%</td></tr>`;
                html += `<tr><td>Hold Reason / Drop / Age P95:</td><td style="text-align: right;">${this.escapeHtml(String(leadContinuity.continuity_hold_reason_mode || 'none'))} / ${this.escapeHtml(String(leadContinuity.continuity_drop_reason_mode || 'none'))} / ${Number.isFinite(Number(leadContinuity.continuity_hold_age_p95_ms)) ? Number(leadContinuity.continuity_hold_age_p95_ms).toFixed(1) : 'N/A'} ms</td></tr>`;
                html += '</table>';
                html += '</div>';
            }

            const lateralOwner = summary.lateral_owner_contract || null;
            if (lateralOwner && typeof lateralOwner === 'object' && String(lateralOwner.availability || '').toLowerCase() === 'available') {
                const healthy = Boolean(lateralOwner.authoritative_owner_healthy);
                const ownerColor = healthy ? '#4caf50' : '#ffb74d';
                html += '<div id="summary-section-lateral-owner-contract" style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1.5rem; border-left: 4px solid #4a90e2;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Lateral Owner Contract</h3>';
                html += '<table style="width: 100%; color: #e0e0e0;">';
                html += `<tr><td>Owner Summary Mode:</td><td style="text-align: right; color: ${ownerColor};">${this.escapeHtml(String(lateralOwner.owner_summary_mode || 'N/A'))}</td></tr>`;
                html += `<tr><td>Primary Owner:</td><td style="text-align: right;">${this.escapeHtml(String(lateralOwner.primary_owner_mode || 'N/A'))}</td></tr>`;
                html += `<tr><td>Authoritative Owner Healthy:</td><td style="text-align: right; color: ${ownerColor};">${healthy ? 'YES' : 'NO'}</td></tr>`;
                html += `<tr><td>Legacy Curve-Intent Class:</td><td style="text-align: right;">${this.escapeHtml(String(lateralOwner.curve_intent_owner_class || 'N/A'))}</td></tr>`;
                html += `<tr><td>Local / Turn-In / Local Ref / GT Classes:</td><td style="text-align: right;">${this.escapeHtml(String(lateralOwner.curve_local_owner_class || 'N/A'))} / ${this.escapeHtml(String(lateralOwner.turn_in_owner_class || 'N/A'))} / ${this.escapeHtml(String(lateralOwner.local_curve_reference_owner_class || 'N/A'))} / ${this.escapeHtml(String(lateralOwner.gt_cross_track_owner_class || 'N/A'))}</td></tr>`;
                html += `<tr><td>Turn-In Fallback / Local Ref Fallback:</td><td style="text-align: right;">${Number.isFinite(Number(lateralOwner.turn_in_owner_fallback_active_rate)) ? Number(lateralOwner.turn_in_owner_fallback_active_rate).toFixed(1) + '%' : 'N/A'} / ${Number.isFinite(Number(lateralOwner.local_curve_reference_fallback_active_rate)) ? Number(lateralOwner.local_curve_reference_fallback_active_rate).toFixed(1) + '%' : 'N/A'}</td></tr>`;
                html += `<tr><td>Highway Mild-Curve / GT Contract Issues:</td><td style="text-align: right;">${lateralOwner.highway_mild_curve_issue_detected ? 'YES' : 'NO'} / ${lateralOwner.mpc_gt_cross_track_issue_detected ? 'YES' : 'NO'}</td></tr>`;
                html += `<tr><td>Suppress Legacy Curve-Intent Warnings:</td><td style="text-align: right;">${lateralOwner.suppress_legacy_curve_intent_warnings ? 'YES' : 'NO'}</td></tr>`;
                html += '</table>';
                html += '</div>';
            }

            const highwayMildCurve = summary.highway_mild_curve_contract || null;
            if (highwayMildCurve && typeof highwayMildCurve === 'object' && String(highwayMildCurve.availability || '').toLowerCase() === 'available') {
                const issueDetected = Boolean(highwayMildCurve.issue_detected);
                const limits = highwayMildCurve.limits || {};
                const issueColor = issueDetected ? '#ff6b6b' : '#4caf50';
                const highErrCount = Number(highwayMildCurve.high_error_frame_count || 0);
                const mildRate = Number(highwayMildCurve.mild_curve_present_on_high_error_rate);
                const recognizerRate = Number(highwayMildCurve.curve_recognition_inactive_on_high_error_rate);
                const longLookRate = Number(highwayMildCurve.long_lookahead_on_high_error_rate);
                const mismatchRate = Number(highwayMildCurve.reference_geometry_mismatch_on_high_error_rate);
                const underactivatedRate = Number(highwayMildCurve.underactivated_tracking_on_high_error_rate);
                const poorPerceptionRate = Number(highwayMildCurve.poor_perception_overlap_on_high_error_rate);
                const transportOverlapRate = Number(highwayMildCurve.transport_fallback_overlap_on_high_error_rate);
                const mpcFeasibleRate = Number(highwayMildCurve.mpc_feasible_on_high_error_rate);
                const latErr = highwayMildCurve.lateral_error_abs_m || {};
                const laneOffset = highwayMildCurve.road_frame_lane_center_offset_abs_m || {};
                const refCurve = highwayMildCurve.reference_point_curvature_abs || {};
                const mpcKappa = highwayMildCurve.mpc_kappa_ref_abs || {};
                const ppLook = highwayMildCurve.pp_lookahead_distance_m || {};
                const refLook = highwayMildCurve.reference_lookahead_target_m || {};
                const speedStats = highwayMildCurve.speed_mps || {};
                const armDeficit = highwayMildCurve.curve_local_arm_phase_deficit || {};
                const armEffect = highwayMildCurve.curve_local_arm_effect_score || {};
                const armHeading = highwayMildCurve.curve_local_arm_effect_heading_term || {};
                const armLateral = highwayMildCurve.curve_local_arm_effect_lateral_shift_term || {};
                const armTime = highwayMildCurve.curve_local_arm_effect_time_support_term || {};
                const sustainRaw = highwayMildCurve.curve_local_sustain_phase_raw || {};
                const sustainEffect = highwayMildCurve.curve_local_dynamic_sustain_effect_score || {};
                const pathTerm = highwayMildCurve.curve_phase_term_path || {};
                const rearmCycleRate = Number(highwayMildCurve.rearm_cycle_on_high_error_rate);
                const sustainCollapseRate = Number(highwayMildCurve.sustain_phase_collapse_on_high_error_rate);
                const mpcSoftRate = Number(highwayMildCurve.mpc_curvature_softness_on_high_error_rate);
                const mpcBiasCancelRate = Number(highwayMildCurve.mpc_bias_cancellation_on_high_error_rate);
                const mpcKappaRatio = highwayMildCurve.mpc_kappa_ratio_to_reference || {};
                const mpcBias = highwayMildCurve.mpc_kappa_bias_correction || {};
                const blockerMode = String(
                    highwayMildCurve.curve_activation_blocker_mode_on_underactivated
                    || highwayMildCurve.curve_activation_blocker_mode_on_high_error
                    || 'N/A'
                );
                html += '<div id="summary-section-highway-mild-curve" style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1.5rem; border-left: 4px solid #4a90e2;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Highway Mild-Curve Contract</h3>';
                html += '<table style="width: 100%; color: #e0e0e0;">';
                html += `<tr><td>Issue Detected:</td><td style="text-align: right; color: ${issueColor};">${issueDetected ? 'YES' : 'NO'}</td></tr>`;
                html += `<tr><td>Scenario Family:</td><td style="text-align: right;">${this.escapeHtml(String(highwayMildCurve.scenario_family_mode || 'unknown'))}</td></tr>`;
                html += `<tr><td>High-Error Frames:</td><td style="text-align: right;">${highErrCount}${Number.isFinite(Number(highwayMildCurve.high_error_frame_rate)) ? ` (${Number(highwayMildCurve.high_error_frame_rate).toFixed(1)}%)` : ''}</td></tr>`;
                html += `<tr><td>Mild Curve / Recognizer Inactive:</td><td style="text-align: right;">${Number.isFinite(mildRate) ? mildRate.toFixed(1) + '%' : 'N/A'} / ${Number.isFinite(recognizerRate) ? recognizerRate.toFixed(1) + '%' : 'N/A'}</td></tr>`;
                html += `<tr><td>Long Lookahead / Small Lane Offset:</td><td style="text-align: right;">${Number.isFinite(longLookRate) ? longLookRate.toFixed(1) + '%' : 'N/A'} / ${Number.isFinite(mismatchRate) ? mismatchRate.toFixed(1) + '%' : 'N/A'}</td></tr>`;
                html += `<tr><td>Underactivated Tracking Rate:</td><td style="text-align: right; color: ${issueColor};">${Number.isFinite(underactivatedRate) ? `${underactivatedRate.toFixed(1)}% <span style="color:#a0a0a0;">(limit: >=${Number(limits.underactivated_on_high_error_min_pct || 50).toFixed(1)}%)</span>` : 'N/A'}</td></tr>`;
                html += `<tr><td>Poor Perception / Transport Overlap:</td><td style="text-align: right;">${Number.isFinite(poorPerceptionRate) ? poorPerceptionRate.toFixed(1) + '%' : 'N/A'} / ${Number.isFinite(transportOverlapRate) ? transportOverlapRate.toFixed(1) + '%' : 'N/A'}</td></tr>`;
                html += `<tr><td>MPC Feasible On High Error:</td><td style="text-align: right;">${Number.isFinite(mpcFeasibleRate) ? mpcFeasibleRate.toFixed(1) + '%' : 'N/A'}</td></tr>`;
                html += `<tr><td>Legacy Intent / Local State Mode:</td><td style="text-align: right;">${this.escapeHtml(String(highwayMildCurve.curve_intent_state_mode_on_high_error || 'N/A'))} / ${this.escapeHtml(String(highwayMildCurve.curve_local_state_mode_on_high_error || 'N/A'))}</td></tr>`;
                html += `<tr><td>Activation Blocker:</td><td style="text-align: right; color: ${issueColor};">${this.escapeHtml(blockerMode)}</td></tr>`;
                html += `<tr><td>Error / Lane Offset (P50-P95):</td><td style="text-align: right;">${Number.isFinite(Number(latErr.p50)) ? Number(latErr.p50).toFixed(3) : 'N/A'}-${Number.isFinite(Number(latErr.p95)) ? Number(latErr.p95).toFixed(3) : 'N/A'} m / ${Number.isFinite(Number(laneOffset.p50)) ? Number(laneOffset.p50).toFixed(3) : 'N/A'}-${Number.isFinite(Number(laneOffset.p95)) ? Number(laneOffset.p95).toFixed(3) : 'N/A'} m</td></tr>`;
                html += `<tr><td>Ref κ / MPC κ (P50):</td><td style="text-align: right;">${Number.isFinite(Number(refCurve.p50)) ? Number(refCurve.p50).toFixed(4) : 'N/A'} / ${Number.isFinite(Number(mpcKappa.p50)) ? Number(mpcKappa.p50).toFixed(4) : 'N/A'}</td></tr>`;
                html += `<tr><td>PP Lookahead / Ref Lookahead (P50):</td><td style="text-align: right;">${Number.isFinite(Number(ppLook.p50)) ? Number(ppLook.p50).toFixed(2) + ' m' : 'N/A'} / ${Number.isFinite(Number(refLook.p50)) ? Number(refLook.p50).toFixed(2) + ' m' : 'N/A'}</td></tr>`;
                html += `<tr><td>Arm Deficit / Effect Score (P50):</td><td style="text-align: right;">${Number.isFinite(Number(armDeficit.p50)) ? Number(armDeficit.p50).toFixed(3) : 'N/A'} / ${Number.isFinite(Number(armEffect.p50)) ? Number(armEffect.p50).toFixed(3) : 'N/A'}</td></tr>`;
                html += `<tr><td>Arm Effect Terms H / L / T (P50):</td><td style="text-align: right;">${Number.isFinite(Number(armHeading.p50)) ? Number(armHeading.p50).toFixed(3) : 'N/A'} / ${Number.isFinite(Number(armLateral.p50)) ? Number(armLateral.p50).toFixed(3) : 'N/A'} / ${Number.isFinite(Number(armTime.p50)) ? Number(armTime.p50).toFixed(3) : 'N/A'}</td></tr>`;
                html += `<tr><td>Sustain Raw / Dynamic Sustain / Path Term (P50):</td><td style="text-align: right;">${Number.isFinite(Number(sustainRaw.p50)) ? Number(sustainRaw.p50).toFixed(3) : 'N/A'} / ${Number.isFinite(Number(sustainEffect.p50)) ? Number(sustainEffect.p50).toFixed(3) : 'N/A'} / ${Number.isFinite(Number(pathTerm.p50)) ? Number(pathTerm.p50).toFixed(3) : 'N/A'}</td></tr>`;
                html += `<tr><td>Sustain Collapse / REARM Cycle:</td><td style="text-align: right;">${Number.isFinite(sustainCollapseRate) ? sustainCollapseRate.toFixed(1) + '%' : 'N/A'} / ${Number.isFinite(rearmCycleRate) ? rearmCycleRate.toFixed(1) + '%' : 'N/A'}</td></tr>`;
                html += `<tr><td>MPC κ Ratio / Bias Cancel Rate:</td><td style="text-align: right;">${Number.isFinite(Number(mpcKappaRatio.p50)) ? Number(mpcKappaRatio.p50).toFixed(3) : 'N/A'} / ${Number.isFinite(mpcBiasCancelRate) ? mpcBiasCancelRate.toFixed(1) + '%' : 'N/A'}</td></tr>`;
                html += `<tr><td>MPC Bias Corr (P50) / Softness Rate:</td><td style="text-align: right;">${Number.isFinite(Number(mpcBias.p50)) ? Number(mpcBias.p50).toFixed(4) : 'N/A'} / ${Number.isFinite(mpcSoftRate) ? mpcSoftRate.toFixed(1) + '%' : 'N/A'}</td></tr>`;
                html += `<tr><td>Speed (P50):</td><td style="text-align: right;">${Number.isFinite(Number(speedStats.p50)) ? Number(speedStats.p50).toFixed(2) + ' m/s' : 'N/A'}</td></tr>`;
                html += `<tr><td>Active Authority Active / Speed-Gated / Reason:</td><td style="text-align: right;">${Number.isFinite(Number(highwayMildCurve.active_mild_curve_authority_active_on_high_error_rate)) ? Number(highwayMildCurve.active_mild_curve_authority_active_on_high_error_rate).toFixed(1) : 'N/A'}% / ${Number.isFinite(Number(highwayMildCurve.active_mild_curve_authority_speed_gated_on_high_error_rate)) ? Number(highwayMildCurve.active_mild_curve_authority_speed_gated_on_high_error_rate).toFixed(1) : 'N/A'}% / ${this.escapeHtml(String(highwayMildCurve.mpc_active_mild_curve_authority_reason_mode_on_high_error || 'N/A'))}</td></tr>`;
                html += `<tr><td>Active Authority Weight / Ratio / Speed / Curvature / Gate (P50):</td><td style="text-align: right;">${Number.isFinite(Number((highwayMildCurve.mpc_kappa_active_mild_curve_authority_weight_active_state || {}).p50)) ? Number((highwayMildCurve.mpc_kappa_active_mild_curve_authority_weight_active_state || {}).p50).toFixed(3) : 'N/A'} / ${Number.isFinite(Number((highwayMildCurve.mpc_kappa_active_mild_curve_authority_ratio_active_state || {}).p50)) ? Number((highwayMildCurve.mpc_kappa_active_mild_curve_authority_ratio_active_state || {}).p50).toFixed(3) : 'N/A'} / ${Number.isFinite(Number((highwayMildCurve.mpc_kappa_active_mild_curve_authority_speed_weight || {}).p50)) ? Number((highwayMildCurve.mpc_kappa_active_mild_curve_authority_speed_weight || {}).p50).toFixed(3) : 'N/A'} / ${Number.isFinite(Number((highwayMildCurve.mpc_kappa_active_mild_curve_authority_curvature_weight || {}).p50)) ? Number((highwayMildCurve.mpc_kappa_active_mild_curve_authority_curvature_weight || {}).p50).toFixed(3) : 'N/A'} / ${Number.isFinite(Number((highwayMildCurve.mpc_kappa_active_mild_curve_authority_gate_weight || {}).p50)) ? Number((highwayMildCurve.mpc_kappa_active_mild_curve_authority_gate_weight || {}).p50).toFixed(3) : 'N/A'}</td></tr>`;
                html += '</table>';
                html += '</div>';
            }

            const mpcGtContract = summary.mpc_gt_cross_track_contract || null;
            if (mpcGtContract && typeof mpcGtContract === 'object' && String(mpcGtContract.availability || '').toLowerCase() === 'available') {
                const issueDetected = Boolean(mpcGtContract.issue_detected);
                const issueColor = issueDetected ? '#ff6b6b' : '#4caf50';
                const limits = mpcGtContract.limits || {};
                const latErr = mpcGtContract.control_lateral_error_abs_m || {};
                const usedGt = mpcGtContract.mpc_gt_cross_track_abs_m || {};
                const atCarGt = mpcGtContract.mpc_gt_cross_track_at_car_abs_m || {};
                const lookaheadGt = mpcGtContract.mpc_gt_cross_track_lookahead_abs_m || {};
                const gtDelta = mpcGtContract.gt_cross_track_delta_abs_m || {};
                const roadOffset = mpcGtContract.road_frame_lane_center_offset_abs_m || {};
                html += '<div id="summary-section-mpc-gt-cross-track" style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1.5rem; border-left: 4px solid #4a90e2;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">MPC GT Cross-Track Contract</h3>';
                html += '<table style="width: 100%; color: #e0e0e0;">';
                html += `<tr><td>Issue Detected:</td><td style="text-align: right; color: ${issueColor};">${issueDetected ? 'YES' : 'NO'}</td></tr>`;
                html += `<tr><td>Issue Mode:</td><td style="text-align: right;">${this.escapeHtml(String(mpcGtContract.issue_mode || 'none'))}</td></tr>`;
                html += `<tr><td>High-Error Frames:</td><td style="text-align: right;">${Number(mpcGtContract.high_error_frame_count || 0)}${Number.isFinite(Number(mpcGtContract.high_error_frame_rate)) ? ` (${Number(mpcGtContract.high_error_frame_rate).toFixed(1)}%)` : ''}</td></tr>`;
                html += `<tr><td>Semantic / Absolute / Straight:</td><td style="text-align: right; color: ${issueColor};">${Number.isFinite(Number(mpcGtContract.semantic_mismatch_on_high_error_rate)) ? Number(mpcGtContract.semantic_mismatch_on_high_error_rate).toFixed(1) + '%' : 'N/A'} / ${Number.isFinite(Number(mpcGtContract.absolute_coordinate_mismatch_on_high_error_rate)) ? Number(mpcGtContract.absolute_coordinate_mismatch_on_high_error_rate).toFixed(1) + '%' : 'N/A'} / ${Number.isFinite(Number(mpcGtContract.semantic_mismatch_on_straight_high_error_rate)) ? Number(mpcGtContract.semantic_mismatch_on_straight_high_error_rate).toFixed(1) + '%' : 'N/A'}</td></tr>`;
                html += `<tr><td>Small At-Car / Large Lookahead:</td><td style="text-align: right;">${Number.isFinite(Number(mpcGtContract.small_at_car_cross_track_on_high_error_rate)) ? Number(mpcGtContract.small_at_car_cross_track_on_high_error_rate).toFixed(1) + '%' : 'N/A'} / ${Number.isFinite(Number(mpcGtContract.large_lookahead_cross_track_on_high_error_rate)) ? Number(mpcGtContract.large_lookahead_cross_track_on_high_error_rate).toFixed(1) + '%' : 'N/A'}</td></tr>`;
                html += `<tr><td>Large At-Car / Small Road Offset:</td><td style="text-align: right;">${Number.isFinite(Number(mpcGtContract.large_at_car_cross_track_on_high_error_rate)) ? Number(mpcGtContract.large_at_car_cross_track_on_high_error_rate).toFixed(1) + '%' : 'N/A'} / ${Number.isFinite(Number(mpcGtContract.small_road_offset_on_high_error_rate)) ? Number(mpcGtContract.small_road_offset_on_high_error_rate).toFixed(1) + '%' : 'N/A'}</td></tr>`;
                html += `<tr><td>Source / Curve Local State Mode:</td><td style="text-align: right;">${this.escapeHtml(String(mpcGtContract.mpc_gt_cross_track_source_mode_on_high_error || 'N/A'))} / ${this.escapeHtml(String(mpcGtContract.curve_local_state_mode_on_high_error || 'N/A'))}</td></tr>`;
                html += `<tr><td>Perception / Transport Overlap:</td><td style="text-align: right;">${Number.isFinite(Number(mpcGtContract.poor_perception_overlap_on_high_error_rate)) ? Number(mpcGtContract.poor_perception_overlap_on_high_error_rate).toFixed(1) + '%' : 'N/A'} / ${Number.isFinite(Number(mpcGtContract.transport_fallback_overlap_on_high_error_rate)) ? Number(mpcGtContract.transport_fallback_overlap_on_high_error_rate).toFixed(1) + '%' : 'N/A'}</td></tr>`;
                html += `<tr><td>Lateral Error / Used GT (P50-P95):</td><td style="text-align: right;">${Number.isFinite(Number(latErr.p50)) ? Number(latErr.p50).toFixed(3) : 'N/A'}-${Number.isFinite(Number(latErr.p95)) ? Number(latErr.p95).toFixed(3) : 'N/A'} m / ${Number.isFinite(Number(usedGt.p50)) ? Number(usedGt.p50).toFixed(3) : 'N/A'}-${Number.isFinite(Number(usedGt.p95)) ? Number(usedGt.p95).toFixed(3) : 'N/A'} m</td></tr>`;
                html += `<tr><td>At-Car GT / Lookahead GT (P50-P95):</td><td style="text-align: right;">${Number.isFinite(Number(atCarGt.p50)) ? Number(atCarGt.p50).toFixed(3) : 'N/A'}-${Number.isFinite(Number(atCarGt.p95)) ? Number(atCarGt.p95).toFixed(3) : 'N/A'} m / ${Number.isFinite(Number(lookaheadGt.p50)) ? Number(lookaheadGt.p50).toFixed(3) : 'N/A'}-${Number.isFinite(Number(lookaheadGt.p95)) ? Number(lookaheadGt.p95).toFixed(3) : 'N/A'} m</td></tr>`;
                html += `<tr><td>GT Delta / Road Offset (P50-P95):</td><td style="text-align: right;">${Number.isFinite(Number(gtDelta.p50)) ? Number(gtDelta.p50).toFixed(3) : 'N/A'}-${Number.isFinite(Number(gtDelta.p95)) ? Number(gtDelta.p95).toFixed(3) : 'N/A'} m / ${Number.isFinite(Number(roadOffset.p50)) ? Number(roadOffset.p50).toFixed(3) : 'N/A'}-${Number.isFinite(Number(roadOffset.p95)) ? Number(roadOffset.p95).toFixed(3) : 'N/A'} m <span style="color:#a0a0a0;">(semantic gate: >=${Number(limits.semantic_mismatch_on_high_error_min_pct || 50).toFixed(1)}%, absolute gate: >=${Number(limits.absolute_coordinate_mismatch_on_high_error_min_pct || 50).toFixed(1)}%)</span></td></tr>`;
                html += '</table>';
                html += '</div>';
            }

            const contractHealth = summary.curvature_contract_health || null;
            const firstFaultChain = summary.first_fault_chain || null;
            if (contractHealth && typeof contractHealth === 'object') {
                const availability = String(contractHealth.availability || 'unavailable').toLowerCase();
                const limits = contractHealth.limits || {};
                const withFailedLimit = (valueText, failed, limitText) => {
                    if (!failed || !limitText) return valueText;
                    return `${valueText} <span style="color:#a0a0a0;">(${limitText})</span>`;
                };
                const finiteOrNull = (v) => {
                    const n = Number(v);
                    return Number.isFinite(n) ? n : null;
                };
                const sourceMode = String(contractHealth.primary_source_mode || 'unknown');
                const divergedRate = finiteOrNull(contractHealth.curvature_source_diverged_rate);
                const divergenceP95 = finiteOrNull(contractHealth.curvature_source_divergence_p95);
                const commitStreak = Number.isFinite(Number(contractHealth.curve_intent_commit_streak_max_frames))
                    ? Number(contractHealth.curve_intent_commit_streak_max_frames)
                    : null;
                const feasViolationRate = finiteOrNull(contractHealth.feasibility_violation_rate);
                const backstopRate = finiteOrNull(contractHealth.feasibility_backstop_active_rate);
                const consistencyRate = finiteOrNull(contractHealth.curvature_contract_consistency_rate);
                const mapUntrustedRate = finiteOrNull(contractHealth.map_health_untrusted_rate);
                const trackMismatchRate = finiteOrNull(contractHealth.track_mismatch_rate);
                const completeContract = finiteOrNull(contractHealth.telemetry_completeness_rate_curvature_contract);
                const completeFeas = finiteOrNull(contractHealth.telemetry_completeness_rate_feasibility);
                const lookupP50 = finiteOrNull(contractHealth.map_segment_lookup_success_rate_p50);
                const teleportMax = finiteOrNull(contractHealth.map_teleport_skip_count_max);
                const odometerJumpP95 = finiteOrNull(contractHealth.map_odometer_jump_rate_p95);

                const divergedRateLimit = finiteOrNull(limits.curvature_source_diverged_rate_max_pct) ?? 5.0;
                const feasViolationLimit = finiteOrNull(limits.feasibility_violation_rate_max_pct) ?? 5.0;
                const mapUntrustedLimit = finiteOrNull(limits.map_health_untrusted_rate_max_pct) ?? 1.0;
                const trackMismatchLimit = finiteOrNull(limits.track_mismatch_rate_max_pct) ?? 0.0;
                const consistencyMin = finiteOrNull(limits.curvature_contract_consistency_rate_min_pct) ?? 99.0;
                const completenessMin = finiteOrNull(limits.telemetry_completeness_rate_min_pct) ?? 99.0;

                const divergedRateFailed = divergedRate !== null && divergedRate > divergedRateLimit;
                const feasViolationFailed = feasViolationRate !== null && feasViolationRate > feasViolationLimit;
                const consistencyFailed = consistencyRate !== null && consistencyRate < consistencyMin;
                const mapUntrustedFailed = mapUntrustedRate !== null && mapUntrustedRate > mapUntrustedLimit;
                const trackMismatchFailed = trackMismatchRate !== null && trackMismatchRate > trackMismatchLimit;
                const completeContractFailed = completeContract !== null && completeContract < completenessMin;
                const completeFeasFailed = completeFeas !== null && completeFeas < completenessMin;

                html += '<div id="summary-section-curvature-contract" style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1.5rem; border-left: 4px solid #4a90e2;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Curvature Contract Health</h3>';
                html += '<table style="width: 100%; color: #e0e0e0;">';
                html += `<tr><td>Primary Source:</td><td style="text-align: right;">${this.escapeHtml(sourceMode)}</td></tr>`;
                html += `<tr><td>Source Divergence P95:</td><td style="text-align: right;">${divergenceP95 !== null ? divergenceP95.toFixed(5) : 'N/A'}</td></tr>`;
                html += `<tr><td>Source Diverged Rate:</td><td style="text-align: right; color: ${divergedRateFailed ? '#ff6b6b' : '#4caf50'};">${
                    divergedRate !== null
                        ? withFailedLimit(`${divergedRate.toFixed(2)}%`, divergedRateFailed, `<=${divergedRateLimit.toFixed(2)}%`)
                        : 'N/A'
                }</td></tr>`;
                html += `<tr><td>Contract Consistency Rate:</td><td style="text-align: right; color: ${consistencyFailed ? '#ff6b6b' : '#4caf50'};">${
                    consistencyRate !== null
                        ? withFailedLimit(`${consistencyRate.toFixed(2)}%`, consistencyFailed, `>=${consistencyMin.toFixed(2)}%`)
                        : 'N/A'
                }</td></tr>`;
                html += `<tr><td>COMMIT Streak (Max):</td><td style="text-align: right;">${commitStreak !== null ? `${commitStreak} frames` : 'N/A'}</td></tr>`;
                html += '</table>';
                if (availability !== 'available') {
                    html += '<div style="margin-top: 0.5rem; color: #a0a0a0;">N/A (instrumentation missing)</div>';
                }
                html += '</div>';

                html += '<div id="summary-section-feasibility-coherency" style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1.5rem; border-left: 4px solid #4a90e2;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Feasibility Coherency</h3>';
                html += '<table style="width: 100%; color: #e0e0e0;">';
                html += `<tr><td>Feasibility Violation Rate:</td><td style="text-align: right; color: ${feasViolationFailed ? '#ff6b6b' : '#4caf50'};">${
                    feasViolationRate !== null
                        ? withFailedLimit(`${feasViolationRate.toFixed(2)}%`, feasViolationFailed, `<=${feasViolationLimit.toFixed(2)}%`)
                        : 'N/A'
                }</td></tr>`;
                html += `<tr><td>Backstop Active Rate:</td><td style="text-align: right;">${backstopRate !== null ? `${backstopRate.toFixed(2)}%` : 'N/A'}</td></tr>`;
                html += `<tr><td>Telemetry Completeness (Contract):</td><td style="text-align: right; color: ${completeContractFailed ? '#ff6b6b' : '#4caf50'};">${
                    completeContract !== null
                        ? withFailedLimit(`${completeContract.toFixed(2)}%`, completeContractFailed, `>=${completenessMin.toFixed(2)}%`)
                        : 'N/A'
                }</td></tr>`;
                html += `<tr><td>Telemetry Completeness (Feasibility):</td><td style="text-align: right; color: ${completeFeasFailed ? '#ff6b6b' : '#4caf50'};">${
                    completeFeas !== null
                        ? withFailedLimit(`${completeFeas.toFixed(2)}%`, completeFeasFailed, `>=${completenessMin.toFixed(2)}%`)
                        : 'N/A'
                }</td></tr>`;
                html += '</table></div>';

                html += '<div id="summary-section-map-health" style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1.5rem; border-left: 4px solid #4a90e2;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Map Health</h3>';
                html += '<table style="width: 100%; color: #e0e0e0;">';
                html += `<tr><td>Map Health Untrusted Rate:</td><td style="text-align: right; color: ${mapUntrustedFailed ? '#ff6b6b' : '#4caf50'};">${
                    mapUntrustedRate !== null
                        ? withFailedLimit(`${mapUntrustedRate.toFixed(2)}%`, mapUntrustedFailed, `<=${mapUntrustedLimit.toFixed(2)}%`)
                        : 'N/A'
                }</td></tr>`;
                html += `<tr><td>Track Mismatch Rate:</td><td style="text-align: right; color: ${trackMismatchFailed ? '#ff6b6b' : '#4caf50'};">${
                    trackMismatchRate !== null
                        ? withFailedLimit(`${trackMismatchRate.toFixed(2)}%`, trackMismatchFailed, `<=${trackMismatchLimit.toFixed(2)}%`)
                        : 'N/A'
                }</td></tr>`;
                html += `<tr><td>Map Lookup Success (P50):</td><td style="text-align: right;">${lookupP50 !== null ? `${lookupP50.toFixed(2)}%` : 'N/A'}</td></tr>`;
                html += `<tr><td>Map Teleport Skip Count (Max):</td><td style="text-align: right;">${teleportMax !== null ? teleportMax.toFixed(0) : 'N/A'}</td></tr>`;
                html += `<tr><td>Map Odometer Jump Rate (P95):</td><td style="text-align: right;">${odometerJumpP95 !== null ? `${odometerJumpP95.toFixed(4)}` : 'N/A'}</td></tr>`;
                html += '</table></div>';
            }

            if (firstFaultChain && typeof firstFaultChain === 'object') {
                const d = firstFaultChain.first_divergence_frame;
                const i = firstFaultChain.first_infeasible_frame;
                const s = firstFaultChain.first_speed_above_feasibility_frame;
                const b = firstFaultChain.first_boundary_breach_frame;
                const chainText = [
                    `diverge=${d ?? 'N/A'}`,
                    `infeasible=${i ?? 'N/A'}`,
                    `overspeed=${s ?? 'N/A'}`,
                    `boundary=${b ?? 'N/A'}`,
                ].join(' → ');
                html += '<div id="summary-section-first-fault-chain" style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1.5rem; border-left: 4px solid #4a90e2;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">First Fault Chain</h3>';
                html += `<div style="color: #e0e0e0;">${this.escapeHtml(chainText)}</div>`;
                html += '</div>';
            }

            const chassisGround = summary.chassis_ground || null;
            if (chassisGround && typeof chassisGround === 'object') {
                const availability = String(chassisGround.availability || '').toLowerCase();
                const limits = chassisGround.limits || {};
                const health = String(chassisGround.health || 'UNKNOWN').toUpperCase();
                const configuredMin = Number(chassisGround.configured_min_clearance_m);
                const effectiveMin = Number(chassisGround.effective_min_clearance_m);
                const penetrationMax = Number(chassisGround.penetration_max_m);
                const contactRate = Number(chassisGround.contact_rate_pct);
                const clearanceP05 = Number(chassisGround.clearance_p05_m);
                const fallbackRate = Number(chassisGround.force_fallback_rate_pct);
                const wheelReadyRate = Number(chassisGround.wheel_colliders_ready_rate_pct);

                const contactLimit = Number(limits.warn_contact_rate_pct_max);
                const penetrationLimit = Number(limits.warn_penetration_m_max);
                const fallbackLimit = Number(limits.fallback_warn_rate_pct_max);

                let healthColor = '#888';
                if (health === 'GOOD') healthColor = '#4caf50';
                else if (health === 'WARN') healthColor = '#ffa500';
                else if (health === 'POOR') healthColor = '#ff6b6b';

                const withFailLimit = (valueText, failed, limitText) => {
                    if (!failed || !limitText) return valueText;
                    return `${valueText} <span style="color:#a0a0a0;">(${limitText})</span>`;
                };

                let penetrationText = 'N/A';
                let contactText = 'N/A';
                let fallbackText = 'N/A';
                let clearanceText = 'N/A';
                let wheelReadyText = 'N/A';
                let configuredText = 'N/A';
                let effectiveText = 'N/A';
                let penetrationColor = '#888';
                let contactColor = '#888';
                let fallbackColor = '#888';

                if (availability === 'available') {
                    if (Number.isFinite(configuredMin)) configuredText = `${configuredMin.toFixed(3)} m`;
                    if (Number.isFinite(effectiveMin)) effectiveText = `${effectiveMin.toFixed(3)} m`;
                    if (Number.isFinite(clearanceP05)) clearanceText = `${clearanceP05.toFixed(3)} m`;
                    if (Number.isFinite(wheelReadyRate)) wheelReadyText = `${wheelReadyRate.toFixed(2)}%`;

                    if (Number.isFinite(penetrationMax)) {
                        const failed = Number.isFinite(penetrationLimit) && penetrationMax > penetrationLimit;
                        penetrationColor = failed ? '#ff6b6b' : '#4caf50';
                        const base = `${penetrationMax.toFixed(3)} m`;
                        const limit = Number.isFinite(penetrationLimit) ? `<=${penetrationLimit.toFixed(3)} m` : '';
                        penetrationText = withFailLimit(base, failed, limit);
                    }
                    if (Number.isFinite(contactRate)) {
                        const failed = Number.isFinite(contactLimit) && contactRate > contactLimit;
                        contactColor = failed ? '#ff6b6b' : '#4caf50';
                        const base = `${contactRate.toFixed(2)}%`;
                        const limit = Number.isFinite(contactLimit) ? `<=${contactLimit.toFixed(2)}%` : '';
                        contactText = withFailLimit(base, failed, limit);
                    }
                    if (Number.isFinite(fallbackRate)) {
                        const failed = Number.isFinite(fallbackLimit) && fallbackRate > fallbackLimit;
                        fallbackColor = failed ? '#ff6b6b' : '#4caf50';
                        const base = `${fallbackRate.toFixed(2)}%`;
                        const limit = Number.isFinite(fallbackLimit) ? `<=${fallbackLimit.toFixed(2)}%` : '';
                        fallbackText = withFailLimit(base, failed, limit);
                    }
                }

                html += '<div id="summary-section-chassis-ground" style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1.5rem; border-left: 4px solid #4a90e2;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Chassis-Ground Health</h3>';
                html += '<table style="width: 100%; color: #e0e0e0;">';
                html += `<tr><td>Health:</td><td style="text-align: right; color: ${healthColor};">${withLimitHint(health, healthColor, 'GOOD')}</td></tr>`;
                html += `<tr><td>Configured Min Clearance:</td><td style="text-align: right;">${configuredText}</td></tr>`;
                html += `<tr><td>Effective Min Clearance:</td><td style="text-align: right;">${effectiveText}</td></tr>`;
                html += `<tr><td>Penetration Max:</td><td style="text-align: right; color: ${penetrationColor};">${penetrationText}</td></tr>`;
                html += `<tr><td>Contact Rate:</td><td style="text-align: right; color: ${contactColor};">${contactText}</td></tr>`;
                html += `<tr><td>Clearance P05:</td><td style="text-align: right;">${clearanceText}</td></tr>`;
                html += `<tr><td>Force Fallback Rate:</td><td style="text-align: right; color: ${fallbackColor};">${fallbackText}</td></tr>`;
                html += `<tr><td>Wheel-Colliders Ready Rate:</td><td style="text-align: right;">${wheelReadyText}</td></tr>`;
                html += '</table>';
                if (availability !== 'available') {
                    html += '<div style="margin-top: 0.5rem; color: #a0a0a0;">N/A (instrumentation missing)</div>';
                }
                html += '</div>';
            }

            // Top-down timing/projection diagnostics (instrumentation-only)
            if (topdownDiagnostics && !topdownDiagnostics.error) {
                const dtTraj = topdownDiagnostics.dt_topdown_traj || {};
                const dtUnity = topdownDiagnostics.dt_topdown_unity || {};
                const syncQuality = topdownDiagnostics.sync_quality || 'unknown';
                const qualityColor = syncQuality === 'good' ? '#4caf50' : (syncQuality === 'warn' ? '#ffa500' : '#ff6b6b');
                const dtTrajP95Ms = Number.isFinite(dtTraj.p95_ms) ? dtTraj.p95_ms : null;
                const dtTrajP95GoodLimitMs = 33.5;
                const dtTrajP95Failed = dtTrajP95Ms !== null && dtTrajP95Ms > dtTrajP95GoodLimitMs;
                const dtTrajP95Color = dtTrajP95Ms === null ? '#e0e0e0' : (dtTrajP95Failed ? '#ff6b6b' : '#4caf50');
                const dtTrajP95Text = dtTrajP95Ms !== null
                    ? `${dtTrajP95Ms.toFixed(1)} ms${dtTrajP95Failed ? ` (<=${dtTrajP95GoodLimitMs.toFixed(1)} ms)` : ''}`
                    : '-';
                const missingTopdownProj = Array.isArray(topdownDiagnostics.topdown_projection_fields_missing)
                    ? topdownDiagnostics.topdown_projection_fields_missing.length
                    : 0;
                const idxDeltaTraj = topdownDiagnostics.topdown_traj_index_delta || {};
                const idxDeltaUnity = topdownDiagnostics.topdown_unity_index_delta || {};
                const mismatchSuspected = !!topdownDiagnostics.timestamp_domain_mismatch_suspected;
                const streamFrontUnity = topdownDiagnostics.stream_front_unity_dt_ms_stats || {};
                const streamTopdownUnity = topdownDiagnostics.stream_topdown_unity_dt_ms_stats || {};
                const streamTopdownFront = topdownDiagnostics.stream_topdown_front_dt_ms_stats || {};
                const streamTopdownFrontFrame = topdownDiagnostics.stream_topdown_front_frame_id_delta_stats || {};
                const streamFrontAge = topdownDiagnostics.stream_front_latest_age_ms_stats || {};
                const streamTopdownAge = topdownDiagnostics.stream_topdown_latest_age_ms_stats || {};
                const streamFrontQueue = topdownDiagnostics.stream_front_queue_depth_stats || {};
                const streamTopdownQueue = topdownDiagnostics.stream_topdown_queue_depth_stats || {};
                const streamFrontTsRealtime = topdownDiagnostics.stream_front_timestamp_minus_realtime_ms_stats || {};
                const streamTopdownTsRealtime = topdownDiagnostics.stream_topdown_timestamp_minus_realtime_ms_stats || {};
                const topdownOrthoStats = topdownDiagnostics.topdown_orthographic_size_stats || {};
                const topdownMppStats = topdownDiagnostics.topdown_meters_per_pixel_stats || {};
                const topdownForwardYStats = topdownDiagnostics.topdown_forward_y_stats || {};
                const topdownReady = !!topdownDiagnostics.topdown_calibrated_projection_ready;
                this.topdownCalibratedProjectionReady = topdownReady;
                const topdownCalibratedToggle = document.getElementById('toggle-topdown-calibrated-projection');
                if (topdownCalibratedToggle && !this.topdownProjectionToggleTouched) {
                    // Default to calibrated projection only when diagnostics say it is safe.
                    topdownCalibratedToggle.checked = topdownReady;
                }
                html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1.5rem; border-left: 4px solid #4a90e2;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Top-Down Overlay Trust (Instrumentation)</h3>';
                html += '<table style="width: 100%; color: #e0e0e0;">';
                html += `<tr><td>Top-Down Sync Quality:</td><td style="text-align: right; color: ${qualityColor};">${withLimitHint(syncQuality.toUpperCase(), qualityColor, 'GOOD')}</td></tr>`;
                html += `<tr><td>Top-Down ↔ Trajectory Δt (P95):</td><td style="text-align: right; color: ${dtTrajP95Color};">${dtTrajP95Text}</td></tr>`;
                html += `<tr><td>Top-Down ↔ Trajectory Δt (Max):</td><td style="text-align: right;">${dtTraj.max_ms !== null && dtTraj.max_ms !== undefined ? dtTraj.max_ms.toFixed(1) + ' ms' : '-'}</td></tr>`;
                html += `<tr><td>Top-Down ↔ Unity Δt (P95):</td><td style="text-align: right;">${dtUnity.p95_ms !== null && dtUnity.p95_ms !== undefined ? dtUnity.p95_ms.toFixed(1) + ' ms' : '-'}</td></tr>`;
                html += `<tr><td>Top-Down ↔ Unity Δt (Max):</td><td style="text-align: right;">${dtUnity.max_ms !== null && dtUnity.max_ms !== undefined ? dtUnity.max_ms.toFixed(1) + ' ms' : '-'}</td></tr>`;
                html += `<tr><td>Top-Down ↔ Trajectory Index Δ (P95 abs):</td><td style="text-align: right;">${idxDeltaTraj.p95_abs !== null && idxDeltaTraj.p95_abs !== undefined ? idxDeltaTraj.p95_abs.toFixed(1) + ' frames' : '-'}</td></tr>`;
                html += `<tr><td>Top-Down ↔ Unity Index Δ (P95 abs):</td><td style="text-align: right;">${idxDeltaUnity.p95_abs !== null && idxDeltaUnity.p95_abs !== undefined ? idxDeltaUnity.p95_abs.toFixed(1) + ' frames' : '-'}</td></tr>`;
                html += `<tr><td>Consume Lag Front↔Unity (P95 abs):</td><td style="text-align: right;">${streamFrontUnity.p95_abs !== null && streamFrontUnity.p95_abs !== undefined ? streamFrontUnity.p95_abs.toFixed(1) + ' ms' : '-'}</td></tr>`;
                html += `<tr><td>Consume Lag TopDown↔Unity (P95 abs):</td><td style="text-align: right;">${streamTopdownUnity.p95_abs !== null && streamTopdownUnity.p95_abs !== undefined ? streamTopdownUnity.p95_abs.toFixed(1) + ' ms' : '-'}</td></tr>`;
                html += `<tr><td>Consume Lag TopDown↔Front (P95 abs):</td><td style="text-align: right;">${streamTopdownFront.p95_abs !== null && streamTopdownFront.p95_abs !== undefined ? streamTopdownFront.p95_abs.toFixed(1) + ' ms' : '-'}</td></tr>`;
                html += `<tr><td>Consume Frame Δ TopDown-Front (P95 abs):</td><td style="text-align: right;">${streamTopdownFrontFrame.p95_abs !== null && streamTopdownFrontFrame.p95_abs !== undefined ? streamTopdownFrontFrame.p95_abs.toFixed(1) + ' frames' : '-'}</td></tr>`;
                html += `<tr><td>Bridge Front Latest Age (P95 abs):</td><td style="text-align: right;">${streamFrontAge.p95_abs !== null && streamFrontAge.p95_abs !== undefined ? streamFrontAge.p95_abs.toFixed(1) + ' ms' : '-'}</td></tr>`;
                html += `<tr><td>Bridge TopDown Latest Age (P95 abs):</td><td style="text-align: right;">${streamTopdownAge.p95_abs !== null && streamTopdownAge.p95_abs !== undefined ? streamTopdownAge.p95_abs.toFixed(1) + ' ms' : '-'}</td></tr>`;
                html += `<tr><td>Bridge Front Queue Depth (mean):</td><td style="text-align: right;">${streamFrontQueue.mean !== null && streamFrontQueue.mean !== undefined ? streamFrontQueue.mean.toFixed(1) : '-'}</td></tr>`;
                html += `<tr><td>Bridge TopDown Queue Depth (mean):</td><td style="text-align: right;">${streamTopdownQueue.mean !== null && streamTopdownQueue.mean !== undefined ? streamTopdownQueue.mean.toFixed(1) : '-'}</td></tr>`;
                html += `<tr><td>Front (timestamp - realtime) P95 abs:</td><td style="text-align: right;">${streamFrontTsRealtime.p95_abs !== null && streamFrontTsRealtime.p95_abs !== undefined ? streamFrontTsRealtime.p95_abs.toFixed(1) + ' ms' : '-'}</td></tr>`;
                html += `<tr><td>TopDown (timestamp - realtime) P95 abs:</td><td style="text-align: right;">${streamTopdownTsRealtime.p95_abs !== null && streamTopdownTsRealtime.p95_abs !== undefined ? streamTopdownTsRealtime.p95_abs.toFixed(1) + ' ms' : '-'}</td></tr>`;
                const missingProjColor = missingTopdownProj > 0 ? '#ffa500' : '#4caf50';
                html += `<tr><td>Top-Down Projection Fields Missing:</td><td style="text-align: right; color: ${missingProjColor};">${withLimitHint(String(missingTopdownProj), missingProjColor, '0')}</td></tr>`;
                html += `<tr><td>Top-Down Ortho Size (mean):</td><td style="text-align: right;">${topdownOrthoStats.mean !== null && topdownOrthoStats.mean !== undefined ? topdownOrthoStats.mean.toFixed(2) : '-'}</td></tr>`;
                html += `<tr><td>Top-Down Scale (m/px mean):</td><td style="text-align: right;">${topdownMppStats.mean !== null && topdownMppStats.mean !== undefined ? topdownMppStats.mean.toFixed(4) : '-'}</td></tr>`;
                html += `<tr><td>Top-Down Forward Y (mean):</td><td style="text-align: right;">${topdownForwardYStats.mean !== null && topdownForwardYStats.mean !== undefined ? topdownForwardYStats.mean.toFixed(3) : '-'}</td></tr>`;
                const readyColor = topdownReady ? '#4caf50' : '#ffa500';
                const mismatchColor = mismatchSuspected ? '#ffa500' : '#4caf50';
                html += `<tr><td>Calibrated Projection Ready:</td><td style="text-align: right; color: ${readyColor};">${withLimitHint(topdownReady ? 'YES' : 'NO', readyColor, 'YES')}</td></tr>`;
                html += `<tr><td>Timestamp Domain Mismatch Suspected:</td><td style="text-align: right; color: ${mismatchColor};">${withLimitHint(mismatchSuspected ? 'YES' : 'NO', mismatchColor, 'NO')}</td></tr>`;
                html += '</table>';
                html += '<div style="margin-top: 0.5rem; color: #a0a0a0; font-size: 0.85rem;">';
                html += 'Use this card to separate timing mismatch from projection/calibration gaps. No control behavior is affected.';
                html += '</div></div>';
            }
            
            // Helper function for color coding
            const getColorForValue = (value, thresholds) => {
                if (value <= thresholds.good) return '#4caf50';  // Green
                if (value <= thresholds.acceptable) return '#ffa500';  // Orange
                return '#ff6b6b';  // Red
            };
            const G_MPS2 = 9.80665;
            
            html += '<h3 id="summary-section-perception" style="margin: 1rem 0 0.5rem; color: #9bdcff;">Perception</h3>';
            // Perception Quality
            html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
            html += '<h3 style="margin-top: 0; color: #4a90e2;">Perception Quality</h3>';
            html += '<table style="width: 100%; color: #e0e0e0;">';
            const laneDetColor = summary.perception_quality.lane_detection_rate >= 90 ? '#4caf50' : summary.perception_quality.lane_detection_rate >= 70 ? '#ffa500' : '#ff6b6b';
            const staleRawRate = summary.perception_quality.stale_raw_rate ?? summary.perception_quality.stale_perception_rate ?? 0;
            const staleHardRate = summary.perception_quality.stale_hard_rate ?? staleRawRate;
            const staleVisibilityRate = summary.perception_quality.stale_fallback_visibility_rate
                ?? Math.max(0, staleRawRate - staleHardRate);
            const staleHardColor = staleHardRate < 10 ? '#4caf50' : staleHardRate < 20 ? '#ffa500' : '#ff6b6b';
            const stabilityScore = summary.perception_quality.perception_stability_score;
            const stabilityColor = stabilityScore !== undefined
                ? (stabilityScore >= 80 ? '#4caf50' : stabilityScore >= 60 ? '#ffa500' : '#ff6b6b')
                : '#888';
            const instabilityColor = summary.perception_quality.perception_instability_detected === 0 ? '#4caf50' : '#ff6b6b';
            html += `<tr><td>Lane Detection Rate:</td><td style="text-align: right; color: ${laneDetColor};">${withLimitHint(summary.perception_quality.lane_detection_rate.toFixed(1) + '%', laneDetColor, '>=90%')}</td></tr>`;
            html += `<tr><td>Confidence (Mean):</td><td style="text-align: right;">${summary.perception_quality.perception_confidence_mean.toFixed(3)}</td></tr>`;
            html += `<tr><td>Jumps Detected:</td><td style="text-align: right;">${summary.perception_quality.perception_jumps_detected || 0}</td></tr>`;
            if (summary.perception_quality.perception_instability_detected !== undefined) {
                html += `<tr><td>Instability Events:</td><td style="text-align: right; color: ${instabilityColor};">${summary.perception_quality.perception_instability_detected}</td></tr>`;
            }
            html += `<tr><td>Stale Raw Rate:</td><td style="text-align: right;">${staleRawRate.toFixed(1)}%</td></tr>`;
            html += `<tr><td>Stale Hard Rate:</td><td style="text-align: right; color: ${staleHardColor};">${withLimitHint(staleHardRate.toFixed(1) + '%', staleHardColor, '<10%')}</td></tr>`;
            html += `<tr><td>Stale Visibility Fallback:</td><td style="text-align: right;">${staleVisibilityRate.toFixed(1)}%</td></tr>`;
            if (stabilityScore !== undefined) {
                html += `<tr><td>Stability Score:</td><td style="text-align: right; color: ${stabilityColor};">${withLimitHint(stabilityScore.toFixed(1) + '%', stabilityColor, '>=80%')}</td></tr>`;
            }
            if (summary.perception_quality.lane_line_jitter_p95 !== undefined) {
                const jitterColor = getColorForValue(
                    summary.perception_quality.lane_line_jitter_p95,
                    { good: 0.3, acceptable: 0.6 }
                );
                html += `<tr><td>Lane Line Jitter (P95):</td><td style="text-align: right; color: ${jitterColor};">${withLimitHint(summary.perception_quality.lane_line_jitter_p95.toFixed(3) + 'm', jitterColor, '<=0.30m')}</td></tr>`;
            }
            if (summary.perception_quality.reference_jitter_p95 !== undefined) {
                const refJitterColor = getColorForValue(
                    summary.perception_quality.reference_jitter_p95,
                    { good: 0.15, acceptable: 0.25 }
                );
                html += `<tr><td>Reference Jitter (P95):</td><td style="text-align: right; color: ${refJitterColor};">${withLimitHint(summary.perception_quality.reference_jitter_p95.toFixed(3) + 'm', refJitterColor, '<=0.15m')}</td></tr>`;
            }
            if (summary.perception_quality.single_lane_rate !== undefined) {
                const singleLaneColor = summary.perception_quality.single_lane_rate < 5 ? '#4caf50'
                    : summary.perception_quality.single_lane_rate < 15 ? '#ffa500' : '#ff6b6b';
                html += `<tr><td>Single Lane Rate:</td><td style="text-align: right; color: ${singleLaneColor};">${withLimitHint(summary.perception_quality.single_lane_rate.toFixed(1) + '%', singleLaneColor, '<5%')}</td></tr>`;
            }
            if (summary.perception_quality.right_lane_low_visibility_rate !== undefined) {
                const rightLowColor = summary.perception_quality.right_lane_low_visibility_rate < 5 ? '#4caf50'
                    : summary.perception_quality.right_lane_low_visibility_rate < 15 ? '#ffa500' : '#ff6b6b';
                html += `<tr><td>Right Lane Low Visibility:</td><td style="text-align: right; color: ${rightLowColor};">${withLimitHint(summary.perception_quality.right_lane_low_visibility_rate.toFixed(1) + '%', rightLowColor, '<5%')}</td></tr>`;
            }
            if (summary.perception_quality.right_lane_edge_contact_rate !== undefined) {
                const edgeColor = summary.perception_quality.right_lane_edge_contact_rate < 20 ? '#4caf50'
                    : summary.perception_quality.right_lane_edge_contact_rate < 50 ? '#ffa500' : '#ffb74d';
                html += `<tr><td>Right Lane Edge Contact:</td><td style="text-align: right; color: ${edgeColor};">${withLimitHint(summary.perception_quality.right_lane_edge_contact_rate.toFixed(1) + '%', edgeColor, '<20%')}</td></tr>`;
            }
            html += '</table></div>';

            html += '<h3 id="summary-section-trajectory" style="margin: 1rem 0 0.5rem; color: #9bdcff;">Lateral</h3>';
            // Trajectory Quality
            html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
            html += '<h3 style="margin-top: 0; color: #4a90e2;">Trajectory Quality</h3>';
            html += '<table style="width: 100%; color: #e0e0e0;">';
            const availColor = summary.trajectory_quality.trajectory_availability >= 95 ? '#4caf50' : summary.trajectory_quality.trajectory_availability >= 90 ? '#ffa500' : '#ff6b6b';
            html += `<tr><td>Availability:</td><td style="text-align: right; color: ${availColor};">${withLimitHint(summary.trajectory_quality.trajectory_availability.toFixed(1) + '%', availColor, '>=95%')}</td></tr>`;
            const refAccColor = getColorForValue(summary.trajectory_quality.ref_point_accuracy_rmse, { good: 0.1, acceptable: 0.2 });
            html += `<tr><td>Reference Point Accuracy (RMSE):</td><td style="text-align: right; color: ${refAccColor};">${withLimitHint(summary.trajectory_quality.ref_point_accuracy_rmse.toFixed(3) + 'm', refAccColor, '<=0.10m')}</td></tr>`;
            html += '</table></div>';

            // Path Tracking
            html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
            html += '<h3 id="summary-section-path-tracking" style="margin-top: 0; color: #4a90e2;">Path Tracking</h3>';
            html += '<table style="width: 100%; color: #e0e0e0;">';
            const latErrColor = getColorForValue(summary.path_tracking.lateral_error_rmse, { good: 0.2, acceptable: 0.4 });
            html += `<tr><td>Lateral Error (RMSE):</td><td style="text-align: right; color: ${latErrColor};">${withLimitHint(summary.path_tracking.lateral_error_rmse.toFixed(3) + 'm', latErrColor, '<=0.20m')}</td></tr>`;
            const latMaxColor = getColorForValue(summary.path_tracking.lateral_error_max, { good: 0.5, acceptable: 1.0 });
            html += `<tr><td>Lateral Error (Max):</td><td style="text-align: right; color: ${latMaxColor};">${withLimitHint(summary.path_tracking.lateral_error_max.toFixed(3) + 'm', latMaxColor, '<=0.50m')}</td></tr>`;
            const latP95Color = getColorForValue(summary.path_tracking.lateral_error_p95, { good: 0.4, acceptable: 0.8 });
            html += `<tr><td>Lateral Error (P95):</td><td style="text-align: right; color: ${latP95Color};">${withLimitHint(summary.path_tracking.lateral_error_p95.toFixed(3) + 'm', latP95Color, '<=0.40m')}</td></tr>`;
            const headingErrDeg = summary.path_tracking.heading_error_rmse * 180 / Math.PI;
            const headingColor = getColorForValue(headingErrDeg, { good: 10, acceptable: 20 });
            html += `<tr><td>Heading Error (RMSE):</td><td style="text-align: right; color: ${headingColor};">${withLimitHint(headingErrDeg.toFixed(1) + '°', headingColor, '<=10°')}</td></tr>`;
            const timeInLaneColor = summary.path_tracking.time_in_lane >= 90 ? '#4caf50' : summary.path_tracking.time_in_lane >= 70 ? '#ffa500' : '#ff6b6b';
            html += `<tr><td>Time in Lane:</td><td style="text-align: right; color: ${timeInLaneColor};">${withLimitHint(summary.path_tracking.time_in_lane.toFixed(1) + '%', timeInLaneColor, '>=90%')}</td></tr>`;
            html += '</table></div>';

            // Passenger comfort (primary, g-based)
            const comfort = summary.comfort || null;
            if (comfort) {
                const accelP95SI = comfort.acceleration_p95 ?? null;
                const accelP95FiltSI = comfort.acceleration_p95_filtered ?? null;
                const jerkP95SI = comfort.jerk_p95 ?? null;
                const jerkP95FiltSI = comfort.jerk_p95_filtered ?? null;
                const cmdJerkP95SI = comfort.commanded_jerk_p95 ?? null;
                const latAccelP95SI = comfort.lateral_accel_p95 ?? null;
                const latJerkP95SI = comfort.lateral_jerk_p95 ?? null;
                const accelP95G = comfort.acceleration_p95_g ?? (accelP95SI !== null ? accelP95SI / G_MPS2 : null);
                const accelP95FiltG = comfort.acceleration_p95_filtered_g ?? (accelP95FiltSI !== null ? accelP95FiltSI / G_MPS2 : null);
                const jerkP95Gps = comfort.jerk_p95_gps ?? (jerkP95SI !== null ? jerkP95SI / G_MPS2 : null);
                const jerkP95FiltGps = comfort.jerk_p95_filtered_gps ?? (jerkP95FiltSI !== null ? jerkP95FiltSI / G_MPS2 : null);
                const cmdJerkP95Gps = cmdJerkP95SI !== null ? cmdJerkP95SI / G_MPS2 : null;
                const latAccelP95G = comfort.lateral_accel_p95_g ?? (latAccelP95SI !== null ? latAccelP95SI / G_MPS2 : null);
                const latJerkP95Gps = comfort.lateral_jerk_p95_gps ?? (latJerkP95SI !== null ? latJerkP95SI / G_MPS2 : null);
                const accelGateG = comfort.comfort_gate_thresholds_g?.longitudinal_accel_p95_g ?? (3.0 / 9.80665);
                const jerkGateGps = comfort.comfort_gate_thresholds_g?.longitudinal_jerk_p95_gps ?? (6.0 / 9.80665);
                const accelColor = accelP95G !== null ? getColorForValue(accelP95G, { good: accelGateG, acceptable: accelGateG * 1.5 }) : '#888';
                const cmdJerkColor = cmdJerkP95Gps !== null ? getColorForValue(cmdJerkP95Gps, { good: jerkGateGps, acceptable: jerkGateGps * 1.5 }) : '#888';
                const jerkColor = cmdJerkColor;  // Gate metric = commanded jerk

                html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
                html += '<h3 id="summary-section-passenger-comfort" style="margin-top: 0; color: #4a90e2;">Passenger Comfort (Gs)</h3>';
                html += '<div style="color: #a0a0a0; margin-bottom: 0.5rem; font-size: 0.85rem;">Primary comfort gates are in g / g/s (SI shown in parentheses).</div>';
                html += '<table style="width: 100%; color: #e0e0e0;">';
                html += `<tr><td>Accel P95:</td><td style="text-align: right; color: ${accelColor};">${withLimitHint(`${accelP95G !== null ? accelP95G.toFixed(2) : '-'} g (${accelP95SI !== null ? accelP95SI.toFixed(2) : '-'} m/s²)`, accelColor, `<=${accelGateG.toFixed(2)} g`)}</td></tr>`;
                html += `<tr><td>Accel P95 (Filt):</td><td style="text-align: right;">${accelP95FiltG !== null ? accelP95FiltG.toFixed(2) : '-'} g (${accelP95FiltSI !== null ? accelP95FiltSI.toFixed(2) : '-'} m/s²)</td></tr>`;
                html += `<tr><td>Jerk P95 (Cmd):</td><td style="text-align: right; color: ${cmdJerkColor};">${withLimitHint(`${cmdJerkP95Gps !== null ? cmdJerkP95Gps.toFixed(2) : '-'} g/s (${cmdJerkP95SI !== null ? cmdJerkP95SI.toFixed(2) : '-'} m/s³)`, cmdJerkColor, `<=${jerkGateGps.toFixed(2)} g/s`)}</td></tr>`;
                html += `<tr><td>Jerk P95 (Measured):</td><td style="text-align: right; color: #888;">${jerkP95Gps !== null ? jerkP95Gps.toFixed(2) : '-'} g/s (${jerkP95SI !== null ? jerkP95SI.toFixed(2) : '-'} m/s³) <small style="color:#666;">diagnostic</small></td></tr>`;
                html += `<tr><td>Jerk P95 (Filt):</td><td style="text-align: right; color: #888;">${jerkP95FiltGps !== null ? jerkP95FiltGps.toFixed(2) : '-'} g/s (${jerkP95FiltSI !== null ? jerkP95FiltSI.toFixed(2) : '-'} m/s³) <small style="color:#666;">diagnostic</small></td></tr>`;
                html += `<tr><td>Lat Accel P95:</td><td style="text-align: right;">${latAccelP95G !== null ? latAccelP95G.toFixed(3) : '-'} g (${latAccelP95SI !== null ? latAccelP95SI.toFixed(2) : '-'} m/s²)</td></tr>`;
                html += `<tr><td>Lat Jerk P95:</td><td style="text-align: right;">${latJerkP95Gps !== null ? latJerkP95Gps.toFixed(3) : '-'} g/s (${latJerkP95SI !== null ? latJerkP95SI.toFixed(2) : '-'} m/s³)</td></tr>`;
                html += `<tr><td>Comfort Gates:</td><td style="text-align: right;">Accel ≤ ${accelGateG.toFixed(2)} g, Jerk ≤ ${jerkGateGps.toFixed(2)} g/s</td></tr>`;
                html += '</table></div>';
            }

            // Control mode indicator
            const controlMode = summary.control_mode || 'pid';
            const modeLabels = {
                'pure_pursuit': 'Pure Pursuit',
                'mpc': 'MPC (Linear)',
                'hybrid_pp_mpc': 'Hybrid PP + MPC',
                'stanley': 'Stanley',
                'hybrid_stanley_pp': 'Hybrid Stanley + PP',
                'hybrid_stanley_pp_mpc': 'Hybrid Stanley + PP + MPC',
                'pid': 'PID',
            };
            const modeColors = {
                'pure_pursuit': '#4a90e2',
                'mpc': '#9c27b0',
                'hybrid_pp_mpc': '#9c27b0',
                'stanley': '#4caf50',
                'hybrid_stanley_pp': '#4caf50',
                'hybrid_stanley_pp_mpc': '#9c27b0',
                'pid': '#4a90e2',
            };
            const modeLabel = modeLabels[controlMode] || controlMode;
            const modeColor = modeColors[controlMode] || '#4a90e2';
            html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
            html += '<h3 id="summary-section-control-mode" style="margin-top: 0; color: #4a90e2;">Control Mode</h3>';
            html += '<table style="width: 100%; color: #e0e0e0;">';
            html += `<tr><td>Active Mode:</td><td style="text-align: right; color: ${modeColor}; font-weight: bold;">${modeLabel}</td></tr>`;
            if (summary.regime_summary) {
                const rs = summary.regime_summary;
                const stanleyFrames = rs.stanley_frames || 0;
                if (stanleyFrames > 0) {
                    html += `<tr><td style="color:#4caf50;">Stanley Frames:</td><td style="text-align: right; color:#4caf50;">${stanleyFrames} (${((stanleyFrames / (rs.total_frames || 1)) * 100).toFixed(1)}%)</td></tr>`;
                }
                html += `<tr><td>PP Frames / MPC Frames:</td><td style="text-align: right;">${rs.pp_frames} / ${rs.mpc_frames} (${(rs.mpc_fraction * 100).toFixed(1)}% MPC)</td></tr>`;
                if (rs.blend_frames > 0) {
                    html += `<tr><td>Blend Transition Frames:</td><td style="text-align: right;">${rs.blend_frames}</td></tr>`;
                }
            }
            if (controlMode === 'pure_pursuit' || controlMode === 'hybrid_pp_mpc') {
                const ppFbGain = summary.pp_feedback_gain ?? '-';
                const ppMeanLd = summary.pp_mean_lookahead_distance ?? '-';
                const ppJumpCount = summary.pp_ref_jump_clamped_count ?? 0;
                html += `<tr><td>PP Feedback Gain:</td><td style="text-align: right;">${typeof ppFbGain === 'number' ? ppFbGain.toFixed(2) : ppFbGain}</td></tr>`;
                html += `<tr><td>Mean Lookahead Distance:</td><td style="text-align: right;">${typeof ppMeanLd === 'number' ? ppMeanLd.toFixed(2) + 'm' : ppMeanLd}</td></tr>`;
                html += `<tr><td>Ref Jump Clamp Events:</td><td style="text-align: right;">${ppJumpCount}</td></tr>`;
            }
            html += '</table>';

            // MPC Health Card — inline below control mode when MPC is active
            if (summary.mpc_health && summary.mpc_health.mpc_frames > 0) {
                const mh = summary.mpc_health;
                const gateIcon = (pass) => pass === true ? '<span style="color:#4caf50;">&#10003;</span>' : (pass === false ? '<span style="color:#ff6b6b;">&#10007;</span>' : '');
                const gateColor = (pass) => pass === true ? '#4caf50' : (pass === false ? '#ff6b6b' : '#e0e0e0');
                html += '<div style="margin-top: 0.75rem; padding-top: 0.75rem; border-top: 1px solid #444;">';
                html += '<strong style="color: #4caf50;">MPC Health</strong>';
                html += '<table style="width: 100%; color: #e0e0e0; margin-top: 0.4rem;">';
                if (mh.feasibility_rate != null) {
                    html += `<tr><td>Feasibility Rate:</td><td style="text-align: right; color: ${gateColor(mh.feasibility_gate_pass)};">${(mh.feasibility_rate * 100).toFixed(2)}% ${gateIcon(mh.feasibility_gate_pass)} <span style="color:#888;font-size:0.8em;">(&ge;99.5%)</span></td></tr>`;
                }
                if (mh.solve_time_p95_ms != null) {
                    html += `<tr><td>Solve Time P50 / P95 / Max:</td><td style="text-align: right; color: ${gateColor(mh.solve_time_gate_pass)};">${mh.solve_time_p50_ms.toFixed(2)} / ${mh.solve_time_p95_ms.toFixed(2)} / ${mh.solve_time_max_ms.toFixed(2)} ms ${gateIcon(mh.solve_time_gate_pass)} <span style="color:#888;font-size:0.8em;">(&le;5ms)</span></td></tr>`;
                }
                if (mh.fallback_rate != null) {
                    const fbColor = mh.fallback_rate < 0.005 ? '#4caf50' : '#ff6b6b';
                    html += `<tr><td>Fallback Rate:</td><td style="text-align: right; color: ${fbColor};">${(mh.fallback_rate * 100).toFixed(2)}%</td></tr>`;
                }
                if (mh.max_consecutive_failures != null) {
                    html += `<tr><td>Max Consecutive Failures:</td><td style="text-align: right;">${mh.max_consecutive_failures}</td></tr>`;
                }
                html += '</table></div>';
            }

            html += '</div>';

            // Controller diagnostics (secondary, steering-domain)
            html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
            html += '<h3 id="summary-section-controller-diagnostics" style="margin-top: 0; color: #4a90e2;">Controller Diagnostics</h3>';
            html += '<div style="color: #a0a0a0; margin-bottom: 0.5rem; font-size: 0.85rem;">Steering-domain metrics for controller tuning, not direct ride comfort gates.</div>';
            html += '<table style="width: 100%; color: #e0e0e0;">';
            const steerJerkColor = getColorForValue(summary.control_smoothness.steering_jerk_max, { good: 0.5, acceptable: 1.0 });
            html += `<tr><td>Steering Jerk (Max):</td><td style="text-align: right; color: ${steerJerkColor};">${withLimitHint(summary.control_smoothness.steering_jerk_max.toFixed(3) + '/s²', steerJerkColor, '<=0.50/s²')}</td></tr>`;
            const rateColor = getColorForValue(summary.control_smoothness.steering_rate_max, { good: 2.0, acceptable: 4.0 });
            html += `<tr><td>Steering Rate (Max):</td><td style="text-align: right; color: ${rateColor};">${withLimitHint(summary.control_smoothness.steering_rate_max.toFixed(3) + '/s', rateColor, '<=2.0/s')}</td></tr>`;
            const smoothnessColor = summary.control_smoothness.steering_smoothness >= 2.0 ? '#4caf50' : summary.control_smoothness.steering_smoothness >= 1.0 ? '#ffa500' : '#ff6b6b';
            html += `<tr><td>Steering Smoothness:</td><td style="text-align: right; color: ${smoothnessColor};">${withLimitHint(summary.control_smoothness.steering_smoothness.toFixed(2), smoothnessColor, '>=2.0')}</td></tr>`;
            const oscColor = getColorForValue(summary.control_smoothness.oscillation_frequency, { good: 1.0, acceptable: 2.0 });
            html += `<tr><td>Oscillation Frequency:</td><td style="text-align: right; color: ${oscColor};">${withLimitHint(summary.control_smoothness.oscillation_frequency.toFixed(2) + 'Hz', oscColor, '<=1.0Hz')}</td></tr>`;
            if (summary.control_smoothness.oscillation_zero_crossing_rate_hz !== undefined) {
                const zcr = summary.control_smoothness.oscillation_zero_crossing_rate_hz;
                const zcrColor = getColorForValue(zcr, { good: 0.3, acceptable: 0.6 });
                html += `<tr><td>Oscillation Zero-Crossing Rate:</td><td style="text-align: right; color: ${zcrColor};">${withLimitHint(zcr.toFixed(2) + 'Hz', zcrColor, '<=0.30Hz')}</td></tr>`;
            }
            if (summary.control_smoothness.oscillation_rms_growth_slope_mps !== undefined) {
                const slope = summary.control_smoothness.oscillation_rms_growth_slope_mps;
                const slopeColor = slope <= 0 ? '#4caf50' : slope <= 0.01 ? '#ffa500' : '#ff6b6b';
                html += `<tr><td>Oscillation RMS Growth Slope:</td><td style="text-align: right; color: ${slopeColor};">${withLimitHint(slope.toFixed(4) + ' m/s', slopeColor, '<=0.0000 m/s')}</td></tr>`;
            }
            if (
                summary.control_smoothness.oscillation_rms_window_start_m !== undefined
                && summary.control_smoothness.oscillation_rms_window_end_m !== undefined
            ) {
                const rmsStart = summary.control_smoothness.oscillation_rms_window_start_m;
                const rmsEnd = summary.control_smoothness.oscillation_rms_window_end_m;
                html += `<tr><td>Oscillation RMS (Start → End):</td><td style="text-align: right;">${rmsStart.toFixed(3)}m → ${rmsEnd.toFixed(3)}m</td></tr>`;
            }
            if (summary.control_smoothness.oscillation_amplitude_runaway !== undefined) {
                const runaway = Boolean(summary.control_smoothness.oscillation_amplitude_runaway);
                const curveSuppressed = Boolean(summary.control_smoothness.oscillation_curve_suppressed);
                const curveFrac = summary.control_smoothness.oscillation_curve_fraction;
                if (curveSuppressed) {
                    const pct = curveFrac !== undefined ? (curveFrac * 100).toFixed(0) : '?';
                    html += `<tr><td>Oscillation Amplitude Runaway:</td><td style="text-align: right; color: #888;">N/A <small style="color:#666;">(curved track ${pct}% — RMS growth is tracking bias)</small></td></tr>`;
                } else {
                    const runawayColor = runaway ? '#ff6b6b' : '#4caf50';
                    html += `<tr><td>Oscillation Amplitude Runaway:</td><td style="text-align: right; color: ${runawayColor};">${withLimitHint(runaway ? 'YES' : 'NO', runawayColor, 'NO')}</td></tr>`;
                }
            }
            const curveIntentDiag = summary.curve_intent_diagnostics || null;
            if (curveIntentDiag && curveIntentDiag.available) {
                const armRate = Number(curveIntentDiag.arm_early_enough_rate ?? 0);
                const undercallSkipped = curveIntentDiag.undercall_skipped_reason != null;
                const undercallRate = undercallSkipped ? null : Number(curveIntentDiag.undercall_frame_rate ?? 0);
                const armColor = armRate >= 80 ? '#4caf50' : armRate >= 60 ? '#ffa500' : '#ff6b6b';
                html += `<tr><td>Curve Intent Arm-Early Rate:</td><td style="text-align: right; color: ${armColor};">${withLimitHint(armRate.toFixed(1) + '%', armColor, '>=80%')}</td></tr>`;
                if (undercallSkipped) {
                    const gtMax = Number(curveIntentDiag.gt_max_curvature ?? 0).toFixed(4);
                    const floor = Number(curveIntentDiag.gt_curvature_floor ?? 0.005).toFixed(3);
                    html += `<tr><td>Curve Curvature Undercall Rate:</td><td style="text-align: right; color: #888;">N/A <small style="color:#666;">(GT max κ=${gtMax} < ${floor} floor)</small></td></tr>`;
                } else {
                    const undercallColor = undercallRate <= 25 ? '#4caf50' : undercallRate <= 40 ? '#ffa500' : '#ff6b6b';
                    html += `<tr><td>Curve Curvature Undercall Rate:</td><td style="text-align: right; color: ${undercallColor};">${withLimitHint(undercallRate.toFixed(1) + '%', undercallColor, '<=25%')}</td></tr>`;
                    html += `<tr><td>Curve Curvature Ratio (P50/P95):</td><td style="text-align: right;">${Number(curveIntentDiag.curvature_ratio_p50 ?? 0).toFixed(2)} / ${Number(curveIntentDiag.curvature_ratio_p95 ?? 0).toFixed(2)}</td></tr>`;
                }
            }
            const curveLocalContract = summary.curve_local_contract || null;
            const localArcSummary = summary.local_curve_reference || null;
            const turnInOwner = summary.turn_in_owner || null;
            if (curveLocalContract && curveLocalContract.curve_local_contract_available) {
                const localStraightRate = Number(curveLocalContract.curve_local_active_straight_rate ?? 0);
                const farStraightRate = Number(curveLocalContract.curve_preview_far_active_straight_rate ?? 0);
                const earlyCommitCount = Number(curveLocalContract.curve_local_commit_without_distance_ready_count ?? 0);
                const reentryWithoutGateCount = Number(curveLocalContract.curve_local_reentry_without_gate_count ?? 0);
                const pingpongCount = Number(curveLocalContract.curve_local_watchdog_pingpong_count ?? 0);
                const localCommitStreak = Number(curveLocalContract.curve_local_commit_streak_max_frames ?? 0);
                const floorBreachCount = Number(curveLocalContract.pp_curve_local_floor_breach_count ?? 0);
                const collapseCount = Number(curveLocalContract.curve_lookahead_collapse_violation_count ?? 0);
                const localStraightColor = localStraightRate <= 5.0 ? '#4caf50' : localStraightRate <= 10.0 ? '#ffa500' : '#ff6b6b';
                const earlyCommitColor = earlyCommitCount === 0 ? '#4caf50' : '#ff6b6b';
                const reentryColor = reentryWithoutGateCount === 0 ? '#4caf50' : '#ff6b6b';
                const pingpongColor = pingpongCount === 0 ? '#4caf50' : '#ff6b6b';
                const floorBreachColor = floorBreachCount === 0 ? '#4caf50' : '#ff6b6b';
                const collapseColor = collapseCount === 0 ? '#4caf50' : '#ff6b6b';
                html += `<tr><td>Curve Preview Active On Straights:</td><td style="text-align: right;">${farStraightRate.toFixed(1)}%</td></tr>`;
                html += `<tr><td>Curve Local Active On Straights:</td><td style="text-align: right; color: ${localStraightColor};">${withLimitHint(localStraightRate.toFixed(1) + '%', localStraightColor, '<=5.0%')}</td></tr>`;
                html += `<tr><td>Curve Local COMMIT Streak (Max):</td><td style="text-align: right;">${localCommitStreak} frames</td></tr>`;
                html += `<tr><td>Curve Re-entry Without Gate:</td><td style="text-align: right; color: ${reentryColor};">${withLimitHint(String(reentryWithoutGateCount), reentryColor, '=0')}</td></tr>`;
                html += `<tr><td>Curve Watchdog Ping-Pong:</td><td style="text-align: right; color: ${pingpongColor};">${withLimitHint(String(pingpongCount), pingpongColor, '=0')}</td></tr>`;
                html += `<tr><td>Curve COMMIT Before Distance-Ready:</td><td style="text-align: right; color: ${earlyCommitColor};">${withLimitHint(String(earlyCommitCount), earlyCommitColor, '=0')}</td></tr>`;
                html += `<tr><td>PP Local Floor Breaches:</td><td style="text-align: right; color: ${floorBreachColor};">${withLimitHint(String(floorBreachCount), floorBreachColor, '=0')}</td></tr>`;
                html += `<tr><td>Lookahead Collapse Violations:</td><td style="text-align: right; color: ${collapseColor};">${withLimitHint(String(collapseCount), collapseColor, '=0')}</td></tr>`;
            }
            if (turnInOwner && turnInOwner.availability === 'available') {
                const fallbackRate = Number(turnInOwner.fallback_active_rate ?? 0);
                const fallbackColor = fallbackRate <= 0.0 ? '#4caf50' : '#ff6b6b';
                const onsetP50 = Number(turnInOwner.steering_onset_minus_curve_start_frames_p50);
                const onsetColor = Number.isFinite(onsetP50) && onsetP50 < 0 ? '#4caf50' : '#ff6b6b';
                html += `<tr><td>Turn-In Owner:</td><td style="text-align: right;">${this.escapeHtml(String(turnInOwner.owner_mode || 'N/A'))}</td></tr>`;
                html += `<tr><td>Turn-In Source:</td><td style="text-align: right;">${this.escapeHtml(String(turnInOwner.entry_weight_source || 'N/A'))}</td></tr>`;
                html += `<tr><td>Turn-In Fallback Rate:</td><td style="text-align: right; color: ${fallbackColor};">${withLimitHint(fallbackRate.toFixed(1) + '%', fallbackColor, '=0%')}</td></tr>`;
                html += `<tr><td>Median Onset vs Curve Start:</td><td style="text-align: right; color: ${onsetColor};">${Number.isFinite(onsetP50) ? withLimitHint(`${onsetP50.toFixed(1)} fr`, onsetColor, '<0 fr') : '-'}</td></tr>`;
            }
            if (localArcSummary && localArcSummary.availability === 'available') {
                const fallbackRate = Number(localArcSummary.fallback_active_rate);
                const activeRate = Number(localArcSummary.active_rate);
                const plannerDeltaP50 = Number(localArcSummary.planner_delta_p50_m);
                const plannerDeltaP95 = Number(localArcSummary.planner_delta_p95_m);
                const fallbackColor = Number.isFinite(fallbackRate) && fallbackRate <= 5.0 ? '#4caf50' : '#ff6b6b';
                html += `<tr><td>Local Arc Mode:</td><td style="text-align: right;">${this.escapeHtml(String(localArcSummary.mode || 'N/A'))}</td></tr>`;
                html += `<tr><td>Local Arc Active Rate:</td><td style="text-align: right;">${Number.isFinite(activeRate) ? activeRate.toFixed(1) + '%' : '-'}</td></tr>`;
                html += `<tr><td>Local Arc Fallback Rate:</td><td style="text-align: right; color: ${fallbackColor};">${Number.isFinite(fallbackRate) ? withLimitHint(fallbackRate.toFixed(1) + '%', fallbackColor, '<=5.0%') : '-'}</td></tr>`;
                html += `<tr><td>Local Arc Planner Δ (P50/P95):</td><td style="text-align: right;">${Number.isFinite(plannerDeltaP50) && Number.isFinite(plannerDeltaP95) ? `${plannerDeltaP50.toFixed(2)} / ${plannerDeltaP95.toFixed(2)} m` : '-'}</td></tr>`;
            }
            if (comfort) {
                const ctrlAccelG = comfort.acceleration_p95_g ?? null;
                const ctrlJerkGps = comfort.jerk_p95_gps ?? null;
                const accelGateG = comfort.comfort_gate_thresholds_g?.longitudinal_accel_p95_g ?? (3.0 / 9.80665);
                const jerkGateGps = comfort.comfort_gate_thresholds_g?.longitudinal_jerk_p95_gps ?? (6.0 / 9.80665);
                const ctrlAccelColor = ctrlAccelG === null ? '#888' : getColorForValue(ctrlAccelG, { good: accelGateG, acceptable: accelGateG * 1.5 });
                const ctrlJerkColor = ctrlJerkGps === null ? '#888' : getColorForValue(ctrlJerkGps, { good: jerkGateGps, acceptable: jerkGateGps * 1.5 });
                html += `<tr><td>Longitudinal Accel P95 (Outcome):</td><td style="text-align: right; color: ${ctrlAccelColor};">${withLimitHint(ctrlAccelG !== null ? ctrlAccelG.toFixed(2) + ' g' : '-', ctrlAccelColor, `<=${accelGateG.toFixed(2)} g`)}</td></tr>`;
                html += `<tr><td>Longitudinal Jerk P95 (Outcome):</td><td style="text-align: right; color: ${ctrlJerkColor};">${withLimitHint(ctrlJerkGps !== null ? ctrlJerkGps.toFixed(2) + ' g/s' : '-', ctrlJerkColor, `<=${jerkGateGps.toFixed(2)} g/s`)}</td></tr>`;
            }
            html += '</table></div>';

            if (turnInOwner && turnInOwner.availability === 'available') {
                const fallbackRate = Number(turnInOwner.fallback_active_rate ?? 0);
                const fallbackColor = fallbackRate <= 0.0 ? '#4caf50' : '#ff6b6b';
                const onsetP50 = Number(turnInOwner.steering_onset_minus_curve_start_frames_p50);
                const onsetColor = Number.isFinite(onsetP50) && onsetP50 < 0 ? '#4caf50' : '#ff6b6b';
                const commitClampRate = Number(turnInOwner.owner_commit_band_clamp_active_rate);
                const commitProgressP50 = Number(turnInOwner.owner_commit_progress_p50);
                html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Turn-In Owner</h3>';
                html += '<table style="width:100%; color:#e0e0e0; border-collapse:collapse;">';
                html += `<tr><td>Owner Mode:</td><td style="text-align:right;">${this.escapeHtml(String(turnInOwner.owner_mode || 'N/A'))}</td></tr>`;
                html += `<tr><td>Entry-Weight Source:</td><td style="text-align:right;">${this.escapeHtml(String(turnInOwner.entry_weight_source || 'N/A'))}</td></tr>`;
                html += `<tr><td>Fallback Active Rate:</td><td style="text-align:right; color:${fallbackColor};">${withLimitHint(fallbackRate.toFixed(1) + '%', fallbackColor, '=0%')}</td></tr>`;
                html += `<tr><td>Arm Without Ready:</td><td style="text-align:right;">${Number(turnInOwner.curve_local_arm_without_ready_count ?? 0)}</td></tr>`;
                html += `<tr><td>Commit Without Ready:</td><td style="text-align:right;">${Number(turnInOwner.curve_local_commit_without_ready_count ?? 0)}</td></tr>`;
                html += `<tr><td>Commit Progress (P50):</td><td style="text-align:right;">${Number.isFinite(commitProgressP50) ? commitProgressP50.toFixed(2) : '-'}</td></tr>`;
                html += `<tr><td>Commit-Band Clamp Rate:</td><td style="text-align:right;">${Number.isFinite(commitClampRate) ? commitClampRate.toFixed(1) + '%' : '-'}</td></tr>`;
                html += `<tr><td>Median Onset vs Curve Start:</td><td style="text-align:right; color:${onsetColor};">${Number.isFinite(onsetP50) ? withLimitHint(`${onsetP50.toFixed(1)} fr`, onsetColor, '<0 fr') : '-'}</td></tr>`;
                html += '</table></div>';
            }

            if (curveLocalContract && curveLocalContract.curve_local_contract_available) {
                const gateP50 = curveLocalContract.curve_local_gate_weight_straight_p50;
                const rawP50 = curveLocalContract.curve_local_phase_raw_straight_p50;
                const farPhaseP50 = curveLocalContract.curve_preview_far_phase_straight_p50;
                const timeP50 = curveLocalContract.curve_phase_term_time_straight_p50;
                const reentryReadyRate = curveLocalContract.curve_local_reentry_ready_straight_rate;
                const reentryLimit = Number(curveLocalContract.limits?.curve_local_reentry_gate_min ?? 0.10);
                const straightSummarySource = curveLocalContract.straight_summary_source ?? 'proxy';
                const straightSummaryDelta = curveLocalContract.straight_summary_vs_segment_rate_delta_pct;
                const gateBad = Number(gateP50 ?? 0) < reentryLimit;
                const armReadyRate = Number(curveLocalContract.curve_local_arm_ready_straight_rate ?? 0);
                const commitReadyRate = Number(curveLocalContract.curve_local_commit_ready_straight_rate ?? 0);
                const pathSustainRate = Number(curveLocalContract.curve_local_path_sustain_active_straight_rate ?? 0);
                html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Curve State Root Cause</h3>';
                html += '<table style="width:100%; color:#e0e0e0; border-collapse:collapse;">';
                html += `<tr><td>Straight Summary Source:</td><td style="text-align:right;">${this.escapeHtml(String(straightSummarySource))}${Number.isFinite(Number(straightSummaryDelta)) ? ` <span style="color:#888;">(Δ ${Number(straightSummaryDelta).toFixed(2)}%)</span>` : ''}</td></tr>`;
                html += `<tr><td>Straight Gate Weight (P50):</td><td style="text-align:right; color:${gateBad ? '#ff6b6b' : '#4caf50'};">${withLimitHint(Number.isFinite(Number(gateP50)) ? Number(gateP50).toFixed(2) : '-', gateBad ? '#ff6b6b' : '#4caf50', `>=${reentryLimit.toFixed(2)} to re-enter`)}</td></tr>`;
                html += `<tr><td>Straight Local Phase Raw (P50):</td><td style="text-align:right;">${Number.isFinite(Number(rawP50)) ? Number(rawP50).toFixed(2) : '-'}</td></tr>`;
                html += `<tr><td>Straight Arm-Ready Rate:</td><td style="text-align:right;">${Number.isFinite(armReadyRate) ? armReadyRate.toFixed(1) + '%' : '-'}</td></tr>`;
                html += `<tr><td>Straight Commit-Ready Rate:</td><td style="text-align:right;">${Number.isFinite(commitReadyRate) ? commitReadyRate.toFixed(1) + '%' : '-'}</td></tr>`;
                html += `<tr><td>Straight Path Sustain Rate:</td><td style="text-align:right;">${Number.isFinite(pathSustainRate) ? pathSustainRate.toFixed(1) + '%' : '-'}</td></tr>`;
                html += `<tr><td>Straight Far Preview Phase (P50):</td><td style="text-align:right;">${Number.isFinite(Number(farPhaseP50)) ? Number(farPhaseP50).toFixed(2) : '-'}</td></tr>`;
                html += `<tr><td>Straight Time Term (P50):</td><td style="text-align:right;">${Number.isFinite(Number(timeP50)) ? Number(timeP50).toFixed(2) : '-'}</td></tr>`;
                html += `<tr><td>Straight Re-entry Ready Rate:</td><td style="text-align:right;">${Number.isFinite(Number(reentryReadyRate)) ? Number(reentryReadyRate).toFixed(1) + '%' : '-'}</td></tr>`;
                html += `<tr><td>Arm Without Ready:</td><td style="text-align:right; color:${Number(curveLocalContract.curve_local_arm_without_ready_count ?? 0) === 0 ? '#4caf50' : '#ff6b6b'};">${withLimitHint(String(Number(curveLocalContract.curve_local_arm_without_ready_count ?? 0)), Number(curveLocalContract.curve_local_arm_without_ready_count ?? 0) === 0 ? '#4caf50' : '#ff6b6b', '=0')}</td></tr>`;
                html += `<tr><td>Commit Without Ready:</td><td style="text-align:right; color:${Number(curveLocalContract.curve_local_commit_without_ready_count ?? 0) === 0 ? '#4caf50' : '#ff6b6b'};">${withLimitHint(String(Number(curveLocalContract.curve_local_commit_without_ready_count ?? 0)), Number(curveLocalContract.curve_local_commit_without_ready_count ?? 0) === 0 ? '#4caf50' : '#ff6b6b', '=0')}</td></tr>`;
                html += `<tr><td>Re-entry Without Gate:</td><td style="text-align:right; color:${Number(curveLocalContract.curve_local_reentry_without_gate_count ?? 0) === 0 ? '#4caf50' : '#ff6b6b'};">${withLimitHint(String(Number(curveLocalContract.curve_local_reentry_without_gate_count ?? 0)), Number(curveLocalContract.curve_local_reentry_without_gate_count ?? 0) === 0 ? '#4caf50' : '#ff6b6b', '=0')}</td></tr>`;
                html += `<tr><td>Watchdog Ping-Pong:</td><td style="text-align:right; color:${Number(curveLocalContract.curve_local_watchdog_pingpong_count ?? 0) === 0 ? '#4caf50' : '#ff6b6b'};">${withLimitHint(String(Number(curveLocalContract.curve_local_watchdog_pingpong_count ?? 0)), Number(curveLocalContract.curve_local_watchdog_pingpong_count ?? 0) === 0 ? '#4caf50' : '#ff6b6b', '=0')}</td></tr>`;
                html += '</table></div>';
            }

            if (localArcSummary && localArcSummary.availability === 'available') {
                const fallbackRate = Number(localArcSummary.fallback_active_rate);
                const fallbackLimit = Number(localArcSummary.limits?.fallback_active_rate_max_pct ?? 5.0);
                const fallbackColor = Number.isFinite(fallbackRate) && fallbackRate <= fallbackLimit ? '#4caf50' : '#ff6b6b';
                html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Local Arc Reference</h3>';
                html += '<table style="width:100%; color:#e0e0e0; border-collapse:collapse;">';
                html += `<tr><td>Mode:</td><td style="text-align:right;">${this.escapeHtml(String(localArcSummary.mode || 'N/A'))}</td></tr>`;
                html += `<tr><td>Source Mode:</td><td style="text-align:right;">${this.escapeHtml(String(localArcSummary.source_mode || 'N/A'))}</td></tr>`;
                html += `<tr><td>Fallback Reason Mode:</td><td style="text-align:right;">${this.escapeHtml(String(localArcSummary.fallback_reason_mode || 'N/A'))}</td></tr>`;
                html += `<tr><td>Active Rate:</td><td style="text-align:right;">${Number.isFinite(Number(localArcSummary.active_rate)) ? Number(localArcSummary.active_rate).toFixed(1) + '%' : '-'}</td></tr>`;
                html += `<tr><td>Shadow-Only Rate:</td><td style="text-align:right;">${Number.isFinite(Number(localArcSummary.shadow_only_rate)) ? Number(localArcSummary.shadow_only_rate).toFixed(1) + '%' : '-'}</td></tr>`;
                html += `<tr><td>Valid Rate:</td><td style="text-align:right;">${Number.isFinite(Number(localArcSummary.valid_rate)) ? Number(localArcSummary.valid_rate).toFixed(1) + '%' : '-'}</td></tr>`;
                html += `<tr><td>Fallback Active Rate:</td><td style="text-align:right; color:${fallbackColor};">${Number.isFinite(fallbackRate) ? withLimitHint(fallbackRate.toFixed(1) + '%', fallbackColor, `<=${fallbackLimit.toFixed(1)}%`) : '-'}</td></tr>`;
                html += `<tr><td>Blend Weight (P50):</td><td style="text-align:right;">${Number.isFinite(Number(localArcSummary.blend_weight_p50)) ? Number(localArcSummary.blend_weight_p50).toFixed(2) : '-'}</td></tr>`;
                html += `<tr><td>Progress Weight (P50):</td><td style="text-align:right;">${Number.isFinite(Number(localArcSummary.progress_weight_p50)) ? Number(localArcSummary.progress_weight_p50).toFixed(2) : '-'}</td></tr>`;
                html += `<tr><td>Planner Δ (P50/P95):</td><td style="text-align:right;">${Number.isFinite(Number(localArcSummary.planner_delta_p50_m)) && Number.isFinite(Number(localArcSummary.planner_delta_p95_m)) ? `${Number(localArcSummary.planner_delta_p50_m).toFixed(2)} / ${Number(localArcSummary.planner_delta_p95_m).toFixed(2)} m` : '-'}</td></tr>`;
                html += `<tr><td>Target Distance (P50):</td><td style="text-align:right;">${Number.isFinite(Number(localArcSummary.target_distance_p50_m)) ? Number(localArcSummary.target_distance_p50_m).toFixed(2) + ' m' : '-'}</td></tr>`;
                html += `<tr><td>Arc Curvature (P50):</td><td style="text-align:right;">${Number.isFinite(Number(localArcSummary.arc_curvature_p50)) ? Number(localArcSummary.arc_curvature_p50).toFixed(4) : '-'}</td></tr>`;
                html += `<tr><td>Turn Events:</td><td style="text-align:right;">${Number(localArcSummary.turn_event_count ?? 0)}</td></tr>`;
                html += '</table></div>';
            }

            const curveTurnEvents = Array.isArray(summary.curve_turn_events) ? summary.curve_turn_events : [];
            if (curveTurnEvents.length > 0) {
                html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Curve Turn Events</h3>';
                html += '<table style="width:100%; color:#e0e0e0; border-collapse:collapse;">';
                html += '<tr><th style="text-align:left; padding:0.3rem 0.4rem;">Curve</th><th style="text-align:right; padding:0.3rem 0.4rem;">Entry</th><th style="text-align:right; padding:0.3rem 0.4rem;">Curve Start</th><th style="text-align:right; padding:0.3rem 0.4rem;">Local Entry</th><th style="text-align:right; padding:0.3rem 0.4rem;">Commit</th><th style="text-align:right; padding:0.3rem 0.4rem;">Steer Onset</th><th style="text-align:right; padding:0.3rem 0.4rem;">Onset Dist/TTC</th><th style="text-align:right; padding:0.3rem 0.4rem;">Onset vs Start</th><th style="text-align:right; padding:0.3rem 0.4rem;">Entry Sev</th><th style="text-align:right; padding:0.3rem 0.4rem;">Entry On</th><th style="text-align:right; padding:0.3rem 0.4rem;">Entry Horizon</th><th style="text-align:right; padding:0.3rem 0.4rem;">Entry Driver</th><th style="text-align:right; padding:0.3rem 0.4rem;">Commit Ready</th><th style="text-align:right; padding:0.3rem 0.4rem;">Commit Driver</th><th style="text-align:right; padding:0.3rem 0.4rem;">Owner</th><th style="text-align:right; padding:0.3rem 0.4rem;">Fallback</th><th style="text-align:right; padding:0.3rem 0.4rem;">Local Arc</th><th style="text-align:right; padding:0.3rem 0.4rem;">Local Arc Blend/Δ</th><th style="text-align:right; padding:0.3rem 0.4rem;">Owner Nom/Commit</th><th style="text-align:right; padding:0.3rem 0.4rem;">Commit Prog</th><th style="text-align:right; padding:0.3rem 0.4rem;">Band-Floor</th><th style="text-align:right; padding:0.3rem 0.4rem;">Band Clamp</th><th style="text-align:right; padding:0.3rem 0.4rem;">Peak |Lat|</th><th style="text-align:right; padding:0.3rem 0.4rem;">Peak |Hdg|</th><th style="text-align:right; padding:0.3rem 0.4rem;">Pre-Ld Step Min</th><th style="text-align:right; padding:0.3rem 0.4rem;">Floor Rescue Max/Mean</th><th style="text-align:right; padding:0.3rem 0.4rem;">Late Turn-In</th><th style="text-align:right; padding:0.3rem 0.4rem;">PP Ld Min</th></tr>';
                curveTurnEvents.forEach((event) => {
                    const onsetDist = Number(event.steering_onset_distance_m);
                    const onsetTtc = Number(event.steering_onset_ttc_s);
                    const onsetVsStart = Number(event.steering_onset_minus_curve_start_frames);
                    const lateTurnIn = Boolean(event.late_turn_in);
                    const lateColor = lateTurnIn ? '#ff6b6b' : '#4caf50';
                    const preLdStepMin = Number(event.pp_pre_floor_shorten_step_min_m_per_frame);
                    const floorRescueMax = Number(event.pp_floor_rescue_delta_max_m);
                    const floorRescueMean = Number(event.pp_floor_rescue_delta_mean_m);
                    const entrySeverityP50 = Number(event.curve_local_entry_severity_p50);
                    const entryOnP50 = Number(event.curve_local_entry_on_effective_p50);
                    const entryDistStartP50 = Number(event.curve_local_phase_distance_start_effective_p50_m);
                    const entryTimeStartP50 = Number(event.curve_local_phase_time_start_effective_p50_s);
                    const entryDriverMode = event.curve_local_entry_driver_mode;
                    const commitReadyAtEntry = Number(event.curve_local_commit_ready_at_entry);
                    const commitDriverMode = event.curve_local_commit_driver_mode;
                    const ownerMode = event.reference_lookahead_owner_mode || event.reference_lookahead_owner_mode_at_entry;
                    const fallbackRate = Number(event.reference_lookahead_fallback_active_rate);
                    const ownerNominalP50 = Number(event.reference_lookahead_owner_nominal_target_p50_m);
                    const ownerCommitBandP50 = Number(event.reference_lookahead_owner_commit_band_target_p50_m);
                    const ownerCommitProgressP50 = Number(event.reference_lookahead_owner_commit_progress_p50);
                    const ownerBandMinusFloorP50 = Number(event.reference_lookahead_owner_commit_band_minus_floor_p50_m);
                    const ownerClampRate = Number(event.reference_lookahead_owner_commit_band_clamp_active_rate);
                    const ownerClampDeltaMax = Number(event.reference_lookahead_owner_commit_band_clamp_delta_max_m);
                    const localArcMode = event.local_curve_reference_mode || '-';
                    const localArcSource = event.local_curve_reference_source_mode || '-';
                    const localArcActiveRate = Number(event.local_curve_reference_active_rate);
                    const localArcFallbackRate = Number(event.local_curve_reference_fallback_rate);
                    const localArcBlendP50 = Number(event.local_curve_reference_blend_weight_p50);
                    const localArcPlannerDeltaP50 = Number(event.local_curve_reference_vs_planner_delta_p50_m);
                    const rescueColor = Number.isFinite(floorRescueMax) && floorRescueMax > 1.0 ? '#ff6b6b' : '#e0e0e0';
                    const fallbackColor = Number.isFinite(fallbackRate) && fallbackRate > 0.0 ? '#ff6b6b' : '#4caf50';
                    const clampColor = Number.isFinite(ownerClampRate) && ownerClampRate > 25.0 ? '#ff6b6b' : '#e0e0e0';
                    html += `<tr>
                        <td style="padding:0.3rem 0.4rem;">${this.escapeHtml(String(event.curve_index ?? '-'))}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(Number(event.entry_frame)) ? Number(event.entry_frame) : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(Number(event.curve_start_frame)) ? Number(event.curve_start_frame) : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(Number(event.curve_local_entry_frame)) ? Number(event.curve_local_entry_frame) : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(Number(event.curve_local_commit_frame)) ? Number(event.curve_local_commit_frame) : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(Number(event.steering_onset_frame)) ? Number(event.steering_onset_frame) : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(onsetDist) && Number.isFinite(onsetTtc) ? `${onsetDist.toFixed(2)} m / ${onsetTtc.toFixed(2)} s` : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(onsetVsStart) ? `${onsetVsStart > 0 ? '+' : ''}${Math.trunc(onsetVsStart)} fr` : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(entrySeverityP50) ? entrySeverityP50.toFixed(2) : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(entryOnP50) ? entryOnP50.toFixed(2) : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(entryDistStartP50) || Number.isFinite(entryTimeStartP50) ? `${Number.isFinite(entryDistStartP50) ? entryDistStartP50.toFixed(2) : '-'} m / ${Number.isFinite(entryTimeStartP50) ? entryTimeStartP50.toFixed(2) : '-'} s` : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${entryDriverMode ? this.escapeHtml(String(entryDriverMode)) : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(commitReadyAtEntry) ? (commitReadyAtEntry > 0.5 ? 'YES' : 'NO') : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${commitDriverMode ? this.escapeHtml(String(commitDriverMode)) : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${ownerMode ? this.escapeHtml(String(ownerMode)) : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem; color:${fallbackColor};">${Number.isFinite(fallbackRate) ? withLimitHint(fallbackRate.toFixed(1) + '%', fallbackColor, '=0%') : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${this.escapeHtml(String(localArcMode))}<br><span style="color:#888;">${this.escapeHtml(String(localArcSource))}</span><br>${Number.isFinite(localArcActiveRate) ? localArcActiveRate.toFixed(1) : '-'}% / ${Number.isFinite(localArcFallbackRate) ? localArcFallbackRate.toFixed(1) : '-'}%</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(localArcBlendP50) || Number.isFinite(localArcPlannerDeltaP50) ? `${Number.isFinite(localArcBlendP50) ? localArcBlendP50.toFixed(2) : '-'} / ${Number.isFinite(localArcPlannerDeltaP50) ? localArcPlannerDeltaP50.toFixed(2) : '-'} m` : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(ownerNominalP50) || Number.isFinite(ownerCommitBandP50) ? `${Number.isFinite(ownerNominalP50) ? ownerNominalP50.toFixed(2) : '-'} / ${Number.isFinite(ownerCommitBandP50) ? ownerCommitBandP50.toFixed(2) : '-'} m` : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(ownerCommitProgressP50) ? ownerCommitProgressP50.toFixed(2) : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(ownerBandMinusFloorP50) ? ownerBandMinusFloorP50.toFixed(2) + ' m' : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem; color:${clampColor};">${Number.isFinite(ownerClampRate) || Number.isFinite(ownerClampDeltaMax) ? `${Number.isFinite(ownerClampRate) ? ownerClampRate.toFixed(1) : '-'}% / ${Number.isFinite(ownerClampDeltaMax) ? ownerClampDeltaMax.toFixed(2) : '-'} m` : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(Number(event.peak_lateral_error_m)) ? Number(event.peak_lateral_error_m).toFixed(3) + ' m' : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(Number(event.peak_heading_error_rad)) ? Number(event.peak_heading_error_rad).toFixed(3) + ' rad' : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(preLdStepMin) ? preLdStepMin.toFixed(3) + ' m/fr' : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem; color:${rescueColor};">${Number.isFinite(floorRescueMax) ? `${floorRescueMax.toFixed(2)} / ${Number.isFinite(floorRescueMean) ? floorRescueMean.toFixed(2) : '-'} m` : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem; color:${lateColor};">${withLimitHint(lateTurnIn ? 'YES' : 'NO', lateColor, 'NO')}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(Number(event.pp_lookahead_min_m)) ? Number(event.pp_lookahead_min_m).toFixed(2) + ' m' : '-'}</td>
                    </tr>`;
                });
                html += '</table></div>';
            }

            const curveStraightSegments = Array.isArray(summary.curve_straight_segments) ? summary.curve_straight_segments : [];
            if (curveStraightSegments.length > 0) {
                html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Straight Segment Latch Inspector</h3>';
                html += '<table style="width:100%; color:#e0e0e0; border-collapse:collapse;">';
                html += '<tr><th style="text-align:left; padding:0.3rem 0.4rem;">Straight</th><th style="text-align:right; padding:0.3rem 0.4rem;">Frames</th><th style="text-align:right; padding:0.3rem 0.4rem;">Far Active</th><th style="text-align:right; padding:0.3rem 0.4rem;">Local Active</th><th style="text-align:right; padding:0.3rem 0.4rem;">Arm Ready</th><th style="text-align:right; padding:0.3rem 0.4rem;">Commit Ready</th><th style="text-align:right; padding:0.3rem 0.4rem;">Path Sustain</th><th style="text-align:right; padding:0.3rem 0.4rem;">Ping-Pong</th><th style="text-align:right; padding:0.3rem 0.4rem;">Gate P50</th><th style="text-align:right; padding:0.3rem 0.4rem;">Raw P50</th></tr>';
                curveStraightSegments.forEach((segment) => {
                    const localRate = Number(segment.local_active_rate ?? 0);
                    const localColor = localRate <= 5.0 ? '#4caf50' : localRate <= 10.0 ? '#ffa500' : '#ff6b6b';
                    const armReady = Number(segment.arm_ready_rate ?? 0);
                    const commitReady = Number(segment.commit_ready_rate ?? 0);
                    const pathSustain = Number(segment.path_sustain_active_rate ?? 0);
                    const pingpong = Number(segment.watchdog_pingpong_count ?? 0);
                    const pingpongColor = pingpong === 0 ? '#4caf50' : '#ff6b6b';
                    html += `<tr>
                        <td style="padding:0.3rem 0.4rem;">S${this.escapeHtml(String(segment.straight_index ?? '-'))}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(Number(segment.start_frame)) && Number.isFinite(Number(segment.end_frame)) ? `${Number(segment.start_frame)}-${Number(segment.end_frame)}` : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(Number(segment.far_preview_active_rate)) ? Number(segment.far_preview_active_rate).toFixed(1) + '%' : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem; color:${localColor};">${withLimitHint(Number.isFinite(localRate) ? localRate.toFixed(1) + '%' : '-', localColor, '<=5.0%')}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(armReady) ? armReady.toFixed(1) + '%' : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(commitReady) ? commitReady.toFixed(1) + '%' : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(pathSustain) ? pathSustain.toFixed(1) + '%' : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem; color:${pingpongColor};">${withLimitHint(String(pingpong), pingpongColor, '=0')}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(Number(segment.gate_weight_p50)) ? Number(segment.gate_weight_p50).toFixed(2) : '-'}</td>
                        <td style="text-align:right; padding:0.3rem 0.4rem;">${Number.isFinite(Number(segment.local_phase_raw_p50)) ? Number(segment.local_phase_raw_p50).toFixed(2) : '-'}</td>
                    </tr>`;
                });
                html += '</table></div>';
            }

            // Control stability (straight-line oscillation + adaptive deadband)
            const controlStability = summary.control_stability || null;
            if (controlStability) {
                const oscMean = controlStability.straight_oscillation_mean ?? null;
                const oscMax = controlStability.straight_oscillation_max ?? null;
                const straightFrac = controlStability.straight_fraction ?? null;
                const deadbandMean = controlStability.tuned_deadband_mean ?? null;
                const deadbandMax = controlStability.tuned_deadband_max ?? null;
                const smoothingMean = controlStability.tuned_smoothing_mean ?? null;
                if (oscMean !== null && straightFrac !== null) {
                    const stabilityColor = oscMean > 0.2 ? '#ff6b6b' : oscMean > 0.1 ? '#ffa500' : '#4caf50';
                    html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
                    html += '<h3 style="margin-top: 0; color: #4a90e2;">Control Stability (Straight)</h3>';
                    html += '<table style="width: 100%; color: #e0e0e0;">';
                    html += `<tr><td>Straight Coverage:</td><td style="text-align: right;">${straightFrac.toFixed(1)}%</td></tr>`;
                    html += `<tr><td>Oscillation Mean:</td><td style="text-align: right; color: ${stabilityColor};">${withLimitHint(oscMean.toFixed(3), stabilityColor, '<=0.10')}</td></tr>`;
                    html += `<tr><td>Oscillation Max:</td><td style="text-align: right;">${oscMax !== null ? oscMax.toFixed(3) : '-'}</td></tr>`;
                    html += `<tr><td>Tuned Deadband (Mean):</td><td style="text-align: right;">${deadbandMean !== null ? deadbandMean.toFixed(3) : '-'}</td></tr>`;
                    html += `<tr><td>Tuned Deadband (Max):</td><td style="text-align: right;">${deadbandMax !== null ? deadbandMax.toFixed(3) : '-'}</td></tr>`;
                    html += `<tr><td>Smoothing α (Mean):</td><td style="text-align: right;">${smoothingMean !== null ? smoothingMean.toFixed(3) : '-'}</td></tr>`;
                    if (controlStability.straight_sign_mismatch_rate !== undefined) {
                        const mismatchRate = controlStability.straight_sign_mismatch_rate;
                        const mismatchEvents = controlStability.straight_sign_mismatch_events ?? 0;
                        const mismatchColor = mismatchRate > 15 ? '#ff6b6b' : mismatchRate > 5 ? '#ffa500' : '#4caf50';
                        html += `<tr><td>Straight Sign Mismatch Rate:</td><td style="text-align: right; color: ${mismatchColor};">${withLimitHint(mismatchRate.toFixed(1) + '%', mismatchColor, '<=5%')}</td></tr>`;
                        html += `<tr><td>Straight Sign Mismatch Events:</td><td style="text-align: right;">${mismatchEvents}</td></tr>`;
                    }
                    html += '</table></div>';

                }
            }
            
            html += '<h3 id="summary-section-longitudinal" style="margin: 1rem 0 0.5rem; color: #9bdcff;">Longitudinal</h3>';
            // Speed control
            const speedControl = summary.speed_control || null;
            if (speedControl) {
                const speedRmse = speedControl.speed_error_rmse ?? null;
                const speedMean = speedControl.speed_error_mean ?? null;
                const speedMax = speedControl.speed_error_max ?? null;
                const overspeedRate = speedControl.speed_overspeed_rate ?? null;
                const speedLimitZeroRate = speedControl.speed_limit_zero_rate ?? null;
                const surgeCount = speedControl.speed_surge_count ?? null;
                const surgeAvgDrop = speedControl.speed_surge_avg_drop ?? null;
                const surgeP95Drop = speedControl.speed_surge_p95_drop ?? null;
                const curveCapActiveRate = speedControl.curve_cap_active_rate ?? null;
                const preTurnLeadP50 = speedControl.pre_turn_arm_lead_frames_p50 ?? null;
                const preTurnLeadP95 = speedControl.pre_turn_arm_lead_frames_p95 ?? null;
                const overspeedIntoCurveRate = speedControl.overspeed_into_curve_rate ?? null;
                const infeasibleWhileCapRate = speedControl.turn_infeasible_rate_when_curve_cap_active ?? null;
                const capTrackingErrorP95 = speedControl.cap_tracking_error_p95_mps ?? null;
                const capTrackingErrorMax = speedControl.cap_tracking_error_max_mps ?? null;
                const capAbove03Rate = speedControl.frames_above_cap_0p3mps_rate ?? null;
                const capAbove10Rate = speedControl.frames_above_cap_1p0mps_rate ?? null;
                const capRecoveryP95 = speedControl.cap_recovery_frames_p95 ?? null;
                const capHardCeilingRate = speedControl.hard_ceiling_applied_rate ?? null;
                if (speedRmse !== null) {
                    const speedColor = speedRmse > 2.0 ? '#ff6b6b' : '#4caf50';
                    const overspeedCurveColor = overspeedIntoCurveRate !== null && overspeedIntoCurveRate > 10.0 ? '#ff6b6b' : '#4caf50';
                    const infeasibleCapColor = infeasibleWhileCapRate !== null && infeasibleWhileCapRate > 5.0 ? '#ff6b6b' : '#4caf50';
                    const preTurnLeadColor = preTurnLeadP50 !== null && preTurnLeadP50 < 6.0 ? '#ffa500' : '#4caf50';
                    const capTrackingErrorColor = capTrackingErrorP95 !== null && capTrackingErrorP95 > 0.5 ? '#ff6b6b' : '#4caf50';
                    const capAbove10Color = capAbove10Rate !== null && capAbove10Rate > 2.0 ? '#ff6b6b' : '#4caf50';
                    const capRecoveryColor = capRecoveryP95 !== null && capRecoveryP95 > 30.0 ? '#ff6b6b' : '#4caf50';
                    const capHardCeilingColor = capHardCeilingRate !== null && capHardCeilingRate > 0.5 ? '#ff6b6b' : '#4caf50';
                    html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
                    html += '<h3 style="margin-top: 0; color: #4a90e2;">Speed Control</h3>';
                    html += '<table style="width: 100%; color: #e0e0e0;">';
                    const MPS_TO_MPH = 2.23694;
                    const speedMinMps = speedControl.speed_min_mps ?? null;
                    const speedMaxMps = speedControl.speed_max_mps ?? null;
                    if (speedMinMps !== null && speedMaxMps !== null) {
                        html += `<tr><td>Speed Range:</td><td style="text-align: right; color: #a0a0a0;">${(speedMinMps * MPS_TO_MPH).toFixed(1)} – ${(speedMaxMps * MPS_TO_MPH).toFixed(1)} mph &nbsp;<span style="color:#666;">(${speedMinMps.toFixed(1)} – ${speedMaxMps.toFixed(1)} m/s)</span></td></tr>`;
                    }
                    html += `<tr><td>Speed Error (RMSE):</td><td style="text-align: right; color: ${speedColor};">${withLimitHint(speedRmse.toFixed(2) + ' m/s', speedColor, '<=2.0 m/s')}</td></tr>`;
                    html += `<tr><td>Speed Error (Mean):</td><td style="text-align: right;">${speedMean !== null ? speedMean.toFixed(2) : '-'}</td></tr>`;
                    html += `<tr><td>Speed Error (Max):</td><td style="text-align: right;">${speedMax !== null ? speedMax.toFixed(2) : '-'}</td></tr>`;
                    html += `<tr><td>Overspeed Rate (>0.5 m/s):</td><td style="text-align: right;">${overspeedRate !== null ? overspeedRate.toFixed(1) : '-'}%</td></tr>`;
                    html += `<tr><td>Overspeed Into Curve:</td><td style="text-align: right; color: ${overspeedCurveColor};">${withLimitHint(overspeedIntoCurveRate !== null ? overspeedIntoCurveRate.toFixed(1) + '%' : '-', overspeedCurveColor, '<=10%')}</td></tr>`;
                    html += `<tr><td>Curve-Cap Active Rate:</td><td style="text-align: right;">${curveCapActiveRate !== null ? curveCapActiveRate.toFixed(1) : '-'}%</td></tr>`;
                    html += `<tr><td>Turn Infeasible While Curve-Cap Active:</td><td style="text-align: right; color: ${infeasibleCapColor};">${withLimitHint(infeasibleWhileCapRate !== null ? infeasibleWhileCapRate.toFixed(1) + '%' : '-', infeasibleCapColor, '<=5%')}</td></tr>`;
                    html += `<tr><td>Pre-turn Arm Lead (P50/P95):</td><td style="text-align: right; color: ${preTurnLeadColor};">${withLimitHint(preTurnLeadP50 !== null && preTurnLeadP95 !== null ? `${preTurnLeadP50.toFixed(1)} / ${preTurnLeadP95.toFixed(1)} frames` : '-', preTurnLeadColor, 'P50>=6 frames')}</td></tr>`;
                    html += '<tr><td colspan="2" style="padding-top:0.6rem; color:#9fb3c8;">Cap Tracking Health</td></tr>';
                    html += `<tr><td>Cap Tracking Error P95:</td><td style="text-align: right; color: ${capTrackingErrorColor};">${withLimitHint(capTrackingErrorP95 !== null ? capTrackingErrorP95.toFixed(3) + ' m/s' : '-', capTrackingErrorColor, '<=0.50 m/s')}</td></tr>`;
                    html += `<tr><td>Cap Tracking Error Max:</td><td style="text-align: right;">${capTrackingErrorMax !== null ? capTrackingErrorMax.toFixed(3) + ' m/s' : '-'}</td></tr>`;
                    html += `<tr><td>Frames Above Cap (>0.3 / >1.0):</td><td style="text-align: right; color: ${capAbove10Color};">${withLimitHint(capAbove03Rate !== null && capAbove10Rate !== null ? `${capAbove03Rate.toFixed(1)}% / ${capAbove10Rate.toFixed(1)}%` : '-', capAbove10Color, '>1.0 <=2.0%')}</td></tr>`;
                    html += `<tr><td>Cap Recovery Frames P95:</td><td style="text-align: right; color: ${capRecoveryColor};">${withLimitHint(capRecoveryP95 !== null ? capRecoveryP95.toFixed(1) : '-', capRecoveryColor, '<=30')}</td></tr>`;
                    html += `<tr><td>Hard Ceiling Applied:</td><td style="text-align: right; color: ${capHardCeilingColor};">${withLimitHint(capHardCeilingRate !== null ? capHardCeilingRate.toFixed(2) + '%' : '-', capHardCeilingColor, '<=0.50%')}</td></tr>`;
                    html += `<tr><td>Speed Limit Missing:</td><td style="text-align: right;">${speedLimitZeroRate !== null ? speedLimitZeroRate.toFixed(1) : '-'}%</td></tr>`;
                    if (surgeCount !== null) {
                        html += `<tr><td>Straight Surge Drops (>=1.0 m/s):</td><td style="text-align: right;">${surgeCount}</td></tr>`;
                        html += `<tr><td>Straight Surge Drop (Avg):</td><td style="text-align: right;">${surgeAvgDrop !== null ? surgeAvgDrop.toFixed(2) : '-'}</td></tr>`;
                        html += `<tr><td>Straight Surge Drop (P95):</td><td style="text-align: right;">${surgeP95Drop !== null ? surgeP95Drop.toFixed(2) : '-'}</td></tr>`;
                    }
                    html += '</table></div>';
                }
            }
            // Comfort metrics are shown in Passenger Comfort (Gs) card above.

            const hotspotAttribution = comfort?.hotspot_attribution || null;
            const hotspotEntries = Array.isArray(hotspotAttribution?.entries)
                ? hotspotAttribution.entries
                : [];
            if (String(hotspotAttribution?.availability || '').toLowerCase() === 'available' && hotspotEntries.length > 0) {
                const dtNominal = Number(hotspotAttribution.dt_nominal_ms);
                const dtGapThreshold = Number(hotspotAttribution.dt_gap_threshold_ms);
                const countsByAttribution = hotspotAttribution.counts_by_attribution || {};
                const highConfidenceRate = Number(hotspotAttribution.high_confidence_rate);
                const mismatchRate = Number(hotspotAttribution.commanded_vs_measured_mismatch_rate);
                const dtInfo = [
                    Number.isFinite(dtNominal) ? `dt nominal ${dtNominal.toFixed(1)} ms` : null,
                    Number.isFinite(dtGapThreshold) ? `gap >= ${dtGapThreshold.toFixed(1)} ms` : null,
                ].filter(Boolean).join(' | ');
                html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Longitudinal Hotspot Attribution</h3>';
                if (dtInfo) {
                    html += `<div style="color:#a0a0a0; font-size:0.85rem; margin-bottom:0.6rem;">${dtInfo}</div>`;
                }
                const rollups = [];
                const countKeys = Object.keys(countsByAttribution).sort();
                if (countKeys.length > 0) {
                    rollups.push(countKeys.map((k) => `${k}=${countsByAttribution[k]}`).join(', '));
                }
                if (Number.isFinite(highConfidenceRate)) {
                    rollups.push(`high-confidence ${(highConfidenceRate * 100).toFixed(1)}%`);
                }
                if (Number.isFinite(mismatchRate)) {
                    rollups.push(`cmd-vs-measured mismatch ${(mismatchRate * 100).toFixed(1)}%`);
                }
                if (rollups.length > 0) {
                    html += `<div style="color:#9fb3c8; font-size:0.82rem; margin-bottom:0.4rem;">${this.escapeHtml(rollups.join(' | '))}</div>`;
                }
                html += '<div style="color:#a0a0a0; font-size:0.8rem; margin-bottom:0.5rem;">Legend: '
                    + '<span style="color:#64b5f6;">controller-caused</span> = commanded_longitudinal_step, longitudinal_limiter_transition | '
                    + '<span style="color:#ff6b6b;">measurement/physics</span> = ground_contact_or_penetration, timestamp_gap_derivative_artifact, physics_or_speed_estimation_spike'
                    + '</div>';
                html += '<table style="width: 100%; color: #e0e0e0; font-size:0.85rem;">';
                html += '<thead><tr style="color:#9fb3c8;">';
                html += '<th style="text-align:left;">Frame</th>';
                html += '<th style="text-align:left;">Kind</th>';
                html += '<th style="text-align:right;">|Metric|</th>';
                html += '<th style="text-align:right;">Jerk raw/filt/cmd</th>';
                html += '<th style="text-align:right;">dt_prev</th>';
                html += '<th style="text-align:right;">Limiter</th>';
                html += '<th style="text-align:right;">dt irregular</th>';
                html += '<th style="text-align:left;">Attribution</th>';
                html += '<th style="text-align:left;">Action</th>';
                html += '</tr></thead><tbody>';
                hotspotEntries.slice(0, 8).forEach((entry) => {
                    const frame = Number(entry.frame ?? -1);
                    const metric = String(entry.metric || 'n/a');
                    const metricAbs = Number(entry.metric_abs);
                    const jerkRawVal = Number(entry.jerk_raw_mps3 ?? entry.jerk_mps3);
                    const jerkFiltVal = Number(entry.jerk_filtered_mps3);
                    const jerkCmdVal = Number(entry.command_jerk_proxy_mps3);
                    const dtPrev = Number(entry.dt_prev_ms);
                    const limiterActive = Boolean(entry.limiter_active);
                    const limiterTransition = Boolean(entry.limiter_transition);
                    const dtIrregular = Boolean(entry.timestamp_irregular_nearby);
                    const attribution = String(entry.attribution || 'unknown');
                    const confidence = String(entry.confidence || 'low');
                    let attrColor = '#e0e0e0';
                    if (attribution === 'ground_contact_or_penetration' || attribution === 'timestamp_gap_derivative_artifact') {
                        attrColor = '#ff6b6b';
                    } else if (attribution === 'physics_or_speed_estimation_spike') {
                        attrColor = '#ff6b6b';
                    } else if (attribution === 'longitudinal_limiter_transition') {
                        attrColor = '#ffa500';
                    } else if (attribution === 'commanded_longitudinal_step') {
                        attrColor = '#64b5f6';
                    } else if (attribution === 'longitudinal_limiter_active') {
                        attrColor = '#ffa500';
                    }
                    const jerkTriplet = [
                        Number.isFinite(jerkRawVal) ? jerkRawVal.toFixed(2) : '-',
                        Number.isFinite(jerkFiltVal) ? jerkFiltVal.toFixed(2) : '-',
                        Number.isFinite(jerkCmdVal) ? jerkCmdVal.toFixed(2) : '-',
                    ].join(' / ');
                    const limiterText = `${limiterActive ? 'Y' : 'N'} / ${limiterTransition ? 'Y' : 'N'}`;
                    html += '<tr style="border-top:1px solid #3a3a3a;">';
                    html += `<td>${Number.isFinite(frame) ? frame : '-'}</td>`;
                    html += `<td>${this.escapeHtml(metric)}</td>`;
                    html += `<td style="text-align:right;">${Number.isFinite(metricAbs) ? metricAbs.toFixed(2) : '-'}</td>`;
                    html += `<td style="text-align:right;">${jerkTriplet}</td>`;
                    html += `<td style="text-align:right;">${Number.isFinite(dtPrev) ? dtPrev.toFixed(1) + ' ms' : '-'}</td>`;
                    html += `<td style="text-align:right; color:${limiterTransition ? '#ffa500' : (limiterActive ? '#4caf50' : '#a0a0a0')};">${limiterText}</td>`;
                    html += `<td style="text-align:right; color:${dtIrregular ? '#ff6b6b' : '#4caf50'};">${dtIrregular ? 'YES' : 'NO'}</td>`;
                    html += `<td style="color:${attrColor};">${this.escapeHtml(attribution)} <span style="color:#7f8c98;">(${this.escapeHtml(confidence)})</span></td>`;
                    if (Number.isFinite(frame) && frame >= 0) {
                        html += `<td><button style="padding:0.2rem 0.55rem; background:#4a90e2; color:white; border:none; border-radius:4px; cursor:pointer;" onclick="window.visualizer.jumpToFrame(${frame})">Jump</button></td>`;
                    } else {
                        html += '<td>-</td>';
                    }
                    html += '</tr>';
                });
                html += '</tbody></table></div>';
            }

            // Safety
            html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
            html += '<h3 id="summary-section-safety" style="margin-top: 0; color: #4a90e2;">Safety</h3>';
            html += '<table style="width: 100%; color: #e0e0e0; margin-bottom: 1rem;">';
            const outEventsColor = summary.safety.out_of_lane_events === 0 ? '#4caf50' : '#ff6b6b';
            const outTimeColor = summary.safety.out_of_lane_time < 5 ? '#4caf50' : summary.safety.out_of_lane_time < 10 ? '#ffa500' : '#ff6b6b';
            html += `<tr><td>Out-of-Lane Events:</td><td style="text-align: right; color: ${outEventsColor};">${withLimitHint(String(summary.safety.out_of_lane_events), outEventsColor, '0')}</td></tr>`;
            html += `<tr><td>Out-of-Lane Time:</td><td style="text-align: right; color: ${outTimeColor};">${withLimitHint(summary.safety.out_of_lane_time.toFixed(1) + '%', outTimeColor, '<5%')}</td></tr>`;
            if (summary.safety.out_of_lane_events_full_run !== undefined) {
                const fullEvents = Number(summary.safety.out_of_lane_events_full_run);
                const fullEventColor = fullEvents === 0 ? '#4caf50' : '#ff6b6b';
                html += `<tr><td>Out-of-Lane Events (Full Run):</td><td style="text-align: right; color: ${fullEventColor};">${withLimitHint(String(fullEvents), fullEventColor, '0')}</td></tr>`;
            }
            if (summary.safety.out_of_lane_time_full_run !== undefined) {
                const fullTime = Number(summary.safety.out_of_lane_time_full_run);
                const fullTimeColor = fullTime < 5 ? '#4caf50' : fullTime < 10 ? '#ffa500' : '#ff6b6b';
                html += `<tr><td>Out-of-Lane Time (Full Run):</td><td style="text-align: right; color: ${fullTimeColor};">${withLimitHint(fullTime.toFixed(1) + '%', fullTimeColor, '<5%')}</td></tr>`;
            }
            if (summary.safety.out_of_lane_event_at_failure_boundary !== undefined) {
                const atBoundary = Boolean(summary.safety.out_of_lane_event_at_failure_boundary);
                const boundaryColor = atBoundary ? '#ff6b6b' : '#4caf50';
                html += `<tr><td>Out-of-Lane At Failure Boundary:</td><td style="text-align: right; color: ${boundaryColor};">${withLimitHint(atBoundary ? 'YES' : 'NO', boundaryColor, 'NO')}</td></tr>`;
            }
            html += '</table>';
            
            // Out-of-Lane Events List
            if (summary.safety.out_of_lane_events_list && summary.safety.out_of_lane_events_list.length > 0) {
                html += '<div style="margin-top: 1rem; padding-top: 1rem; border-top: 1px solid #444;">';
                html += '<h4 style="margin-top: 0; margin-bottom: 0.75rem; color: #ffa500; font-size: 0.9rem;">Out-of-Lane Events (click to jump to frame):</h4>';
                html += '<div style="max-height: 300px; overflow-y: auto;">';
                html += '<table style="width: 100%; font-size: 0.85rem; border-collapse: collapse;">';
                html += '<thead><tr style="color: #888; border-bottom: 1px solid #444;">';
                html += '<th style="text-align: left; padding: 0.25rem 0.5rem;">#</th>';
                html += '<th style="text-align: left; padding: 0.25rem 0.5rem;">Frames</th>';
                html += '<th style="text-align: right; padding: 0.25rem 0.5rem;">Duration</th>';
                html += '<th style="text-align: right; padding: 0.25rem 0.5rem;">Max Error</th>';
                html += '<th style="text-align: left; padding: 0.25rem 0.5rem;">Source</th>';
                html += '</tr></thead><tbody>';
                
                summary.safety.out_of_lane_events_list.forEach((event, idx) => {
                    const isFailureEvent = summary.executive_summary.failure_detected && 
                                         event.start_frame >= (summary.executive_summary.failure_frame || 0);
                    const rowColor = isFailureEvent ? '#3a1a1a' : '#2a2a2a';
                    const textColor = isFailureEvent ? '#ff6b6b' : '#e0e0e0';
                    
                    html += `<tr style="background: ${rowColor}; cursor: pointer; border-bottom: 1px solid #333;" `;
                    html += `onclick="window.visualizer.goToFrame(${event.start_frame});" `;
                    html += `onmouseover="this.style.background='#3a3a3a';" `;
                    html += `onmouseout="this.style.background='${rowColor}';" `;
                    html += `title="Click to jump to frame ${event.start_frame}">`;
                    html += `<td style="padding: 0.25rem 0.5rem; color: ${textColor};">${idx + 1}</td>`;
                    html += `<td style="padding: 0.25rem 0.5rem; color: ${textColor}; font-weight: ${isFailureEvent ? 'bold' : 'normal'};">`;
                    html += `${event.start_frame}${event.end_frame !== event.start_frame ? `-${event.end_frame}` : ''}`;
                    if (isFailureEvent) {
                        html += ' <span style="color: #ff6b6b; font-size: 0.75em;">(FAILURE)</span>';
                    }
                    html += `</td>`;
                    html += `<td style="text-align: right; padding: 0.25rem 0.5rem; color: ${textColor};">${event.duration_seconds.toFixed(2)}s</td>`;
                    html += `<td style="text-align: right; padding: 0.25rem 0.5rem; color: ${textColor};">${event.max_error.toFixed(3)}m</td>`;
                    html += `<td style="padding: 0.25rem 0.5rem; color: ${textColor}; font-size: 0.75em;">${event.error_source || 'unknown'}</td>`;
                    html += `</tr>`;
                });
                
                html += '</tbody></table>';
                html += '</div>';
                html += '</div>';
            }
            html += '</div>';
            
            // Recommendations
            if (summary.recommendations && summary.recommendations.length > 0) {
                html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Recommendations</h3>';
                html += '<ul style="margin: 0; padding-left: 1.5rem; color: #e0e0e0;">';
                summary.recommendations.forEach(rec => {
                    html += `<li style="margin-bottom: 0.5rem;">${rec}</li>`;
                });
                html += '</ul></div>';
            }
            
            html += '</div>';
            summaryContent.innerHTML = html;
            this.bindPerceptionQuestionsRunner();
            
        } catch (error) {
            console.error('Error loading summary:', error);
            summaryContent.innerHTML = `<p style="color: #ff6b6b; text-align: center; padding: 2rem;">Error loading summary: ${error.message}</p>`;
        }
    }

    bindPerceptionQuestionsRunner() {
        const runBtn = document.getElementById('run-perception-questions-btn');
        if (!runBtn) return;
        runBtn.onclick = () => this.runPerceptionQuestionsFromSummary();
    }

    async runPerceptionQuestionsFromSummary() {
        if (!this.currentRecording) return;
        const runBtn = document.getElementById('run-perception-questions-btn');
        const statusEl = document.getElementById('run-perception-questions-status');
        const parsedEl = document.getElementById('run-perception-questions-parsed');
        const outputEl = document.getElementById('run-perception-questions-output');
        if (!runBtn || !statusEl || !parsedEl || !outputEl) return;

        runBtn.disabled = true;
        runBtn.style.opacity = '0.7';
        runBtn.style.cursor = 'not-allowed';
        statusEl.textContent = 'Running analyzer...';
        statusEl.style.color = '#ffa500';
        parsedEl.innerHTML = '';
        outputEl.style.display = 'none';
        outputEl.textContent = '';

        try {
            const response = await fetch(
                `/api/recording/${this.currentRecording}/run-perception-questions`,
                { method: 'POST' }
            );
            const data = await response.json();
            if (!response.ok || data.error) {
                throw new Error(data.error || `HTTP ${response.status}`);
            }

            const questions = data.questions || {};
            const ordered = ['q1', 'q2', 'q3', 'q4', 'q5', 'q6', 'q7', 'q8'];
            const items = ordered
                .filter((q) => questions[q] !== undefined)
                .map((q) => `${q.toUpperCase()}: ${this.escapeHtml(questions[q])}`);
            parsedEl.innerHTML = items.length > 0
                ? `<strong>Parsed Results:</strong> ${items.join(' | ')}`
                : '<strong>Parsed Results:</strong> unavailable';

            outputEl.textContent = data.output || '(no output)';
            outputEl.style.display = 'block';
            statusEl.textContent = `Completed (exit code ${data.return_code})`;
            statusEl.style.color = data.ok ? '#4caf50' : '#ff6b6b';
        } catch (error) {
            statusEl.textContent = `Failed: ${error.message}`;
            statusEl.style.color = '#ff6b6b';
        } finally {
            runBtn.disabled = false;
            runBtn.style.opacity = '1';
            runBtn.style.cursor = 'pointer';
        }
    }
    
    async loadCompare() {
        const compareContent = document.getElementById('compare-content');
        if (!compareContent) return;
        const recordings = this.availableRecordings || [];
        if (!recordings.length) {
            compareContent.innerHTML = '<p style="color: #888; text-align: center; padding: 2rem;">No recordings available.</p>';
            return;
        }
        const baseline = this.currentRecording || recordings[0].filename;
        const top5 = recordings.slice(0, 5).map((r) => r.filename);

        // Determine pinned comparison recording (default: the one after baseline in the sorted list)
        const allFilenames = recordings.map((r) => r.filename);
        const baselineIdx = allFilenames.indexOf(baseline);
        const defaultPinned = allFilenames[baselineIdx + 1] || allFilenames[baselineIdx - 1] || null;
        // Use saved pin only if the recording still exists; otherwise fall back to default
        const pinnedExists = this.comparePinnedRecording && allFilenames.includes(this.comparePinnedRecording);
        const pinned = pinnedExists ? this.comparePinnedRecording : defaultPinned;

        const shortName = (s) => String(s || '').replace(/^recording_/, '');
        const formatHeaderName = (name) => {
            const n = shortName(name);
            const m = n.match(/^(\d{8})_(\d{6})(?:\.|$)/);
            if (m) {
                const y = m[1].slice(0, 4), mo = m[1].slice(4, 6), d = m[1].slice(6, 8);
                const h = m[2].slice(0, 2), mi = m[2].slice(2, 4), sec = m[2].slice(4, 6);
                return `${y}-${mo}-${d}<br/><span class="compare-rec-time">${h}:${mi}:${sec}</span>`;
            }
            return this.escapeHtml(n.length > 12 ? n.slice(0, 10) + '…' : n);
        };

        compareContent.innerHTML = '<p style="color: #888; text-align: center; padding: 2rem;">Loading compare data...</p>';
        try {
            const analyzeToFailure = document.getElementById('analyze-to-failure')?.checked || false;
            const apiBase = (typeof window !== 'undefined' && window.PHILVIZ_API_BASE) || '';

            // Fire top-5 and 1v1 fetches in parallel
            const top5Params = new URLSearchParams({
                recordings: top5.join(','),
                baseline,
                analyze_to_failure: analyzeToFailure ? 'true' : 'false',
            });
            const top5Fetch = fetch(`${apiBase}/compare?${top5Params.toString()}`);

            let oneVsOneFetch = null;
            if (pinned && pinned !== baseline) {
                const ovoParams = new URLSearchParams({
                    recordings: [baseline, pinned].join(','),
                    baseline,
                    analyze_to_failure: analyzeToFailure ? 'true' : 'false',
                });
                oneVsOneFetch = fetch(`${apiBase}/compare?${ovoParams.toString()}`);
            }

            const [top5Resp, ovoResp] = await Promise.all([top5Fetch, oneVsOneFetch || Promise.resolve(null)]);

            if (!top5Resp.ok) throw new Error(`HTTP ${top5Resp.status}: ${top5Resp.statusText}`);
            const data = await top5Resp.json();
            if (data.error) throw new Error(data.error);

            let ovoData = null;
            if (ovoResp && ovoResp.ok) {
                ovoData = await ovoResp.json();
                if (ovoData.error) ovoData = null;
            }

            const rows = Array.isArray(data.rows) ? data.rows : [];
            const baselineName = data.baseline || baseline;

            const fmt = (v) => Number.isFinite(Number(v)) ? Number(v).toFixed(2) : '-';
            const fmtInt = (v) => (v != null && Number.isFinite(Number(v))) ? String(Math.round(Number(v))) : '-';
            const fmtDelta = (v) => {
                if (!Number.isFinite(Number(v))) return '-';
                const n = Number(v);
                return n >= 0 ? `+${n.toFixed(2)}` : n.toFixed(2);
            };
            const fmtDeltaInt = (v) => {
                if (v == null || !Number.isFinite(Number(v))) return '-';
                const n = Math.round(Number(v));
                return n >= 0 ? `+${n}` : String(n);
            };

            // Shared metric groups definition
            const groups = [
                ['Summary', [
                    ['Overall Score', 'overall_score', 'raw', true],
                    ['Gate', 'gate_pass', 'gate', true],
                ]],
                ['Safety', [
                    ['Out-of-Lane Events', 'safety_out_of_lane_events', 'deltaInt', false],
                    ['Out-of-Lane Time (s)', 'safety_out_of_lane_time', 'delta', false],
                    ['First Centerline Cross (frame)', 'centerline_cross_start_frame', 'frameOrDelta', false],
                    ['First Outer Lane Cross (frame)', 'road_departure_start_frame', 'frameOrDelta', false],
                ]],
                ['Perception', [
                    ['Stale Hard %', 'stale_hard_rate', 'delta', false],
                ]],
                ['Trajectory', [
                    ['Authority Gap (lane RMSE)', 'authority_gap_mean', 'delta', false],
                    ['Sig Delay (frames)', 'signal_delay_frames', 'deltaInt', false],
                ]],
                ['Path Tracking', [
                    ['Lane Centering RMSE (m)', 'lateral_error_rmse', 'delta', false],
                ]],
                ['Control', [
                    ['Transfer Ratio', 'transfer_ratio_mean', 'delta', false],
                    ['HZ Frames', 'heading_zero_frames', 'deltaInt', false],
                    ['Rate Lim Frames', 'rate_limit_active_frames', 'deltaInt', false],
                ]],
                ['Longitudinal', [
                    ['Speed Error RMSE (m/s)', 'speed_error_rmse', 'delta', false],
                    ['Accel P95 (g)', 'accel_p95_g', 'delta', false],
                    ['Jerk P95 (g/s)', 'jerk_p95_gps', 'delta', false],
                    ['Speed@Entry (m/s)', 'speed_at_curve_entry_mps', 'delta', false],
                    ['v_max@Entry (m/s)', 'v_max_feasible_at_entry', 'delta', false],
                    ['Decel Lead (frames)', 'decel_lead_time_frames', 'deltaInt', false],
                ]],
                ['MPC', [
                    ['MPC Active Rate', 'mpc_active_rate', 'delta', false],
                    ['Feasibility Rate', 'mpc_feasibility_rate', 'delta', false],
                    ['Solve P95 (ms)', 'mpc_solve_p95_ms', 'delta', false],
                    ['Fallback Rate', 'mpc_fallback_rate', 'delta', false],
                ]],
                ['Meta', [
                    ['Replay', 'replay_type', 'provenance', false],
                    ['Version', 'software_version', 'provenance', false],
                ]],
            ];

            const getVal = (row, key, isBaseline) => {
                if (key === 'replay_type' || key === 'software_version') {
                    return (row.recording_provenance || {})[key] || 'unknown';
                }
                if (key === 'gate_pass') return row.gate_pass;
                if (key === 'centerline_cross_start_frame' || key === 'road_departure_start_frame') {
                    if (isBaseline) return row[key];
                    return (row.delta_vs_baseline || {})[key];
                }
                const raw = row[key];
                if (isBaseline) return raw;
                return (row.delta_vs_baseline || {})[key];
            };
            const formatVal = (val, fmtType, isBaseline) => {
                if (fmtType === 'gate') return val ? 'PASS' : 'FAIL';
                if (fmtType === 'provenance') return this.escapeHtml(String(val || 'unknown'));
                if (fmtType === 'frameOrDelta') {
                    if (val == null || !Number.isFinite(Number(val))) return '—';
                    return isBaseline ? String(Math.round(Number(val))) : fmtDeltaInt(val);
                }
                if (isBaseline || fmtType === 'raw' || fmtType === 'int') {
                    if (fmtType === 'int' || fmtType === 'deltaInt') return fmtInt(val);
                    return fmt(val);
                }
                if (fmtType === 'delta') return fmtDelta(val);
                if (fmtType === 'deltaInt') return fmtDeltaInt(val);
                return fmt(val);
            };

            // Helper to render a compare table from a rows array
            const renderTable = (tableRows, tablBaselineName) => {
                let t = '<div class="compare-table-wrap"><table class="compare-table">';
                t += '<thead><tr><th class="compare-param-col">Parameter</th>';
                tableRows.forEach((row) => {
                    const formatted = formatHeaderName(row.recording);
                    const isBase = row.recording === tablBaselineName;
                    const tag = isBase ? ' <span class="compare-baseline-tag">(baseline)</span>' : '';
                    t += `<th class="compare-rec-col${isBase ? ' compare-baseline-col' : ''}"><span class="compare-rec-header">${formatted}${tag}</span></th>`;
                });
                t += '</tr></thead><tbody>';
                groups.forEach(([groupLabel, metrics]) => {
                    t += `<tr class="compare-group-row"><td class="compare-param-col compare-group-label" colspan="${tableRows.length + 1}">${this.escapeHtml(groupLabel)}</td></tr>`;
                    metrics.forEach(([display, key, fmtType]) => {
                        t += '<tr>';
                        t += `<td class="compare-param-col compare-metric-label">${this.escapeHtml(display)}</td>`;
                        tableRows.forEach((row) => {
                            const isBase = row.recording === tablBaselineName;
                            const val = getVal(row, key, isBase);
                            const fmtVal = formatVal(val, fmtType, isBase);
                            let color = '';
                            if (key === 'overall_score') {
                                const s = Number(val);
                                color = s >= 80 ? '#4caf50' : (s >= 60 ? '#ffa500' : '#ff6b6b');
                            } else if (key === 'gate_pass') {
                                color = val ? '#4caf50' : '#ff6b6b';
                            }
                            const style = color ? ` style="color:${color}"` : '';
                            t += `<td class="compare-rec-col compare-cell"${style}>${fmtVal}</td>`;
                        });
                        t += '</tr>';
                    });
                });
                t += '</tbody></table></div>';
                return t;
            };

            // ── Build HTML ──────────────────────────────────────────────────
            let html = '<div style="padding: 1rem;">';

            // Section 1: Top 5
            html += '<h3 style="margin-top:0; color:#4a90e2;">Compare — Top 5</h3>';
            html += `<div style="margin-bottom:0.6rem; color:#9fb3c8;">Baseline: <strong>${this.escapeHtml(shortName(baselineName))}</strong> · Top 5 recordings · <em>All Δ values are vs the baseline (highlighted column)</em></div>`;
            html += renderTable(rows, baselineName);

            // Section 2: 1-vs-1 pinned comparison
            html += '<div style="margin-top: 2rem;">';
            html += '<h3 style="margin-top:0; color:#4a90e2;">Compare — Current vs. Pinned</h3>';
            html += '<div style="display:flex; align-items:center; gap:0.5rem; margin-bottom:0.6rem; flex-wrap:wrap;">';
            html += '<span style="color:#9fb3c8;">Compare to:</span>';
            // Dropdown populated with all recordings except baseline
            html += '<select id="compare-pinned-select" class="recording-select" style="max-width:260px;">';
            allFilenames.forEach((fn) => {
                if (fn === baseline) return; // skip self
                const sel = fn === pinned ? ' selected' : '';
                html += `<option value="${this.escapeHtml(fn)}"${sel}>${this.escapeHtml(shortName(fn))}</option>`;
            });
            html += '</select>';
            // "vs. Previous" shortcut button
            if (defaultPinned && defaultPinned !== baseline) {
                html += `<button id="compare-use-previous-btn" class="btn-small" style="padding:0.2rem 0.6rem; font-size:0.82rem; background:#1e3a5f; border:1px solid #2e5a8f; color:#9fb3c8; border-radius:4px; cursor:pointer;">vs. Previous</button>`;
            }
            html += '</div>';

            if (ovoData && Array.isArray(ovoData.rows) && ovoData.rows.length >= 2) {
                html += `<div style="margin-bottom:0.5rem; color:#9fb3c8; font-size:0.85rem;">Pinned: <strong>${this.escapeHtml(shortName(pinned))}</strong> · <em>All Δ values are vs baseline</em></div>`;
                html += renderTable(ovoData.rows, ovoData.baseline || baselineName);
            } else if (!pinned || pinned === baseline) {
                html += '<p style="color:#888;">Only one recording available — nothing to compare against.</p>';
            } else {
                html += '<p style="color:#888;">No data for pinned recording.</p>';
            }
            html += '</div>';

            html += '</div>';
            compareContent.innerHTML = html;

            // Wire up pinned-recording dropdown
            const pinnedSelect = document.getElementById('compare-pinned-select');
            if (pinnedSelect) {
                pinnedSelect.addEventListener('change', () => {
                    this.comparePinnedRecording = pinnedSelect.value;
                    localStorage.setItem('philviz_pinned_compare_recording', this.comparePinnedRecording);
                    this.loadCompare();
                });
            }
            // "vs. Previous" button
            const prevBtn = document.getElementById('compare-use-previous-btn');
            if (prevBtn && defaultPinned) {
                prevBtn.addEventListener('click', () => {
                    this.comparePinnedRecording = defaultPinned;
                    localStorage.setItem('philviz_pinned_compare_recording', this.comparePinnedRecording);
                    this.loadCompare();
                });
            }

        } catch (error) {
            compareContent.innerHTML = `<p style="color: #ff6b6b; text-align: center; padding: 2rem;">Compare load failed: ${this.escapeHtml(error.message)}</p>`;
        }
    }

    async loadGates() {
        const gatesContent = document.getElementById('gates-content');
        if (!gatesContent) return;
        gatesContent.innerHTML = '<p style="color: #888; text-align: center; padding: 2rem;">Loading gate bundles...</p>';
        try {
            const bundles = await this.dataLoader.loadGateBundles();
            if (!Array.isArray(bundles) || bundles.length === 0) {
                gatesContent.innerHTML = '<p style="color: #888; text-align: center; padding: 2rem;">No gate bundles found.</p>';
                return;
            }

            const selected = this.selectedGateBundleId && bundles.some((b) => b.bundle_id === this.selectedGateBundleId)
                ? this.selectedGateBundleId
                : bundles[0].bundle_id;
            this.selectedGateBundleId = selected;
            const bundle = await this.dataLoader.loadGateBundle(selected);
            const report = bundle?.gate_report || {};
            const decision = bundle?.decision || {};
            const triagePackets = Array.isArray(bundle?.triage_packets) ? bundle.triage_packets : [];

            const options = bundles
                .map((b) => {
                    const label = this.escapeHtml(
                        `${b.bundle_id}${b.pass_fail === true ? ' (PASS)' : b.pass_fail === false ? ' (FAIL)' : ''}`
                    );
                    const selectedAttr = b.bundle_id === selected ? ' selected' : '';
                    return `<option value="${this.escapeHtml(b.bundle_id)}"${selectedAttr}>${label}</option>`;
                })
                .join('');

            let html = '<div style="padding: 1rem;">';
            html += '<h3 style="margin-top:0; color:#4a90e2;">Gate Bundles</h3>';
            html += '<div style="margin-bottom: 1rem; display: flex; gap: 0.5rem; align-items: center;">';
            html += '<label for="gate-bundle-select" style="color:#9fb3c8;">Bundle:</label>';
            html += `<select id="gate-bundle-select" class="recording-select">${options}</select>`;
            html += '</div>';
            html += '<div style="background:#2a2a2a; border-radius:8px; padding:0.9rem; margin-bottom:0.9rem;">';
            html += `<div><strong>Decision:</strong> <span style="color:${decision.pass_fail ? '#4caf50' : '#ff6b6b'}">${this.escapeHtml(decision.decision || 'unknown')}</span></div>`;
            html += `<div><strong>Pass/Fail:</strong> ${this.escapeHtml(String(report.pass_fail))}</div>`;
            html += `<div><strong>Recordings:</strong> ${Array.isArray(report.recording_ids) ? report.recording_ids.length : 0}</div>`;
            html += `<div><strong>Generated:</strong> ${this.escapeHtml(report.generated_at_utc || decision.generated_at_utc || '-')}</div>`;
            html += '</div>';

            const checks = report?.regression_budget?.checks || {};
            html += '<h4 style="color:#9bdcff; margin: 0.75rem 0 0.5rem;">Gate Checks</h4>';
            html += '<table class="data-table">';
            Object.entries(checks).forEach(([k, v]) => {
                const color = v === true ? '#4caf50' : v === false ? '#ff6b6b' : '#bdbdbd';
                html += `<tr><td>${this.escapeHtml(k)}</td><td style="color:${color}; text-align:right;">${this.escapeHtml(String(v))}</td></tr>`;
            });
            if (Object.keys(checks).length === 0) {
                html += '<tr><td colspan="2" style="text-align:center; color:#888;">No checks found in bundle.</td></tr>';
            }
            html += '</table>';

            // ── Scoring Regression Deltas ──────────────────────────────────
            const regressionDeltas = report?.regression_deltas || bundle?.scoring_regression?.tracks || null;
            if (regressionDeltas && Object.keys(regressionDeltas).length > 0) {
                html += '<h4 style="color:#9bdcff; margin: 0.9rem 0 0.5rem;">Scoring Regression</h4>';
                html += '<div style="overflow-x: auto;">';
                html += '<table class="data-table">';
                html += '<thead><tr><th>Track</th><th>Score</th><th style="width:60px;">&#916;</th><th>Traj</th><th style="width:60px;">&#916;</th><th>Adj RMSE</th><th style="width:60px;">&#916;</th><th>Status</th></tr></thead><tbody>';
                const statusColor = (s) => s === 'green' ? '#4caf50' : s === 'yellow' ? '#ffc107' : s === 'red' ? '#ff6b6b' : '#bdbdbd';
                const fmtDelta = (v) => v == null ? '-' : (v >= 0 ? '+' : '') + v.toFixed(2);
                Object.entries(regressionDeltas).forEach(([track, data]) => {
                    const d = data.deltas || {};
                    const worst = data.worst_status || 'info';
                    html += '<tr>';
                    html += `<td>${this.escapeHtml(track)}</td>`;
                    html += `<td>${data.overall_score != null ? data.overall_score.toFixed(1) : '-'}</td>`;
                    html += `<td style="color:${statusColor(data.statuses?.overall_score || 'info')}">${fmtDelta(d.overall_score)}</td>`;
                    html += `<td>${data.trajectory_score != null ? data.trajectory_score.toFixed(1) : '-'}</td>`;
                    html += `<td style="color:${statusColor(data.statuses?.lateral_error_adj_rmse || 'info')}">${fmtDelta(d.lateral_error_adj_rmse)}</td>`;
                    html += `<td>${data.lateral_error_adj_rmse != null ? data.lateral_error_adj_rmse.toFixed(3) : '-'}</td>`;
                    html += `<td style="color:${statusColor(data.statuses?.lateral_error_adj_rmse || 'info')}">${fmtDelta(d.lateral_error_adj_rmse)}</td>`;
                    html += `<td style="color:${statusColor(worst)}; font-weight:bold;">${this.escapeHtml(worst.toUpperCase())}</td>`;
                    html += '</tr>';
                });
                html += '</tbody></table>';
                html += '</div>';
                // Show regression report timestamp if available
                const regReport = bundle?.scoring_regression;
                if (regReport?.generated_at_utc) {
                    html += `<div style="color:#666; font-size:0.85em; margin-top:0.3rem;">Regression report: ${this.escapeHtml(regReport.generated_at_utc)}</div>`;
                }
            }

            // ── Score Trend Sparkline ─────────────────────────────────────
            if (bundles.length > 1) {
                const recentBundles = bundles.slice(0, Math.min(10, bundles.length));
                const hasTrend = recentBundles.some(b => b.pass_fail != null);
                if (hasTrend) {
                    html += '<h4 style="color:#9bdcff; margin: 0.9rem 0 0.5rem;">Recent Bundle Trend</h4>';
                    html += '<div style="display:flex; gap:4px; align-items:center; flex-wrap:wrap;">';
                    recentBundles.reverse().forEach((b) => {
                        const color = b.pass_fail === true ? '#4caf50' : b.pass_fail === false ? '#ff6b6b' : '#555';
                        const ts = (b.generated_at_utc || b.bundle_id || '').slice(0, 15);
                        html += `<div title="${this.escapeHtml(b.bundle_id)}" style="width:18px;height:18px;border-radius:3px;background:${color};cursor:default;" data-tooltip="${this.escapeHtml(ts)}"></div>`;
                    });
                    html += '</div>';
                }
            }

            html += '<h4 style="color:#9bdcff; margin: 0.9rem 0 0.5rem;">Triage Packets</h4>';
            if (triagePackets.length === 0) {
                html += '<p style="color:#888;">No triage packets in this bundle.</p>';
            } else {
                html += '<table class="data-table">';
                html += '<thead><tr><th>Recording</th><th>Trigger</th><th>Next Lever</th></tr></thead><tbody>';
                triagePackets.forEach((p) => {
                    const trigger = Array.isArray(p.trigger_reasons) ? p.trigger_reasons.join(', ') : '-';
                    html += '<tr>';
                    html += `<td>${this.escapeHtml(p.recording_id || p.file || '-')}</td>`;
                    html += `<td>${this.escapeHtml(trigger || '-')}</td>`;
                    html += `<td>${this.escapeHtml(p.single_next_lever || '-')}</td>`;
                    html += '</tr>';
                });
                html += '</tbody></table>';
            }

            html += '</div>';
            gatesContent.innerHTML = html;

            const select = document.getElementById('gate-bundle-select');
            if (select) {
                select.addEventListener('change', () => {
                    this.selectedGateBundleId = select.value;
                    this.loadGates();
                });
            }
        } catch (error) {
            gatesContent.innerHTML = `<p style="color:#ff6b6b; text-align:center; padding: 2rem;">Gate load failed: ${this.escapeHtml(error.message)}</p>`;
        }
    }

    diagnosticsFocusForIssueType(issueType) {
        const t = String(issueType || '').toLowerCase();
        if (t.includes('negative_control_correlation')) {
            return { sectionId: 'diag-section-trajectory', focusId: 'diag-focus-trajectory-attribution' };
        }
        if (
            t.includes('perception')
            || t.includes('lane')
            || t.includes('visibility')
            || t.includes('coeff')
        ) {
            return { sectionId: 'diag-section-trajectory', focusId: 'diag-focus-trajectory-attribution' };
        }
        if (t.includes('trajectory_suppressed_curve_entry')) {
            return { sectionId: 'diag-section-signal-chain', focusId: 'diag-focus-signal-suppression' };
        }
        if (t.includes('speed_exceeded_feasible')) {
            return { sectionId: 'diag-section-speed-curvature', focusId: 'diag-section-speed-curvature' };
        }
        if (t.includes('centerline_cross')) {
            return { sectionId: 'diag-section-control', focusId: 'diag-focus-control-feasibility' };
        }
        if (
            t.includes('control')
            || t.includes('steering')
            || t.includes('limiter')
            || t.includes('sign_mismatch')
        ) {
            return { sectionId: 'diag-section-control', focusId: 'diag-focus-control-limiter' };
        }
        if (
            t.includes('out_of_lane')
            || t.includes('emergency')
            || t.includes('heading_jump')
            || t.includes('failure')
            || t.includes('high_lateral_error')
        ) {
            return { sectionId: 'diag-section-control', focusId: 'diag-focus-control-hotspots' };
        }
        return { sectionId: 'diag-section-summary', focusId: 'diag-section-summary' };
    }

    openDiagnosticsForIssue(issueId, issueType, frame, startFrame, endFrame) {
        const safeFrame = Number.isFinite(Number(frame)) ? Number(frame) : 0;
        const safeStart = Number.isFinite(Number(startFrame)) ? Number(startFrame) : safeFrame;
        const safeEnd = Number.isFinite(Number(endFrame)) ? Number(endFrame) : safeFrame;
        const target = this.diagnosticsFocusForIssueType(issueType);
        this.pendingDiagnosticsFocus = {
            issueId: String(issueId || ''),
            issueType: String(issueType || ''),
            frame: safeFrame,
            startFrame: safeStart,
            endFrame: safeEnd,
            sectionId: target.sectionId,
            focusId: target.focusId,
        };
        this.switchTab('diagnostics');
        this.jumpToFrame(safeFrame);
    }

    async loadIssues() {
        if (!this.currentRecording) return;
        
        const issuesContent = document.getElementById('issues-content');
        if (!issuesContent) return;
        
        // Check if "Analyze to Failure" checkbox is checked
        const analyzeToFailure = document.getElementById('analyze-to-failure')?.checked || false;
        
        issuesContent.innerHTML = '<p style="color: #888; text-align: center; padding: 2rem;">Loading issues...</p>';
        
        try {
            const url = `/api/recording/${this.currentRecording}/issues${analyzeToFailure ? '?analyze_to_failure=true' : ''}`;
            const response = await fetch(url);
            
            if (!response.ok) {
                throw new Error(`HTTP ${response.status}: ${response.statusText}`);
            }
            
            const issuesData = await response.json();
            
            if (issuesData.error) {
                issuesContent.innerHTML = `<p style="color: #ff6b6b; text-align: center; padding: 2rem;">Error: ${issuesData.error}</p>`;
                return;
            }
            
            // Build issues HTML
            let html = '<div style="padding: 1rem;">';
            
            // Summary
            if (issuesData.summary) {
                const summary = issuesData.summary;
                const lowCount = Number(summary?.by_severity?.low || 0);
                const totalCount = Number(summary?.total_issues || 0);
                const actionableCount = Math.max(0, totalCount - lowCount);
                html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Issues Summary</h3>';
                html += `<div style="color: #e0e0e0; margin-bottom: 0.5rem;">Total Issues: <strong style="color: ${summary.total_issues > 0 ? '#ff6b6b' : '#4caf50'}">${summary.total_issues}</strong></div>`;
                html += `<div style="color: #9fb3c8; margin-bottom: 0.25rem; font-size: 0.9rem;">Actionable by default (critical/high/medium): <strong>${actionableCount}</strong></div>`;
                
                if (summary.by_severity) {
                    html += '<div style="margin-top: 0.5rem; font-size: 0.9rem;">';
                    html += `<span style="color: #ff6b6b;">Critical: ${summary.by_severity.critical || 0}</span> | `;
                    html += `<span style="color: #ffa500;">High: ${summary.by_severity.high || 0}</span> | `;
                    html += `<span style="color: #ffa500;">Medium: ${summary.by_severity.medium || 0}</span> | `;
                    html += `<span style="color: #888;">Low: ${summary.by_severity.low || 0}</span>`;
                    html += '</div>';
                }
                
                if (summary.by_type && Object.keys(summary.by_type).length > 0) {
                    html += '<div style="margin-top: 0.5rem; font-size: 0.9rem; color: #888;">By Type: ';
                    const typeList = Object.entries(summary.by_type).map(([type, count]) => `${type}: ${count}`).join(', ');
                    html += typeList;
                    html += '</div>';
                }
                if (summary.road_departure_start_frame !== null && summary.road_departure_start_frame !== undefined) {
                    html += `<div style="margin-top: 0.5rem; font-size: 0.9rem; color: #ffb74d;">Road departure starts: frame <strong>${summary.road_departure_start_frame}</strong></div>`;
                }
                if (summary.centerline_cross_start_frame !== null && summary.centerline_cross_start_frame !== undefined) {
                    html += `<div style="margin-top: 0.25rem; font-size: 0.9rem; color: #ef5350;">Centerline crossed: frame <strong>${summary.centerline_cross_start_frame}</strong></div>`;
                }
                
                html += '</div>';
            }

            // Filters and visibility controls (show before timeline for discoverability)
            html += '<div style="margin-bottom: 1rem; display: flex; gap: 0.5rem; flex-wrap: wrap;">';
            html += '<button class="issue-filter-btn active" data-filter="all" style="padding: 0.5rem 1rem; background: #4a90e2; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.9rem;">All</button>';
            html += '<button class="issue-filter-btn" data-filter="extreme_coefficients" style="padding: 0.5rem 1rem; background: #555; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.9rem;">Extreme Coefficients</button>';
            html += '<button class="issue-filter-btn" data-filter="perception_instability" style="padding: 0.5rem 1rem; background: #555; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.9rem;">Perception Instability</button>';
            html += '<button class="issue-filter-btn" data-filter="right_lane_low_visibility" style="padding: 0.5rem 1rem; background: #555; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.9rem;">Right Lane Low Visibility</button>';
            html += '<button class="issue-filter-btn" data-filter="right_lane_edge_contact" style="padding: 0.5rem 1rem; background: #555; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.9rem;">Right Lane Edge Contact</button>';
            html += '<button class="issue-filter-btn" data-filter="high_lateral_error" style="padding: 0.5rem 1rem; background: #555; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.9rem;">High Lateral Error</button>';
            html += '<button class="issue-filter-btn" data-filter="negative_control_correlation" style="padding: 0.5rem 1rem; background: #555; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.9rem;">Negative Correlation</button>';
            html += '<button class="issue-filter-btn" data-filter="perception_failure" style="padding: 0.5rem 1rem; background: #555; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.9rem;">Perception Failure</button>';
            html += '<button class="issue-filter-btn" data-filter="straight_sign_mismatch" style="padding: 0.5rem 1rem; background: #555; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.9rem;">Straight Sign Mismatch</button>';
            html += '<button class="issue-filter-btn" data-filter="centerline_cross" style="padding: 0.5rem 1rem; background: #555; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.9rem;">Centerline Cross</button>';
            html += '<button class="issue-filter-btn" data-filter="out_of_lane" style="padding: 0.5rem 1rem; background: #555; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.9rem;">Out of Lane</button>';
            html += '<button class="issue-filter-btn" data-filter="emergency_stop" style="padding: 0.5rem 1rem; background: #555; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.9rem;">Emergency Stop</button>';
            html += '<button class="issue-filter-btn" data-filter="heading_jump" style="padding: 0.5rem 1rem; background: #555; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.9rem;">Heading Jump</button>';
            html += '</div>';
            html += '<div style="margin-bottom: 0.75rem; display: flex; align-items: center; gap: 0.5rem; color: #9fb3c8; font-size: 0.9rem;">';
            html += `<label style="display:flex; align-items:center; gap:0.4rem; cursor:pointer;"><input type="checkbox" id="toggle-show-informational-issues" ${this.showInformationalIssues ? 'checked' : ''}> Show informational/low-severity issues</label>`;
            html += '</div>';

            // Causal timeline (respect informational visibility toggle)
            const timelineEvents = Array.isArray(issuesData.causal_timeline)
                ? issuesData.causal_timeline.filter((event) =>
                    this.showInformationalIssues || String(event?.severity || '').toLowerCase() !== 'low'
                )
                : [];
            if (timelineEvents.length > 0) {
                const phaseColor = {
                    perception: '#4fc3f7',
                    trajectory: '#ba68c8',
                    control: '#ffb74d',
                    downstream: '#ef5350',
                };
                const phaseIcon = {
                    perception: '👁️',
                    trajectory: '🛣️',
                    control: '🎛️',
                    downstream: '🚨',
                };
                html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
                html += '<h3 style="margin-top: 0; color: #4a90e2;">Causal Event Timeline</h3>';
                html += '<div style="display: flex; flex-direction: column; gap: 0.5rem;">';
                timelineEvents.forEach((event, idx) => {
                    const p = event.phase || 'downstream';
                    const color = phaseColor[p] || '#888';
                    const icon = phaseIcon[p] || '⚠️';
                    const frame = Number(event.frame || 0);
                    const endFrame = Number(event.end_frame ?? frame);
                    const duration = Number(event.duration ?? (endFrame - frame + 1));
                    const spanText = Number.isFinite(endFrame) && endFrame > frame
                        ? ` (${frame}-${endFrame}, ${duration} frames)`
                        : '';
                    const issueType = String(event.type || 'unknown');
                    const issueId = String(event.issue_id || `${issueType}:${frame}:${idx}`);
                    const issueIdJs = issueId.replaceAll('\\', '\\\\').replaceAll("'", "\\'");
                    const issueTypeJs = issueType.replaceAll('\\', '\\\\').replaceAll("'", "\\'");
                    html += `<div class="timeline-event-item" data-issue-id="${this.escapeHtml(issueId)}" data-issue-type="${this.escapeHtml(issueType)}" data-issue-severity="${this.escapeHtml(String(event.severity || 'unknown'))}" style="display: flex; gap: 0.6rem; align-items: center; background: #1f1f1f; border-left: 3px solid ${color}; padding: 0.5rem 0.7rem; border-radius: 4px;">`;
                    html += `<div style="color: ${color}; min-width: 84px; font-size: 0.82rem; font-weight: bold;">${icon} ${this.escapeHtml(p)}</div>`;
                    html += `<div style="color: #cfd8dc; font-size: 0.82rem; min-width: 72px;">F${frame}</div>`;
                    html += `<div style="color: #e0e0e0; font-size: 0.86rem; flex: 1;">${this.escapeHtml(event.type || 'event')}: ${this.escapeHtml(event.description || '')}${this.escapeHtml(spanText)}</div>`;
                    html += `<button style="padding: 0.2rem 0.6rem; background: #4a90e2; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.8rem;" onclick="window.visualizer.jumpToFrame(${frame})">Jump</button>`;
                    html += `<button style="padding: 0.2rem 0.6rem; background: #7b61ff; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.8rem;" onclick="window.visualizer.openDiagnosticsForIssue('${issueIdJs}', '${issueTypeJs}', ${frame}, ${frame}, ${Number.isFinite(endFrame) ? endFrame : frame})">Why?</button>`;
                    html += `</div>`;
                });
                html += '</div>';
                html += '</div>';
            }

            if (timelineEvents.length === 0) {
                html += '<div style="background: #2a2a2a; padding: 2rem; border-radius: 8px; text-align: center; color: #4caf50;">';
                html += '<div style="font-size: 2rem; margin-bottom: 0.5rem;">✓</div>';
                html += '<div style="font-size: 1.1rem; font-weight: bold; margin-bottom: 0.25rem;">No Issues Detected</div>';
                html += '<div style="color: #888; font-size: 0.9rem;">Recording appears to be clean!</div>';
                html += '</div>';
            }
            
            html += '</div>';
            issuesContent.innerHTML = html;
            
            // Setup filter buttons
            const filterButtons = issuesContent.querySelectorAll('.issue-filter-btn');
            const timelineItems = issuesContent.querySelectorAll('.timeline-event-item');
            const informationalToggle = issuesContent.querySelector('#toggle-show-informational-issues');
            let activeFilter = 'all';

            const applyIssueVisibility = () => {
                const showInformational = Boolean(this.showInformationalIssues);
                timelineItems.forEach(item => {
                    const typeMatch = activeFilter === 'all' || item.dataset.issueType === activeFilter;
                    const sev = String(item.dataset.issueSeverity || '').toLowerCase();
                    const isInformational = sev === 'low';
                    const severityMatch = showInformational || !isInformational;
                    item.style.display = (typeMatch && severityMatch) ? 'flex' : 'none';
                });
            };

            filterButtons.forEach(btn => {
                btn.addEventListener('click', (e) => {
                    e.stopPropagation();
                    activeFilter = btn.dataset.filter;
                    
                    // Update button states
                    filterButtons.forEach(b => {
                        if (b === btn) {
                            b.classList.add('active');
                            b.style.background = '#4a90e2';
                        } else {
                            b.classList.remove('active');
                            b.style.background = '#555';
                        }
                    });
                    
                    applyIssueVisibility();
                });
            });
            if (informationalToggle) {
                informationalToggle.addEventListener('change', () => {
                    this.showInformationalIssues = Boolean(informationalToggle.checked);
                    applyIssueVisibility();
                });
            }
            applyIssueVisibility();
            
        } catch (error) {
            console.error('Error loading issues:', error);
            issuesContent.innerHTML = `<p style="color: #ff6b6b; text-align: center; padding: 2rem;">Error loading issues: ${error.message}</p>`;
        }
    }
    
    async loadDiagnostics() {
        if (!this.currentRecording) return;
        
        const diagnosticsContent = document.getElementById('diagnostics-content');
        if (!diagnosticsContent) return;
        
        // Check if "Analyze to Failure" checkbox is checked
        const analyzeToFailure = document.getElementById('analyze-to-failure')?.checked || false;
        const entryStartDistance = parseFloat(document.getElementById('diag-entry-start-distance')?.value || `${this.curveEntryStartDistanceM}`);
        const entryWindowDistance = parseFloat(document.getElementById('diag-entry-window-distance')?.value || `${this.curveEntryWindowDistanceM}`);
        
        diagnosticsContent.innerHTML = '<p style="color: #888; text-align: center; padding: 2rem;">Loading diagnostics...</p>';
        
        try {
            const params = new URLSearchParams();
            if (analyzeToFailure) {
                params.set('analyze_to_failure', 'true');
            }
            if (Number.isFinite(entryStartDistance)) {
                this.curveEntryStartDistanceM = entryStartDistance;
                params.set('curve_entry_start_distance_m', String(entryStartDistance));
            }
            if (Number.isFinite(entryWindowDistance)) {
                this.curveEntryWindowDistanceM = entryWindowDistance;
                params.set('curve_entry_window_distance_m', String(entryWindowDistance));
            }
            const url = `/api/recording/${this.currentRecording}/diagnostics?${params.toString()}`;
            const response = await fetch(url);
            if (!response.ok) {
                throw new Error(`HTTP ${response.status}: ${response.statusText}`);
            }
            
            const diagnostics = await response.json();

            // Fetch summary layer scores to cross-reference (non-blocking, best-effort)
            let summaryScores = null;
            let summaryPayload = null;
            try {
                const sr = await fetch(`/api/recording/${this.currentRecording}/summary`);
                if (sr.ok) {
                    summaryPayload = await sr.json();
                    summaryScores = summaryPayload.layer_scores;
                }
            } catch (_) {}

            if (diagnostics.error) {
                diagnosticsContent.innerHTML = `<p style="color: #ff6b6b; text-align: center; padding: 2rem;">Error: ${diagnostics.error}</p>`;
                return;
            }
            
            const fmtOpt = (value, digits = 3) => (value === null || value === undefined
                ? '-'
                : value.toFixed(digits));
            const diagnosticsFocus = this.pendingDiagnosticsFocus;
            const focusChip = (focusId) => {
                if (!diagnosticsFocus || diagnosticsFocus.focusId !== focusId) return '';
                const label = diagnosticsFocus.issueType
                    ? diagnosticsFocus.issueType.replaceAll('_', ' ')
                    : 'selected issue';
                return ` <span style="display:inline-block; margin-left:0.45rem; padding:0.08rem 0.42rem; border-radius:999px; background:#7b61ff; color:#fff; font-size:0.73rem; font-weight:600;">Focused by issue: ${this.escapeHtml(label)}</span>`;
            };
            
            // Build diagnostics HTML
            let html = '<div style="padding: 1rem;">';

            // Summary layer-score cross-reference bar
            if (summaryScores) {
                const fmtScore = (key) => {
                    const v = summaryScores[key];
                    return (v !== null && v !== undefined) ? Number(v).toFixed(1) : '–';
                };
                html += `<div style="background:#1e2a1e; border:1px solid #2e4a2e; border-radius:4px;
                             padding:0.4rem 0.7rem; margin-bottom:0.8rem; font-size:0.8rem; color:#aaa;">
                    Summary layer scores →
                    Perception: <b style="color:#e0e0e0;">${fmtScore('Perception')}</b>
                    &nbsp;Trajectory: <b style="color:#e0e0e0;">${fmtScore('Trajectory')}</b>
                    &nbsp;Control: <b style="color:#e0e0e0;">${fmtScore('Control')}</b>
                    <span style="color:#666; margin-left:0.5em;">(different formula — see Summary tab for details)</span>
                </div>`;
            }

            if (diagnosticsFocus) {
                const focusLabel = diagnosticsFocus.issueType
                    ? diagnosticsFocus.issueType.replaceAll('_', ' ')
                    : 'selected event';
                html += '<div style="background:#1f2430; border:1px solid #3b4252; border-left:4px solid #7b61ff; padding:0.7rem 0.85rem; border-radius:6px; margin-bottom:0.9rem;">';
                html += `<div style="color:#d2a8ff; font-weight:bold;">Diagnostics Focus</div>`;
                html += `<div style="color:#d0d8e2; font-size:0.88rem; margin-top:0.2rem;">Event: ${this.escapeHtml(focusLabel)} | Frames ${diagnosticsFocus.startFrame}-${diagnosticsFocus.endFrame} (jump frame ${diagnosticsFocus.frame})</div>`;
                html += '</div>';
            }
            
            // Diagnosis Summary
            html += '<div style="background: #2a2a2a; padding: 1.5rem; border-radius: 8px; margin-bottom: 1.5rem;">';
            html += '<h2 id="diag-section-summary" style="margin-top: 0; color: #4a90e2;">Diagnosis Summary</h2>';
            
            const primaryIssue = diagnostics.diagnosis?.primary_issue || 'unknown';
            const trajScore = diagnostics.diagnosis?.trajectory_score || 0;
            const ctrlScore = diagnostics.diagnosis?.control_score || 0;
            
            // Determine severity based on actual scores, not just which is lower
            let diagnosisColor = '#4caf50';
            let diagnosisText = 'System appears to be working correctly';
            
            if (primaryIssue === 'trajectory') {
                // Use score to determine severity
                if (trajScore < 70) {
                    diagnosisColor = '#ff6b6b';  // Red for poor
                    diagnosisText = '⚠️ Trajectory planning needs attention';
                } else if (trajScore < 80) {
                    diagnosisColor = '#ffa500';  // Orange for acceptable
                    diagnosisText = '⚠️ Trajectory planning may need improvement';
                } else {
                    diagnosisColor = '#4caf50';
                    diagnosisText = 'System appears to be working correctly';
                }
            } else if (primaryIssue === 'control') {
                // Use score to determine severity
                if (ctrlScore < 70) {
                    diagnosisColor = '#ff6b6b';  // Red for poor
                    diagnosisText = '⚠️ Control system needs tuning';
                } else if (ctrlScore < 80) {
                    diagnosisColor = '#ffa500';  // Orange for acceptable
                    diagnosisText = '⚠️ Control system may need tuning';
                } else {
                    diagnosisColor = '#4caf50';
                    diagnosisText = 'System appears to be working correctly';
                }
            }
            
            html += `<div style="font-size: 1.2rem; font-weight: bold; color: ${diagnosisColor}; margin: 1rem 0;">${diagnosisText}</div>`;
            html += `<div style="color: #a0a0a0; margin-bottom: 1rem;">Trajectory Quality: ${trajScore.toFixed(1)}% | Control Quality: ${ctrlScore.toFixed(1)}%</div>`;
            
            // Recommendations
            if (diagnostics.diagnosis?.recommendations && diagnostics.diagnosis.recommendations.length > 0) {
                html += '<div style="margin-top: 1rem;"><strong style="color: #ffa500;">Recommendations:</strong><ul style="margin: 0.5rem 0; padding-left: 1.5rem; color: #e0e0e0;">';
                diagnostics.diagnosis.recommendations.forEach(rec => {
                    html += `<li style="margin-bottom: 0.5rem;">${rec}</li>`;
                });
                html += '</ul></div>';
            }
            html += '</div>';
            
            // Trajectory Analysis
            if (diagnostics.trajectory_analysis) {
                const traj = diagnostics.trajectory_analysis;
                const trajColor = traj.quality_score >= 80 ? '#4caf50' : traj.quality_score >= 60 ? '#ffa500' : '#ff6b6b';
                
                html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
                html += '<h3 id="diag-section-trajectory" style="margin-top: 0; color: #4a90e2;">Trajectory Quality</h3>';
                html += `<div style="font-size: 1.5rem; font-weight: bold; color: ${trajColor}; margin-bottom: 1rem;">${traj.quality_score.toFixed(1)}%</div>`;
                
                html += '<table style="width: 100%; color: #e0e0e0; margin-bottom: 1rem;">';
                if (traj.reference_point_stats) {
                    html += `<tr><td>Mean Reference X:</td><td style="text-align: right;">${traj.reference_point_stats.mean_abs.toFixed(3)}m</td></tr>`;
                    html += `<tr><td>Max Reference X:</td><td style="text-align: right;">${traj.reference_point_stats.max_abs.toFixed(3)}m</td></tr>`;
                    html += `<tr><td>Mean Change:</td><td style="text-align: right;">${traj.reference_point_stats.mean_change.toFixed(3)}m</td></tr>`;
                }
                if (traj.accuracy_vs_ground_truth && traj.accuracy_vs_ground_truth.rmse !== null) {
                    const accColor = traj.accuracy_vs_ground_truth.rmse < 0.2 ? '#4caf50' : traj.accuracy_vs_ground_truth.rmse < 0.5 ? '#ffa500' : '#ff6b6b';
                    html += `<tr><td>Accuracy vs Ground Truth (RMSE):</td><td style="text-align: right; color: ${accColor};">${traj.accuracy_vs_ground_truth.rmse.toFixed(3)}m</td></tr>`;
                }
                html += '</table>';

                if (traj.perception_trajectory_attribution) {
                    const attr = traj.perception_trajectory_attribution;
                    const label = attr.attribution_label || 'unknown';
                    const labelColor = label.includes('perception-driven')
                        ? '#ffb74d'
                        : (label.includes('trajectory-logic') ? '#ef5350' : '#4caf50');
                    html += '<div id="diag-focus-trajectory-attribution" style="background: #1a1a1a; padding: 0.75rem; border-radius: 4px; border-left: 3px solid #9b59b6; margin-top: 1rem;">';
                    html += `<strong style="color: #d2a8ff;">Perception → Trajectory Attribution</strong>${focusChip('diag-focus-trajectory-attribution')}<br/>`;
                    html += `<div style="margin-top: 0.4rem; color: ${labelColor};"><strong>${this.escapeHtml(label)}</strong></div>`;
                    html += '<table style="width: 100%; color: #e0e0e0; margin-top: 0.5rem;">';
                    html += `<tr><td>Ref vs Perception RMSE:</td><td style="text-align: right;">${fmtOpt(attr.ref_vs_perception_rmse, 3)}m</td></tr>`;
                    html += `<tr><td>Ref vs Perception Bias:</td><td style="text-align: right;">${fmtOpt(attr.ref_vs_perception_bias, 3)}m</td></tr>`;
                    html += `<tr><td>Ref vs Perception Corr:</td><td style="text-align: right;">${fmtOpt(attr.ref_vs_perception_correlation, 3)}</td></tr>`;
                    html += `<tr><td>Best Lag:</td><td style="text-align: right;">${attr.best_lag_frames === null || attr.best_lag_frames === undefined ? '-' : `${attr.best_lag_frames} frames`}</td></tr>`;
                    html += `<tr><td>Lag Correlation:</td><td style="text-align: right;">${fmtOpt(attr.best_lag_correlation, 3)}</td></tr>`;
                    html += `<tr><td>Perception→Ref Gain:</td><td style="text-align: right;">${fmtOpt(attr.gain_perception_to_ref, 3)}</td></tr>`;
                    html += `<tr><td>GT vs Perception RMSE:</td><td style="text-align: right;">${fmtOpt(attr.gt_perception_rmse, 3)}m</td></tr>`;
                    html += `<tr><td>GT vs Trajectory RMSE:</td><td style="text-align: right;">${fmtOpt(attr.gt_ref_rmse, 3)}m</td></tr>`;
                    html += `<tr><td>Stale Perception Rate:</td><td style="text-align: right;">${fmtOpt(attr.stale_perception_rate_pct, 1)}%</td></tr>`;
                    html += '</table></div>';
                }

                if (traj.perception_trajectory_hotspots && traj.perception_trajectory_hotspots.length > 0) {
                    html += '<div id="diag-focus-trajectory-hotspots" style="background: #1a1a1a; padding: 0.75rem; border-radius: 4px; border-left: 3px solid #9b59b6; margin-top: 1rem;">';
                    html += `<strong style="color: #d2a8ff;">Perception → Trajectory Hotspots</strong>${focusChip('diag-focus-trajectory-hotspots')}<br/>`;
                    html += '<div style="color: #888; font-size: 0.85rem; margin-bottom: 0.5rem;">Frames where perception-vs-GT error is highest, side-by-side with trajectory.</div>';
                    html += '<div style="display: flex; flex-direction: column; gap: 0.5rem;">';
                    traj.perception_trajectory_hotspots.forEach((spot) => {
                        html += '<div style="display: flex; justify-content: space-between; align-items: center; padding: 0.5rem; background: #2a2a2a; border-radius: 6px;">';
                        html += '<div style="color: #e0e0e0; font-size: 0.9rem;">';
                        html += `<strong>Frame ${spot.frame}</strong> · t=${spot.time.toFixed(2)}s · ${spot.segment}<br/>`;
                        html += `perc_vs_gt=${fmtOpt(spot.perception_vs_gt, 3)}m · ref_vs_gt=${fmtOpt(spot.ref_vs_gt, 3)}m · ref_vs_perc=${fmtOpt(spot.ref_vs_perception, 3)}m<br/>`;
                        html += `gt_center=${fmtOpt(spot.gt_center_x, 3)} · perc_center=${fmtOpt(spot.perception_center_x, 3)} · ref_x=${fmtOpt(spot.ref_x, 3)} · curv=${fmtOpt(spot.curvature, 4)}`;
                        html += '</div>';
                        html += `<button style="padding: 0.25rem 0.75rem; background: #7b61ff; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.85rem;" onclick="window.visualizer.jumpToFrame(${spot.frame})">Jump →</button>`;
                        html += '</div>';
                    });
                    html += '</div></div>';
                }
                
                if (traj.issues && traj.issues.length > 0) {
                    html += '<div id="diag-focus-trajectory-issues" style="background: #3a1a1a; padding: 0.75rem; border-radius: 4px; border-left: 3px solid #ff6b6b; margin-top: 1rem;">';
                    html += `<strong style="color: #ff6b6b;">Issues:</strong>${focusChip('diag-focus-trajectory-issues')}<ul style="margin: 0.5rem 0; padding-left: 1.5rem; color: #ff6b6b;">`;
                    traj.issues.forEach(issue => {
                        html += `<li>${issue}</li>`;
                    });
                    html += '</ul></div>';
                }
                
                if (traj.warnings && traj.warnings.length > 0) {
                    html += '<div style="background: #3a2a1a; padding: 0.75rem; border-radius: 4px; border-left: 3px solid #ffa500; margin-top: 1rem;">';
                    html += '<strong style="color: #ffa500;">Warnings:</strong><ul style="margin: 0.5rem 0; padding-left: 1.5rem; color: #ffa500;">';
                    traj.warnings.forEach(warning => {
                        html += `<li>${warning}</li>`;
                    });
                    html += '</ul></div>';
                }
                
                html += '</div>';
            }
            
            // Control Analysis
            if (diagnostics.control_analysis) {
                const ctrl = diagnostics.control_analysis;
                const ctrlColor = ctrl.quality_score >= 80 ? '#4caf50' : ctrl.quality_score >= 60 ? '#ffa500' : '#ff6b6b';
                
                html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
                html += '<h3 id="diag-section-control" style="margin-top: 0; color: #4a90e2;">Control Quality</h3>';
                html += `<div style="font-size: 1.5rem; font-weight: bold; color: ${ctrlColor}; margin-bottom: 1rem;">${ctrl.quality_score.toFixed(1)}%</div>`;
                
                // Add comparison note if RMSE is available
                if (ctrl.lateral_error && ctrl.lateral_error.rmse !== null && ctrl.lateral_error.rmse !== undefined) {
                    const rmseColor = ctrl.lateral_error.rmse < 0.2 ? '#4caf50' : ctrl.lateral_error.rmse < 0.4 ? '#ffa500' : '#ff6b6b';
                    html += `<div style="background: #1a1a1a; padding: 0.75rem; border-radius: 4px; margin-bottom: 1rem; border-left: 3px solid ${rmseColor};">`;
                    html += `<strong style="color: ${rmseColor};">⚠️ Path Tracking Performance:</strong><br/>`;
                    html += `<span style="color: #e0e0e0;">Lateral Error RMSE: <strong style="color: ${rmseColor};">${ctrl.lateral_error.rmse.toFixed(3)}m</strong></span><br/>`;
                    html += `<small style="color: #888;">This matches the "Path Tracking" metric in Summary tab. `;
                    html += `RMSE ${ctrl.lateral_error.rmse >= 0.4 ? 'exceeds' : ctrl.lateral_error.rmse >= 0.2 ? 'is at' : 'is below'} the acceptable threshold (0.4m).</small>`;
                    html += '</div>';
                }
                
                html += '<table style="width: 100%; color: #e0e0e0; margin-bottom: 1rem;">';
                if (ctrl.steering_stats && ctrl.steering_stats.mean_abs !== null) {
                    html += `<tr><td>Mean Steering:</td><td style="text-align: right;">${ctrl.steering_stats.mean_abs.toFixed(3)}</td></tr>`;
                    html += `<tr><td>Max Steering:</td><td style="text-align: right;">${ctrl.steering_stats.max_abs.toFixed(3)}</td></tr>`;
                    html += `<tr><td>Mean Change:</td><td style="text-align: right;">${ctrl.steering_stats.mean_change.toFixed(3)}</td></tr>`;
                }
                if (ctrl.steering_correlation !== null && ctrl.steering_correlation !== undefined) {
                    const corrColor = ctrl.steering_correlation > 0.7 ? '#4caf50' : ctrl.steering_correlation > 0.3 ? '#ffa500' : '#ff6b6b';
                    const corrScopeMap = {
                        straight: ' (straight)',
                        straight_low_curvature: ' (straight, low curvature)',
                        low_curvature: ' (low curvature)'
                    };
                    const corrScope = corrScopeMap[ctrl.steering_correlation_scope] || '';
                    html += `<tr><td>Steering Correlation${corrScope}:</td><td style="text-align: right; color: ${corrColor};">${ctrl.steering_correlation.toFixed(3)}</td></tr>`;
                }
                if (ctrl.lateral_error) {
                    // Display RMSE if available (matches Path Tracking), otherwise fall back to mean
                    if (ctrl.lateral_error.rmse !== null && ctrl.lateral_error.rmse !== undefined) {
                        const latErrColor = ctrl.lateral_error.rmse < 0.2 ? '#4caf50' : ctrl.lateral_error.rmse < 0.4 ? '#ffa500' : '#ff6b6b';
                        html += `<tr><td>Lateral Error (RMSE):</td><td style="text-align: right; color: ${latErrColor};">${ctrl.lateral_error.rmse.toFixed(3)}m</td></tr>`;
                    }
                    if (ctrl.lateral_error.mean !== null && ctrl.lateral_error.mean !== undefined) {
                        const latMeanColor = ctrl.lateral_error.mean < 0.2 ? '#4caf50' : ctrl.lateral_error.mean < 0.4 ? '#ffa500' : '#ff6b6b';
                        html += `<tr><td>Lateral Error (Mean):</td><td style="text-align: right; color: ${latMeanColor};">${ctrl.lateral_error.mean.toFixed(3)}m</td></tr>`;
                    }
                    if (ctrl.lateral_error.max !== null && ctrl.lateral_error.max !== undefined) {
                        html += `<tr><td>Lateral Error (Max):</td><td style="text-align: right;">${ctrl.lateral_error.max.toFixed(3)}m</td></tr>`;
                    }
                }
                html += '</table>';

                // Longitudinal Comfort sub-panel (jerk/accel gates from diagnostics.comfort)
                if (diagnostics.comfort && Object.keys(diagnostics.comfort).length > 0) {
                    const c = diagnostics.comfort;
                    const jerkColor = c.jerk_gate_status === 'ok' ? '#4caf50' : '#ff9800';
                    const accelColor = c.accel_gate_status === 'ok' ? '#4caf50' : '#ff9800';
                    html += '<div style="background: #1a1a1a; border-left: 3px solid #42a5f5; padding: 0.6rem 0.75rem; border-radius: 4px; margin-top: 0.75rem; margin-bottom: 0.5rem;">';
                    html += '<div style="color: #42a5f5; font-weight: bold; margin-bottom: 0.35rem;">Longitudinal Comfort</div>';
                    html += '<table style="width: 100%; color: #e0e0e0;">';
                    if (c.commanded_jerk_p95 !== undefined) {
                        html += `<tr><td>Jerk P95</td>
                            <td style="text-align:right; color:${jerkColor};">${c.commanded_jerk_p95} m/s³
                            <small style="color:#888;"> (alert ≥${c.jerk_alert_mps3}, gate ≥${c.jerk_gate_mps3})</small></td></tr>`;
                    }
                    if (c.accel_p95_mps2 !== undefined) {
                        html += `<tr><td>Accel P95</td>
                            <td style="text-align:right; color:${accelColor};">${c.accel_p95_mps2} m/s²
                            <small style="color:#888;"> (gate ≥${c.accel_gate_mps2})</small></td></tr>`;
                    }
                    html += '</table>';
                    html += '</div>';
                }

                if (ctrl.steering_limiter_analysis && ctrl.steering_limiter_analysis.available) {
                    const limiter = ctrl.steering_limiter_analysis;
                    const dominant = limiter.dominant_stage || 'none';
                    const dominantPct = limiter.dominant_stage_pct || 0;
                    const domColor = dominant === 'hard_clip' || dominant === 'jerk_limit'
                        ? '#ff6b6b'
                        : (dominant === 'rate_limit' || dominant === 'smoothing' ? '#ffa500' : '#4caf50');
                    html += '<div id="diag-focus-control-limiter" style="background: #1a1a1a; padding: 0.75rem; border-radius: 4px; margin-top: 1rem; border-left: 3px solid #7b61ff;">';
                    html += `<strong style="color: #b39bff;">Steering Limiter Root Cause</strong>${focusChip('diag-focus-control-limiter')}<br/>`;
                    html += `<div style="margin-top: 0.35rem; color: ${domColor};">Dominant stage: <strong>${dominant}</strong> (${dominantPct.toFixed(1)}% of limited frames)</div>`;
                    html += `<div style="margin-top: 0.35rem; color: #e0e0e0;">Limited frames: ${limiter.total_limited_frames}</div>`;
                    html += '<table style="width: 100%; color: #e0e0e0; margin-top: 0.5rem;">';
                    html += `<tr><td>Rate Delta Mean:</td><td style="text-align: right;">${(limiter.rate_delta_mean || 0).toFixed(4)}</td></tr>`;
                    html += `<tr><td>Jerk Delta Mean:</td><td style="text-align: right;">${(limiter.jerk_delta_mean || 0).toFixed(4)}</td></tr>`;
                    html += `<tr><td>Hard Clip Delta Mean:</td><td style="text-align: right;">${(limiter.hard_clip_delta_mean || 0).toFixed(4)}</td></tr>`;
                    html += `<tr><td>Smoothing Delta Mean:</td><td style="text-align: right;">${(limiter.smoothing_delta_mean || 0).toFixed(4)}</td></tr>`;
                    html += '</table>';

                    // Graphical steering waterfall chart (Stage 6)
                    const stageSeries = [
                        { key: 'rate_limit', label: 'Rate Limit', mean: limiter.rate_delta_mean || 0, color: '#ffb74d' },
                        { key: 'jerk_limit', label: 'Jerk Limit', mean: limiter.jerk_delta_mean || 0, color: '#ef5350' },
                        { key: 'hard_clip', label: 'Hard Clip', mean: limiter.hard_clip_delta_mean || 0, color: '#ab47bc' },
                        { key: 'smoothing', label: 'Smoothing', mean: limiter.smoothing_delta_mean || 0, color: '#42a5f5' },
                    ];
                    const totalMeanDelta = stageSeries.reduce((s, x) => s + Math.max(0, x.mean), 0);
                    const counts = limiter.dominant_counts || {};
                    const totalLimited = Math.max(1, limiter.total_limited_frames || 0);

                    html += '<div style="margin-top: 0.8rem; background: #20242e; border: 1px solid #3b4252; border-radius: 6px; padding: 0.7rem;">';
                    html += '<div style="color: #d2a8ff; font-weight: bold; margin-bottom: 0.4rem;">Graphical Steering Waterfall</div>';
                    html += '<div style="color: #888; font-size: 0.82rem; margin-bottom: 0.55rem;">Bar length = mean steering reduction at each limiter stage. Dashed line markers show dominant-frame share per stage.</div>';

                    stageSeries.forEach((stage) => {
                        const widthPct = totalMeanDelta > 1e-9 ? (100.0 * Math.max(0, stage.mean) / totalMeanDelta) : 0.0;
                        const sharePct = 100.0 * ((counts[stage.key] || 0) / totalLimited);
                        html += '<div style="display: grid; grid-template-columns: 120px 1fr 92px; gap: 0.5rem; align-items: center; margin: 0.35rem 0;">';
                        html += `<div style="color: #cfd8dc; font-size: 0.85rem;">${stage.label}</div>`;
                        html += '<div style="position: relative; height: 12px; background: #131722; border-radius: 6px; overflow: hidden;">';
                        html += `<div style="position:absolute; left:0; top:0; bottom:0; width:${widthPct.toFixed(1)}%; background:${stage.color};"></div>`;
                        html += `<div style="position:absolute; left:${sharePct.toFixed(1)}%; top:0; bottom:0; border-left: 1px dashed #ffffffcc;"></div>`;
                        html += '</div>';
                        html += `<div style="color: #cfd8dc; font-size: 0.82rem; text-align: right;">Δ${(stage.mean || 0).toFixed(4)} · ${sharePct.toFixed(1)}%</div>`;
                        html += '</div>';
                    });

                    html += '<div style="color: #7f8fa6; font-size: 0.8rem; margin-top: 0.35rem;">';
                    html += `Total mean shaping Δ: ${totalMeanDelta.toFixed(4)} · Limited frames: ${limiter.total_limited_frames || 0}`;
                    html += '</div>';
                    html += '</div>';

                    if (limiter.phase_breakdown) {
                        const pb = limiter.phase_breakdown;
                        const phaseRows = [
                            ['pre_curve', pb.pre_curve],
                            ['curve_entry', pb.curve_entry],
                            ['curve_maintain', pb.curve_maintain],
                            ['overall', pb.overall],
                        ];
                        html += `<div style="margin-top: 0.5rem; color: #e0e0e0; font-size: 0.9rem;">`;
                        html += `Curve start frame: ${pb.curve_start_frame ?? '-'} (${pb.curve_start_source || 'unknown'})`;
                        html += `</div>`;
                        html += '<table style="width: 100%; color: #e0e0e0; margin-top: 0.5rem; font-size: 0.9rem;">';
                        html += '<tr><th style="text-align:left;">Phase</th><th style="text-align:right;">Limited</th><th style="text-align:right;">Dominant</th><th style="text-align:right;">Dominant %</th></tr>';
                        phaseRows.forEach(([name, info]) => {
                            if (!info) return;
                            html += `<tr><td>${name}</td><td style="text-align:right;">${info.limited_frames}/${info.frames}</td><td style="text-align:right;">${info.dominant_stage || 'none'}</td><td style="text-align:right;">${(info.dominant_pct || 0).toFixed(1)}%</td></tr>`;
                        });
                        html += '</table>';
                        if (pb.curve_entry && pb.curve_entry.limited_frames > 0) {
                            html += `<div style="margin-top: 0.35rem; color: #b39bff;">Curve-entry dominant limiter: <strong>${pb.curve_entry.dominant_stage}</strong> (${(pb.curve_entry.dominant_pct || 0).toFixed(1)}%)</div>`;
                        }
                    }
                    html += '</div>';
                }

                if (ctrl.curve_entry_feasibility) {
                    const feas = ctrl.curve_entry_feasibility;
                    const cls = feas.primary_classification || 'mixed-or-unclear';
                    const clsColorMap = {
                        'speed-limited': '#ff6b6b',
                        'steering-authority-limited': '#ff6b6b',
                        'perception-limited': '#ffa500',
                        'mixed-or-unclear': '#4a90e2',
                    };
                    const clsColor = clsColorMap[cls] || '#4a90e2';
                    const speedFeas = feas.speed_feasibility || {};
                    const auth = feas.steering_authority || {};
                    const deltas = feas.limiter_deltas_entry_mean || {};
                    const speedLimitedPct = speedFeas.speed_limited_pct || 0;

                    html += '<div id="diag-focus-control-feasibility" style="background: #1a1a1a; padding: 0.75rem; border-radius: 4px; margin-top: 1rem; border-left: 3px solid #00bcd4;">';
                    html += `<strong style="color: #00e5ff;">Curve Entry Feasibility (Full Story)</strong>${focusChip('diag-focus-control-feasibility')}<br/>`;
                    html += `<div style="margin-top: 0.35rem; color: ${clsColor};">Primary classification: <strong>${cls}</strong></div>`;
                    html += `<div style="margin-top: 0.35rem; color: #e0e0e0;">Window: frames ${feas.entry_start_frame ?? '-'}-${feas.entry_end_frame ?? '-'} `
                        + `(${feas.entry_frames ?? 0} frames), curve start ${feas.curve_start_frame ?? '-'} (${feas.curve_start_source || 'unknown'})</div>`;
                    html += `<div style="margin-top: 0.2rem; color: #9ad6db; font-size: 0.9rem;">Distance window target: `
                        + `${fmtOpt(feas.entry_start_distance_target_m, 2)}m + ${fmtOpt(feas.entry_window_distance_target_m, 2)}m `
                        + `(used ${fmtOpt(feas.entry_start_distance_used_m, 2)}m to ${fmtOpt(feas.entry_end_distance_used_m, 2)}m)</div>`;

                    html += '<table style="width: 100%; color: #e0e0e0; margin-top: 0.5rem;">';
                    html += `<tr><td>v²·κ Mean / Max (budget ${fmtOpt(speedFeas.ay_budget, 2)}):</td><td style="text-align: right;">${fmtOpt(speedFeas.ay_mean, 3)} / ${fmtOpt(speedFeas.ay_max, 3)}</td></tr>`;
                    html += `<tr><td>Speed-Limited Entry Frames:</td><td style="text-align: right; color: ${speedLimitedPct >= 30 ? '#ff6b6b' : '#4caf50'};">${fmtOpt(speedLimitedPct, 1)}%</td></tr>`;
                    html += `<tr><td>Steering |pre| / |final| Mean:</td><td style="text-align: right;">${fmtOpt(auth.pre_abs_mean, 3)} / ${fmtOpt(auth.final_abs_mean, 3)}</td></tr>`;
                    html += `<tr><td>Authority Gap Mean:</td><td style="text-align: right;">${fmtOpt(auth.authority_gap_mean, 3)}</td></tr>`;
                    html += `<tr><td>Transfer Ratio Mean:</td><td style="text-align: right;">${fmtOpt(auth.transfer_ratio_mean, 3)}</td></tr>`;
                    html += `<tr><td>Stale Perception During Entry:</td><td style="text-align: right; color: ${(feas.stale_perception_pct || 0) >= 50 ? '#ff6b6b' : '#4caf50'};">${fmtOpt(feas.stale_perception_pct, 1)}%</td></tr>`;
                    html += `<tr><td>Limiter Δ Mean (rate/jerk/clip/smooth):</td><td style="text-align: right;">${fmtOpt(deltas.rate, 3)} / ${fmtOpt(deltas.jerk, 3)} / ${fmtOpt(deltas.hard_clip, 3)} / ${fmtOpt(deltas.smoothing, 3)}</td></tr>`;
                    html += '</table>';
                    html += '</div>';
                }

                // Control quality breakdown (penalty drivers)
                const breakdown = [];
                if (ctrl.steering_correlation !== null && ctrl.steering_correlation !== undefined) {
                    if (ctrl.steering_correlation < 0.3) {
                        breakdown.push(`Low steering correlation (corr=${ctrl.steering_correlation.toFixed(3)} < 0.30)`);
                    } else if (ctrl.steering_correlation < 0.5) {
                        breakdown.push(`Moderate steering correlation (corr=${ctrl.steering_correlation.toFixed(3)})`);
                    }
                }
                if (ctrl.lateral_error && ctrl.lateral_error.rmse !== null && ctrl.lateral_error.rmse !== undefined) {
                    if (ctrl.lateral_error.rmse > 0.4) {
                        breakdown.push(`High lateral RMSE (${ctrl.lateral_error.rmse.toFixed(3)}m > 0.40m)`);
                    } else if (ctrl.lateral_error.rmse > 0.2) {
                        breakdown.push(`Moderate lateral RMSE (${ctrl.lateral_error.rmse.toFixed(3)}m)`);
                    }
                }
                if (ctrl.steering_stats && ctrl.steering_stats.mean_abs !== null && ctrl.steering_stats.mean_abs !== undefined) {
                    if (ctrl.steering_stats.mean_abs < 0.05) {
                        breakdown.push(`Very small mean steering (${ctrl.steering_stats.mean_abs.toFixed(3)})`);
                    } else if (ctrl.steering_stats.mean_abs < 0.1) {
                        breakdown.push(`Small mean steering (${ctrl.steering_stats.mean_abs.toFixed(3)})`);
                    }
                }
                if (ctrl.steering_stats && ctrl.steering_stats.mean_change !== null && ctrl.steering_stats.mean_change !== undefined) {
                    if (ctrl.steering_stats.mean_change < 0.01) {
                        breakdown.push(`Steering barely changes (mean Δ=${ctrl.steering_stats.mean_change.toFixed(3)})`);
                    }
                }
                html += '<div id="diag-focus-control-breakdown" style="background: #1a1a1a; padding: 0.75rem; border-radius: 4px; margin-top: 1rem; border-left: 3px solid #4a90e2;">';
                html += `<strong style="color: #4a90e2;">Control Quality Breakdown</strong>${focusChip('diag-focus-control-breakdown')}<br/>`;
                if (breakdown.length > 0) {
                    html += '<ul style="margin: 0.5rem 0; padding-left: 1.5rem; color: #e0e0e0;">';
                    breakdown.forEach(item => {
                        html += `<li>${item}</li>`;
                    });
                    html += '</ul>';
                } else {
                    html += '<div style="color: #4caf50; margin-top: 0.5rem;">No control penalties detected.</div>';
                }
                html += '</div>';
                
                if (ctrl.issues && ctrl.issues.length > 0) {
                    html += '<div id="diag-focus-control-issues" style="background: #3a1a1a; padding: 0.75rem; border-radius: 4px; border-left: 3px solid #ff6b6b; margin-top: 1rem;">';
                    html += `<strong style="color: #ff6b6b;">Issues:</strong>${focusChip('diag-focus-control-issues')}<ul style="margin: 0.5rem 0; padding-left: 1.5rem; color: #ff6b6b;">`;
                    ctrl.issues.forEach(issue => {
                        html += `<li>${issue}</li>`;
                    });
                    html += '</ul></div>';
                }
                
                if (ctrl.warnings && ctrl.warnings.length > 0) {
                    html += '<div style="background: #3a2a1a; padding: 0.75rem; border-radius: 4px; border-left: 3px solid #ffa500; margin-top: 1rem;">';
                    html += '<strong style="color: #ffa500;">Warnings:</strong><ul style="margin: 0.5rem 0; padding-left: 1.5rem; color: #ffa500;">';
                    ctrl.warnings.forEach(warning => {
                        html += `<li>${warning}</li>`;
                    });
                    html += '</ul></div>';
                }

                if (ctrl.lateral_error_hotspots && ctrl.lateral_error_hotspots.length > 0) {
                    html += '<div id="diag-focus-control-hotspots" style="background: #1a1a1a; padding: 0.75rem; border-radius: 4px; border-left: 3px solid #4a90e2; margin-top: 1rem;">';
                    html += `<strong style="color: #4a90e2;">Lateral Error Hotspots</strong>${focusChip('diag-focus-control-hotspots')}<br/>`;
                    html += '<div style="color: #888; font-size: 0.85rem; margin-bottom: 0.5rem;">Top frames by |lateral error| with context.</div>';
                    html += '<div style="display: flex; flex-direction: column; gap: 0.5rem;">';
                    ctrl.lateral_error_hotspots.forEach((spot) => {
                        const mismatch = spot.sign_mismatch ? '⚠️ sign mismatch' : '';
                        const seg = spot.segment ? spot.segment : 'unknown';
                        const straight = spot.is_straight === null || spot.is_straight === undefined
                            ? 'n/a'
                            : (spot.is_straight ? 'yes' : 'no');
                        html += '<div style="display: flex; justify-content: space-between; align-items: center; padding: 0.5rem; background: #2a2a2a; border-radius: 6px;">';
                        html += '<div style="color: #e0e0e0; font-size: 0.9rem;">';
                        html += `<strong>Frame ${spot.frame}</strong> · t=${spot.time.toFixed(2)}s · |err|=${Math.abs(spot.lateral_error).toFixed(3)}m · ${seg} · straight=${straight}<br/>`;
                        html += `ref_x=${spot.ref_x.toFixed(3)} · steer=${spot.steering.toFixed(3)} · heading=${(spot.heading_error * 180 / Math.PI).toFixed(2)}°`;
                        html += ` · curv=${spot.curvature.toFixed(4)} · gt_curv=${spot.gt_curvature.toFixed(4)} ${mismatch}`;
                        html += '</div>';
                        html += `<button style="padding: 0.25rem 0.75rem; background: #4a90e2; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.85rem;" onclick="window.visualizer.jumpToFrame(${spot.frame})">Jump →</button>`;
                        html += '</div>';
                    });
                    html += '</div></div>';
                } else {
                    html += '<div id="diag-focus-control-hotspots" style="background: #1a1a1a; padding: 0.75rem; border-radius: 4px; border-left: 3px solid #4a90e2; margin-top: 1rem;">';
                    html += `<strong style="color: #4a90e2;">Lateral Error Hotspots</strong>${focusChip('diag-focus-control-hotspots')}<br/>`;
                    html += '<div style="color: #4caf50; font-size: 0.9rem;">No significant hotspots detected.</div>';
                    html += '</div>';
                }
                
                if (ctrl.lateral_error_disagreement_hotspots && ctrl.lateral_error_disagreement_hotspots.length > 0) {
                    html += '<div style="background: #1a1a1a; padding: 0.75rem; border-radius: 4px; border-left: 3px solid #4a90e2; margin-top: 1rem;">';
                    html += '<strong style="color: #4a90e2;">GT vs Control Disagreement</strong><br/>';
                    html += '<div style="color: #888; font-size: 0.85rem; margin-bottom: 0.5rem;">Top frames by |control - GT| lateral error.</div>';
                    html += '<div style="display: flex; flex-direction: column; gap: 0.5rem;">';
                    ctrl.lateral_error_disagreement_hotspots.forEach((spot) => {
                        const straight = spot.is_straight === null || spot.is_straight === undefined
                            ? 'n/a'
                            : (spot.is_straight ? 'yes' : 'no');
                        html += '<div style="display: flex; justify-content: space-between; align-items: center; padding: 0.5rem; background: #2a2a2a; border-radius: 6px;">';
                        html += '<div style="color: #e0e0e0; font-size: 0.9rem;">';
                        html += `<strong>Frame ${spot.frame}</strong> · t=${spot.time.toFixed(2)}s · diff=${spot.diff.toFixed(3)}m · ${spot.segment} · straight=${straight}<br/>`;
                        html += `ctrl=${spot.lateral_error.toFixed(3)}m · gt=${spot.gt_error.toFixed(3)}m · steer=${fmtOpt(spot.steering, 3)} · curv=${fmtOpt(spot.curvature, 4)} · gt_curv=${fmtOpt(spot.gt_curvature, 4)}`;
                        html += '</div>';
                        html += `<button style="padding: 0.25rem 0.75rem; background: #4a90e2; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.85rem;" onclick="window.visualizer.jumpToFrame(${spot.frame})">Jump →</button>`;
                        html += '</div>';
                    });
                    html += '</div></div>';
                } else {
                    html += '<div style="background: #1a1a1a; padding: 0.75rem; border-radius: 4px; border-left: 3px solid #4a90e2; margin-top: 1rem;">';
                    html += '<strong style="color: #4a90e2;">GT vs Control Disagreement</strong><br/>';
                    html += '<div style="color: #4caf50; font-size: 0.9rem;">No significant disagreements detected.</div>';
                    html += '</div>';
                }

                if (ctrl.gt_perception_hotspots && ctrl.gt_perception_hotspots.length > 0) {
                    html += '<div style="background: #1a1a1a; padding: 0.75rem; border-radius: 4px; border-left: 3px solid #9b59b6; margin-top: 1rem;">';
                    html += '<strong style="color: #d2a8ff;">GT vs Perception Lateral Error (Side-by-Side)</strong><br/>';
                    html += '<div style="color: #888; font-size: 0.85rem; margin-bottom: 0.5rem;">Top frames by |perception_error - gt_error|.</div>';
                    html += '<div style="display: flex; flex-direction: column; gap: 0.5rem;">';
                    ctrl.gt_perception_hotspots.forEach((spot) => {
                        const straight = spot.is_straight === null || spot.is_straight === undefined
                            ? 'n/a'
                            : (spot.is_straight ? 'yes' : 'no');
                        html += '<div style="display: flex; justify-content: space-between; align-items: center; padding: 0.5rem; background: #2a2a2a; border-radius: 6px;">';
                        html += '<div style="color: #e0e0e0; font-size: 0.9rem;">';
                        html += `<strong>Frame ${spot.frame}</strong> · t=${spot.time.toFixed(2)}s · diff=${fmtOpt(spot.diff, 3)}m · ${spot.segment} · straight=${straight}<br/>`;
                        html += `gt_err=${fmtOpt(spot.gt_error, 3)}m · perc_err=${fmtOpt(spot.perception_error, 3)}m · ctrl_err=${fmtOpt(spot.control_lateral_error, 3)}m<br/>`;
                        html += `gt_center=${fmtOpt(spot.gt_center_x, 3)} · perc_center=${fmtOpt(spot.perception_center_x, 3)} · curv=${fmtOpt(spot.curvature, 4)} · gt_curv=${fmtOpt(spot.gt_curvature, 4)}`;
                        html += '</div>';
                        html += `<button style="padding: 0.25rem 0.75rem; background: #7b61ff; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.85rem;" onclick="window.visualizer.jumpToFrame(${spot.frame})">Jump →</button>`;
                        html += '</div>';
                    });
                    html += '</div></div>';
                } else {
                    html += '<div style="background: #1a1a1a; padding: 0.75rem; border-radius: 4px; border-left: 3px solid #9b59b6; margin-top: 1rem;">';
                    html += '<strong style="color: #d2a8ff;">GT vs Perception Lateral Error (Side-by-Side)</strong><br/>';
                    html += '<div style="color: #4caf50; font-size: 0.9rem;">No significant GT-perception disagreement hotspots detected.</div>';
                    html += '</div>';
                }
                
                if (ctrl.accel_hotspots && ctrl.accel_hotspots.length > 0) {
                    html += '<div style="background: #1a1a1a; padding: 0.75rem; border-radius: 4px; border-left: 3px solid #4a90e2; margin-top: 1rem;">';
                    html += '<strong style="color: #4a90e2;">Longitudinal Accel Hotspots</strong><br/>';
                    html += '<div style="color: #888; font-size: 0.85rem; margin-bottom: 0.5rem;">Top frames by |accel| with context.</div>';
                    html += '<div style="display: flex; flex-direction: column; gap: 0.5rem;">';
                    ctrl.accel_hotspots.forEach((spot) => {
                        html += '<div style="display: flex; justify-content: space-between; align-items: center; padding: 0.5rem; background: #2a2a2a; border-radius: 6px;">';
                        html += '<div style="color: #e0e0e0; font-size: 0.9rem;">';
                        html += `<strong>Frame ${spot.frame}</strong> · t=${spot.time.toFixed(2)}s · accel=${spot.accel.toFixed(2)} m/s² · jerk=${spot.jerk.toFixed(2)} m/s³ · speed=${spot.speed.toFixed(2)} m/s · ${spot.segment}<br/>`;
                        html += `thr=${fmtOpt(spot.throttle, 2)} · brk=${fmtOpt(spot.brake, 2)} · tgt=${fmtOpt(spot.target_speed, 2)} · steer=${fmtOpt(spot.steering, 3)} · curv=${fmtOpt(spot.curvature, 4)} · gt_curv=${fmtOpt(spot.gt_curvature, 4)}`;
                        html += '</div>';
                        html += `<button style="padding: 0.25rem 0.75rem; background: #4a90e2; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.85rem;" onclick="window.visualizer.jumpToFrame(${spot.frame})">Jump →</button>`;
                        html += '</div>';
                    });
                    html += '</div></div>';
                } else {
                    html += '<div style="background: #1a1a1a; padding: 0.75rem; border-radius: 4px; border-left: 3px solid #4a90e2; margin-top: 1rem;">';
                    html += '<strong style="color: #4a90e2;">Longitudinal Accel Hotspots</strong><br/>';
                    html += '<div style="color: #4caf50; font-size: 0.9rem;">No significant hotspots detected.</div>';
                    html += '</div>';
                }
                
                if (ctrl.jerk_hotspots && ctrl.jerk_hotspots.length > 0) {
                    html += '<div style="background: #1a1a1a; padding: 0.75rem; border-radius: 4px; border-left: 3px solid #4a90e2; margin-top: 1rem;">';
                    html += '<strong style="color: #4a90e2;">Longitudinal Jerk Hotspots</strong><br/>';
                    html += '<div style="color: #888; font-size: 0.85rem; margin-bottom: 0.5rem;">Top frames by |jerk| with context.</div>';
                    html += '<div style="display: flex; flex-direction: column; gap: 0.5rem;">';
                    ctrl.jerk_hotspots.forEach((spot) => {
                        html += '<div style="display: flex; justify-content: space-between; align-items: center; padding: 0.5rem; background: #2a2a2a; border-radius: 6px;">';
                        html += '<div style="color: #e0e0e0; font-size: 0.9rem;">';
                        html += `<strong>Frame ${spot.frame}</strong> · t=${spot.time.toFixed(2)}s · jerk=${spot.jerk.toFixed(2)} m/s³ · accel=${spot.accel.toFixed(2)} m/s² · speed=${spot.speed.toFixed(2)} m/s · ${spot.segment}<br/>`;
                        html += `thr=${fmtOpt(spot.throttle, 2)} · brk=${fmtOpt(spot.brake, 2)} · tgt=${fmtOpt(spot.target_speed, 2)} · steer=${fmtOpt(spot.steering, 3)} · curv=${fmtOpt(spot.curvature, 4)} · gt_curv=${fmtOpt(spot.gt_curvature, 4)}`;
                        html += '</div>';
                        html += `<button style="padding: 0.25rem 0.75rem; background: #4a90e2; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.85rem;" onclick="window.visualizer.jumpToFrame(${spot.frame})">Jump →</button>`;
                        html += '</div>';
                    });
                    html += '</div></div>';
                } else {
                    html += '<div style="background: #1a1a1a; padding: 0.75rem; border-radius: 4px; border-left: 3px solid #4a90e2; margin-top: 1rem;">';
                    html += '<strong style="color: #4a90e2;">Longitudinal Jerk Hotspots</strong><br/>';
                    html += '<div style="color: #4caf50; font-size: 0.9rem;">No significant hotspots detected.</div>';
                    html += '</div>';
                }

                const canonicalHotspot = summaryPayload?.comfort?.hotspot_attribution || null;
                const canonicalEntries = Array.isArray(canonicalHotspot?.entries) ? canonicalHotspot.entries : [];
                if (String(canonicalHotspot?.availability || '').toLowerCase() === 'available' && canonicalEntries.length > 0) {
                    const rollups = [];
                    const countsByAttribution = canonicalHotspot.counts_by_attribution || {};
                    const countKeys = Object.keys(countsByAttribution).sort();
                    if (countKeys.length > 0) {
                        rollups.push(countKeys.map((k) => `${k}=${countsByAttribution[k]}`).join(', '));
                    }
                    const highConf = Number(canonicalHotspot.high_confidence_rate);
                    if (Number.isFinite(highConf)) {
                        rollups.push(`high-confidence ${(highConf * 100).toFixed(1)}%`);
                    }
                    html += '<div id="diag-focus-control-hotspots-canonical" style="background: #1a1a1a; padding: 0.75rem; border-radius: 4px; border-left: 3px solid #4a90e2; margin-top: 1rem;">';
                    html += `<strong style="color: #4a90e2;">Canonical Longitudinal Hotspot Attribution</strong>${focusChip('diag-focus-control-hotspots-canonical')}<br/>`;
                    html += '<div style="color: #888; font-size: 0.85rem; margin-bottom: 0.45rem;">From summary contract (same source as CLI analyzer).</div>';
                    if (rollups.length > 0) {
                        html += `<div style="color:#9fb3c8; font-size:0.82rem; margin-bottom:0.45rem;">${this.escapeHtml(rollups.join(' | '))}</div>`;
                    }
                    html += '<div style="color:#a0a0a0; font-size:0.8rem; margin-bottom:0.45rem;">Legend: '
                        + '<span style="color:#64b5f6;">controller-caused</span> = commanded_longitudinal_step, longitudinal_limiter_transition | '
                        + '<span style="color:#ff6b6b;">measurement/physics</span> = ground_contact_or_penetration, timestamp_gap_derivative_artifact, physics_or_speed_estimation_spike'
                        + '</div>';
                    html += '<div style="display: flex; flex-direction: column; gap: 0.5rem;">';
                    canonicalEntries.slice(0, 8).forEach((spot) => {
                        const attr = String(spot.attribution || 'unknown');
                        const conf = String(spot.confidence || 'low');
                        const rawJerk = fmtOpt(spot.jerk_raw_mps3 ?? spot.jerk_mps3, 2);
                        const filtJerk = fmtOpt(spot.jerk_filtered_mps3, 2);
                        const cmdJerk = fmtOpt(spot.command_jerk_proxy_mps3, 2);
                        const limActive = Boolean(spot.limiter_active);
                        const limTransition = Boolean(spot.limiter_transition);
                        const dtIrregular = Boolean(spot.timestamp_irregular_nearby);
                        let attrColor = '#e0e0e0';
                        if (attr === 'ground_contact_or_penetration' || attr === 'timestamp_gap_derivative_artifact' || attr === 'physics_or_speed_estimation_spike') {
                            attrColor = '#ff6b6b';
                        } else if (attr === 'longitudinal_limiter_transition') {
                            attrColor = '#ffa500';
                        } else if (attr === 'commanded_longitudinal_step') {
                            attrColor = '#64b5f6';
                        }
                        html += '<div style="display: flex; justify-content: space-between; align-items: center; padding: 0.5rem; background: #2a2a2a; border-radius: 6px;">';
                        html += '<div style="color: #e0e0e0; font-size: 0.9rem;">';
                        html += `<strong>Frame ${spot.frame}</strong> · kind=${this.escapeHtml(String(spot.metric || '-'))} · |metric|=${Number(spot.metric_abs || 0).toFixed(2)}<br/>`;
                        html += `jerk raw/filt/cmd=${rawJerk}/${filtJerk}/${cmdJerk} · dt_prev=${fmtOpt(spot.dt_prev_ms, 1)} ms · limiter=${limActive ? 'Y' : 'N'}/${limTransition ? 'Y' : 'N'} · dt_irregular=${dtIrregular ? 'Y' : 'N'}<br/>`;
                        html += `<span style="color:${attrColor};">${this.escapeHtml(attr)}</span> <span style="color:#7f8c98;">(${this.escapeHtml(conf)})</span>`;
                        html += '</div>';
                        html += `<button style="padding: 0.25rem 0.75rem; background: #4a90e2; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.85rem;" onclick="window.visualizer.jumpToFrame(${spot.frame})">Jump →</button>`;
                        html += '</div>';
                    });
                    html += '</div></div>';
                }

                if (ctrl.steering_limiter_hotspots && ctrl.steering_limiter_hotspots.length > 0) {
                    html += '<div style="background: #1a1a1a; padding: 0.75rem; border-radius: 4px; border-left: 3px solid #7b61ff; margin-top: 1rem;">';
                    html += '<strong style="color: #b39bff;">Steering Limiter Hotspots</strong><br/>';
                    html += '<div style="color: #888; font-size: 0.85rem; margin-bottom: 0.5rem;">Top frames where command shaping most reduced steering authority.</div>';
                    html += '<div style="display: flex; flex-direction: column; gap: 0.5rem;">';
                    ctrl.steering_limiter_hotspots.forEach((spot) => {
                        html += '<div style="display: flex; justify-content: space-between; align-items: center; padding: 0.5rem; background: #2a2a2a; border-radius: 6px;">';
                        html += '<div style="color: #e0e0e0; font-size: 0.9rem;">';
                        html += `<strong>Frame ${spot.frame}</strong> · t=${spot.time.toFixed(2)}s · dominant=${spot.dominant_stage} · Δ=${spot.dominant_delta.toFixed(4)}<br/>`;
                        html += `rate=${spot.rate_delta.toFixed(4)} · jerk=${spot.jerk_delta.toFixed(4)} · hard=${spot.hard_clip_delta.toFixed(4)} · smooth=${spot.smoothing_delta.toFixed(4)}`;
                        if (spot.lateral_error !== null && spot.lateral_error !== undefined) {
                            html += ` · lat_err=${spot.lateral_error.toFixed(3)}m`;
                        }
                        html += ` · steer=${spot.steering.toFixed(3)} · curv=${spot.curvature.toFixed(4)}`;
                        html += '</div>';
                        html += `<button style="padding: 0.25rem 0.75rem; background: #4a90e2; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.85rem;" onclick="window.visualizer.jumpToFrame(${spot.frame})">Jump →</button>`;
                        html += '</div>';
                    });
                    html += '</div></div>';
                }

                if (ctrl.turn_bias) {
                    const turnBias = ctrl.turn_bias;
                    const align = ctrl.alignment_summary || null;
                    html += '<div style="background: #1a1a1a; padding: 0.75rem; border-radius: 4px; border-left: 3px solid #7b61ff; margin-top: 1rem;">';
                    html += '<strong style="color: #b39bff;">Turn Bias (Road-Frame)</strong><br/>';
                    html += `<div style="color: #888; font-size: 0.85rem; margin-bottom: 0.5rem;">Curve threshold |curv| ≥ ${turnBias.curve_threshold.toFixed(4)}.</div>`;

                    const left = turnBias.left_turn || {};
                    const right = turnBias.right_turn || {};
                    html += '<div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem;">';
                    html += '<div style="background: #2a2a2a; padding: 0.5rem; border-radius: 6px;">';
                    html += '<strong style="color: #b39bff;">Left Turns</strong><br/>';
                    html += `frames=${left.frames ?? 0} · mean=${fmtOpt(left.mean, 3)}m · p95|=${fmtOpt(left.p95_abs, 3)}m · outside=${fmtOpt(left.outside_rate, 1)}%`;
                    html += '</div>';
                    html += '<div style="background: #2a2a2a; padding: 0.5rem; border-radius: 6px;">';
                    html += '<strong style="color: #b39bff;">Right Turns</strong><br/>';
                    html += `frames=${right.frames ?? 0} · mean=${fmtOpt(right.mean, 3)}m · p95|=${fmtOpt(right.p95_abs, 3)}m · outside=${fmtOpt(right.outside_rate, 1)}%`;
                    html += '</div>';
                    html += '</div>';

                    if (align) {
                        html += '<div style="margin-top: 0.5rem; color: #e0e0e0; font-size: 0.9rem;">';
                        html += `Perception vs GT center: mean=${fmtOpt(align.perception_vs_gt_mean, 3)}m · `;
                        html += `p95|=${fmtOpt(align.perception_vs_gt_p95_abs, 3)}m · rmse=${fmtOpt(align.perception_vs_gt_rmse, 3)}m`;
                        if (align.road_frame_lane_center_error_mean !== undefined && align.road_frame_lane_center_error_mean !== null) {
                            html += '<br/>';
                            html += `Road-frame lane-center error: mean=${fmtOpt(align.road_frame_lane_center_error_mean, 3)}m · `;
                            html += `p95|=${fmtOpt(align.road_frame_lane_center_error_p95_abs, 3)}m · rmse=${fmtOpt(align.road_frame_lane_center_error_rmse, 3)}m`;
                        }
                        if (align.vehicle_frame_lookahead_offset_mean !== undefined && align.vehicle_frame_lookahead_offset_mean !== null) {
                            html += '<br/>';
                            html += `Vehicle-frame lookahead offset: mean=${fmtOpt(align.vehicle_frame_lookahead_offset_mean, 3)}m · `;
                            html += `p95|=${fmtOpt(align.vehicle_frame_lookahead_offset_p95_abs, 3)}m`;
                        }
                        html += '</div>';
                    }

                    const renderTurnList = (title, items) => {
                        if (!items || items.length === 0) {
                            html += `<div style="margin-top: 0.5rem; color: #4caf50; font-size: 0.9rem;">${title}: none</div>`;
                            return;
                        }
                        html += `<div style="margin-top: 0.75rem; color: #e0e0e0; font-size: 0.9rem;"><strong>${title}</strong></div>`;
                        html += '<div style="display: flex; flex-direction: column; gap: 0.5rem;">';
                        items.forEach((spot) => {
                            html += '<div style="display: flex; justify-content: space-between; align-items: center; padding: 0.5rem; background: #2a2a2a; border-radius: 6px;">';
                            html += '<div style="color: #e0e0e0; font-size: 0.9rem;">';
                            const outside = spot.outside ? 'outside' : 'inside';
                            html += `<strong>Frame ${spot.frame}</strong> · t=${spot.time.toFixed(2)}s · offset=${spot.road_offset.toFixed(3)}m · ${outside}<br/>`;
                            html += `curv=${spot.curvature.toFixed(4)} · steer=${fmtOpt(spot.steering, 3)} · hdgΔ=${fmtOpt(spot.heading_delta_deg, 2)}° · `;
                            html += `gt_center=${fmtOpt(spot.gt_center, 3)} · p_center=${fmtOpt(spot.perception_center, 3)}`;
                            if (spot.lane_center_error !== undefined && spot.lane_center_error !== null) {
                                html += ` · lane_err=${fmtOpt(spot.lane_center_error, 3)}`;
                            }
                            html += '</div>';
                            html += `<button style="padding: 0.25rem 0.75rem; background: #7b61ff; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.85rem;" onclick="window.visualizer.jumpToFrame(${spot.frame})">Jump →</button>`;
                            html += '</div>';
                        });
                        html += '</div>';
                    };

                    renderTurnList('Top Left-Turn Offsets', turnBias.top_left);
                    renderTurnList('Top Right-Turn Offsets', turnBias.top_right);
                    html += '</div>';
                }
                
                html += '</div>';
            }
            
            // MPC Analysis Panel
            if (diagnostics.mpc_analysis) {
                const mpc = diagnostics.mpc_analysis;
                html += '<div style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
                html += '<h3 id="diag-section-mpc" style="margin-top: 0; color: #4caf50;">MPC Analysis</h3>';
                html += '<table style="width: 100%; color: #e0e0e0;">';
                if (mpc.regime_breakdown) {
                    const rb = mpc.regime_breakdown;
                    html += `<tr><td>MPC Frames:</td><td style="text-align: right;">${rb.mpc_frames || 0} (${((rb.mpc_fraction || 0) * 100).toFixed(1)}%)</td></tr>`;
                    html += `<tr><td>Blend Frames:</td><td style="text-align: right;">${rb.blend_frames || 0}</td></tr>`;
                }
                if (mpc.mpc_lateral_error) {
                    const le = mpc.mpc_lateral_error;
                    html += `<tr><td>MPC e_lat RMSE:</td><td style="text-align: right;">${le.rmse != null ? le.rmse.toFixed(4) + ' m' : '-'}</td></tr>`;
                    html += `<tr><td>MPC e_lat Max:</td><td style="text-align: right;">${le.max_abs != null ? le.max_abs.toFixed(4) + ' m' : '-'}</td></tr>`;
                }
                if (mpc.mpc_heading_error) {
                    const he = mpc.mpc_heading_error;
                    html += `<tr><td>MPC e_heading RMSE:</td><td style="text-align: right;">${he.rmse != null ? (he.rmse * 180 / Math.PI).toFixed(2) + '°' : '-'}</td></tr>`;
                }
                if (mpc.feasibility != null) {
                    const feasColor = mpc.feasibility >= 0.995 ? '#4caf50' : '#ff6b6b';
                    html += `<tr><td>Feasibility Rate:</td><td style="text-align: right; color: ${feasColor};">${(mpc.feasibility * 100).toFixed(2)}%</td></tr>`;
                }
                if (mpc.fallback_rate != null) {
                    const fbColor = mpc.fallback_rate < 0.005 ? '#4caf50' : '#ff6b6b';
                    html += `<tr><td>Fallback Rate:</td><td style="text-align: right; color: ${fbColor};">${(mpc.fallback_rate * 100).toFixed(2)}%</td></tr>`;
                }
                html += '</table></div>';
            }

            // V1: Signal Chain Waterfall Panel
            html += '<div id="diag-section-signal-chain" style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
            html += '<h3 style="margin-top: 0; color: #4a90e2;">Signal Chain Analysis</h3>';
            html += '<div id="signal-chain-content" style="color: #aaa;">Loading signal chain data...</div>';
            html += '</div>';

            // V3: Speed-Curvature Feasibility Panel
            html += '<div id="diag-section-speed-curvature" style="background: #2a2a2a; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">';
            html += '<h3 style="margin-top: 0; color: #4a90e2;">Speed-Curvature Feasibility</h3>';
            html += '<div id="speed-curvature-content" style="color: #aaa;">Loading speed-curvature data...</div>';
            html += '</div>';

            html += '</div>';
            diagnosticsContent.innerHTML = html;

            // Async fetch for signal chain and speed-curvature data
            this._loadSignalChainPanel();
            this._loadSpeedCurvaturePanel();

            if (diagnosticsFocus && diagnosticsFocus.sectionId) {
                const primaryTargetId = diagnosticsFocus.focusId || diagnosticsFocus.sectionId;
                let target = diagnosticsContent.querySelector(`#${primaryTargetId}`);
                if (!target) {
                    target = diagnosticsContent.querySelector(`#${diagnosticsFocus.sectionId}`);
                }
                if (target) {
                    target.scrollIntoView({ behavior: 'smooth', block: 'start' });
                    const previousBoxShadow = target.style.boxShadow;
                    target.style.boxShadow = '0 0 0 2px #7b61ff';
                    setTimeout(() => {
                        target.style.boxShadow = previousBoxShadow;
                    }, 1800);
                }
                this.pendingDiagnosticsFocus = null;
            }
            
        } catch (error) {
            console.error('Error loading diagnostics:', error);
            diagnosticsContent.innerHTML = `<p style="color: #ff6b6b; text-align: center; padding: 2rem;">Error loading diagnostics: ${error.message}</p>`;
        }
    }

    async _loadSignalChainPanel() {
        const container = document.getElementById('signal-chain-content');
        if (!container) return;
        try {
            const resp = await fetch(`/api/signal-chain/${encodeURIComponent(this.currentRecording)}`);
            if (!resp.ok) { container.innerHTML = '<span style="color:#888;">Signal chain data unavailable.</span>'; return; }
            const data = await resp.json();
            let h = '';

            // Summary card
            const sd = data.signal_delay_frames;
            const delayColor = sd != null && sd > 10 ? '#ff6b6b' : '#4caf50';
            h += '<div style="display:flex;gap:1.5rem;flex-wrap:wrap;margin-bottom:1rem;">';
            h += `<div style="background:#1e1e1e;padding:0.75rem 1rem;border-radius:6px;min-width:120px;"><div style="color:#888;font-size:0.8rem;">Signal Delay</div><div style="font-size:1.3rem;font-weight:bold;color:${delayColor};">${sd != null ? sd + ' frames' : 'N/A'}</div></div>`;
            h += `<div style="background:#1e1e1e;padding:0.75rem 1rem;border-radius:6px;min-width:120px;"><div style="color:#888;font-size:0.8rem;">Heading Zeroed</div><div style="font-size:1.3rem;font-weight:bold;color:#e0e0e0;">${data.heading_zero_total_frames ?? '?'} frames</div></div>`;
            h += `<div style="background:#1e1e1e;padding:0.75rem 1rem;border-radius:6px;min-width:120px;"><div style="color:#888;font-size:0.8rem;">Rate Limit Active</div><div style="font-size:1.3rem;font-weight:bold;color:#e0e0e0;">${data.rate_limit_total_frames ?? '?'} frames</div></div>`;
            h += `<div style="background:#1e1e1e;padding:0.75rem 1rem;border-radius:6px;min-width:120px;"><div style="color:#888;font-size:0.8rem;">Jerk Limited</div><div style="font-size:1.3rem;font-weight:bold;color:#e0e0e0;">${data.jerk_limit_total_frames ?? '?'} frames</div></div>`;
            h += `<div style="background:#1e1e1e;padding:0.75rem 1rem;border-radius:6px;min-width:120px;"><div style="color:#888;font-size:0.8rem;">Failure Frame</div><div style="font-size:1.3rem;font-weight:bold;color:#e0e0e0;">${data.failure_frame ?? 'none'}</div></div>`;
            h += '</div>';

            // Per-frame table
            const frames = data.per_frame_data || [];
            if (frames.length > 0) {
                h += '<div id="diag-focus-signal-suppression" style="overflow-x:auto;max-height:400px;overflow-y:auto;">';
                h += '<table style="width:100%;border-collapse:collapse;font-size:0.75rem;color:#ccc;">';
                h += '<thead style="position:sticky;top:0;background:#1e1e1e;z-index:1;"><tr>';
                const cols = ['Frame','Heading Raw','Heading Smooth','Curvature','Curv Preview','HZ Gate','Rate Lim','Alpha Red','Curv Scale','Hist','FF Steer','Steering','Limiter','Speed'];
                cols.forEach(c => { h += `<th style="padding:4px 6px;text-align:right;border-bottom:1px solid #444;white-space:nowrap;">${c}</th>`; });
                h += '</tr></thead><tbody>';
                for (const fr of frames) {
                    const hzg = fr.heading_zero_gate ? 1 : 0;
                    const rl = fr.rate_limit_active ? 1 : 0;
                    const rowBg = hzg ? 'rgba(255,107,107,0.08)' : (rl ? 'rgba(255,193,7,0.08)' : '');
                    h += `<tr style="background:${rowBg};">`;
                    h += `<td style="padding:2px 6px;text-align:right;">${fr.frame}</td>`;
                    h += `<td style="padding:2px 6px;text-align:right;">${(fr.traj_heading_raw ?? 0).toFixed(4)}</td>`;
                    h += `<td style="padding:2px 6px;text-align:right;">${(fr.traj_heading_smoothed ?? 0).toFixed(4)}</td>`;
                    h += `<td style="padding:2px 6px;text-align:right;">${(fr.traj_curvature ?? 0).toFixed(5)}</td>`;
                    h += `<td style="padding:2px 6px;text-align:right;">${(fr.curvature_preview ?? 0).toFixed(5)}</td>`;
                    h += `<td style="padding:2px 6px;text-align:center;color:${hzg ? '#ff6b6b' : '#4caf50'};">${hzg ? 'ON' : '-'}</td>`;
                    h += `<td style="padding:2px 6px;text-align:center;color:${rl ? '#ffc107' : '#4caf50'};">${rl ? 'ON' : '-'}</td>`;
                    h += `<td style="padding:2px 6px;text-align:right;">${(fr.curvature_alpha_reduction ?? 0).toFixed(3)}</td>`;
                    h += `<td style="padding:2px 6px;text-align:right;">${(fr.curvature_rate_scale ?? 1).toFixed(2)}</td>`;
                    h += `<td style="padding:2px 6px;text-align:center;">${fr.heading_from_history ? 'Y' : '-'}</td>`;
                    h += `<td style="padding:2px 6px;text-align:right;">${(fr.ctrl_feedforward ?? 0).toFixed(4)}</td>`;
                    h += `<td style="padding:2px 6px;text-align:right;">${(fr.ctrl_steering ?? 0).toFixed(4)}</td>`;
                    h += `<td style="padding:2px 6px;text-align:right;">${fr.ctrl_limiter_code ?? 0}</td>`;
                    h += `<td style="padding:2px 6px;text-align:right;">${(fr.speed_mps ?? 0).toFixed(2)}</td>`;
                    h += '</tr>';
                }
                h += '</tbody></table></div>';
            }
            container.innerHTML = h;
        } catch (e) {
            container.innerHTML = `<span style="color:#ff6b6b;">Error: ${e.message}</span>`;
        }
    }

    async _loadSpeedCurvaturePanel() {
        const container = document.getElementById('speed-curvature-content');
        if (!container) return;
        try {
            const resp = await fetch(`/api/speed-curvature/${encodeURIComponent(this.currentRecording)}`);
            if (!resp.ok) { container.innerHTML = '<span style="color:#888;">Speed-curvature data unavailable.</span>'; return; }
            const data = await resp.json();
            let h = '';

            if (data.error) {
                container.innerHTML = `<span style="color:#ff6b6b;">${data.error}</span>`;
                return;
            }

            // Summary card
            const overspeedColor = (data.overspeed_frames ?? 0) > 0 ? '#ff6b6b' : '#4caf50';
            h += '<div style="display:flex;gap:1.5rem;flex-wrap:wrap;margin-bottom:1rem;">';
            h += `<div style="background:#1e1e1e;padding:0.75rem 1rem;border-radius:6px;min-width:120px;"><div style="color:#888;font-size:0.8rem;">Overspeed Frames</div><div style="font-size:1.3rem;font-weight:bold;color:${overspeedColor};">${data.overspeed_frames ?? '0'}</div></div>`;
            h += `<div style="background:#1e1e1e;padding:0.75rem 1rem;border-radius:6px;min-width:120px;"><div style="color:#888;font-size:0.8rem;">Peak Overspeed Ratio</div><div style="font-size:1.3rem;font-weight:bold;color:#e0e0e0;">${data.peak_overspeed_ratio != null ? data.peak_overspeed_ratio.toFixed(3) : 'N/A'}</div></div>`;
            h += `<div style="background:#1e1e1e;padding:0.75rem 1rem;border-radius:6px;min-width:120px;"><div style="color:#888;font-size:0.8rem;">Speed at Curve Entry</div><div style="font-size:1.3rem;font-weight:bold;color:#e0e0e0;">${data.speed_at_curve_entry != null ? data.speed_at_curve_entry.toFixed(2) + ' m/s' : 'N/A'}</div></div>`;
            h += `<div style="background:#1e1e1e;padding:0.75rem 1rem;border-radius:6px;min-width:120px;"><div style="color:#888;font-size:0.8rem;">Decel Lead Time</div><div style="font-size:1.3rem;font-weight:bold;color:#e0e0e0;">${data.decel_lead_time_frames != null ? data.decel_lead_time_frames + ' frames' : 'N/A'}</div></div>`;
            h += '</div>';

            // Per-frame table
            const frames = data.per_frame_data || [];
            if (frames.length > 0) {
                h += '<div style="overflow-x:auto;max-height:400px;overflow-y:auto;">';
                h += '<table style="width:100%;border-collapse:collapse;font-size:0.75rem;color:#ccc;">';
                h += '<thead style="position:sticky;top:0;background:#1e1e1e;z-index:1;"><tr>';
                const cols = ['Frame', 'Speed', 'Curvature', 'Curv Preview', 'v_max_feas', 'Cap Target', 'Overspeed'];
                cols.forEach(c => { h += `<th style="padding:4px 6px;text-align:right;border-bottom:1px solid #444;white-space:nowrap;">${c}</th>`; });
                h += '</tr></thead><tbody>';
                for (const fr of frames) {
                    const rowBg = fr.overspeed ? 'rgba(255,107,107,0.15)' : '';
                    h += `<tr style="background:${rowBg};">`;
                    h += `<td style="padding:2px 6px;text-align:right;">${fr.frame}</td>`;
                    h += `<td style="padding:2px 6px;text-align:right;">${(fr.speed ?? 0).toFixed(2)}</td>`;
                    h += `<td style="padding:2px 6px;text-align:right;">${(fr.curvature ?? 0).toFixed(5)}</td>`;
                    h += `<td style="padding:2px 6px;text-align:right;">${(fr.curvature_preview ?? 0).toFixed(5)}</td>`;
                    h += `<td style="padding:2px 6px;text-align:right;">${fr.v_max_feasible != null ? fr.v_max_feasible.toFixed(2) : '-'}</td>`;
                    h += `<td style="padding:2px 6px;text-align:right;">${(fr.speed_cap_target ?? 0).toFixed(2)}</td>`;
                    h += `<td style="padding:2px 6px;text-align:center;color:${fr.overspeed ? '#ff6b6b' : '#4caf50'};">${fr.overspeed ? 'YES' : '-'}</td>`;
                    h += '</tr>';
                }
                h += '</tbody></table></div>';
            }
            container.innerHTML = h;
        } catch (e) {
            container.innerHTML = `<span style="color:#ff6b6b;">Error: ${e.message}</span>`;
        }
    }

    async goToFrame(frameIndex) {
        if (frameIndex < 0 || frameIndex >= this.frameCount) return;
        const requestId = ++this.frameLoadRequestId;
        const requestRecording = this.currentRecording;
        
        this.currentFrameIndex = frameIndex;
        document.getElementById('frame-slider').value = frameIndex;
        document.getElementById('frame-number').textContent = frameIndex;
        this.updateExpectedCurveDisplays(frameIndex);
        
        try {
            // Store previous frame's perception data before loading new frame (for change calculations)
            if (this.currentFrameData && this.currentFrameData.perception) {
                this.previousPerceptionData = {
                    left_lane_line_x: this.currentFrameData.perception.left_lane_line_x !== undefined ? 
                        this.currentFrameData.perception.left_lane_line_x : 
                        (this.currentFrameData.perception.left_lane_x !== undefined ? this.currentFrameData.perception.left_lane_x : null),
                    right_lane_line_x: this.currentFrameData.perception.right_lane_line_x !== undefined ? 
                        this.currentFrameData.perception.right_lane_line_x : 
                        (this.currentFrameData.perception.right_lane_x !== undefined ? this.currentFrameData.perception.right_lane_x : null)
                };
            } else {
                this.previousPerceptionData = null;
            }
            
            // Load frame data
            this.currentFrameData = await this.dataLoader.loadFrameData(frameIndex);
            if (requestId !== this.frameLoadRequestId || requestRecording !== this.currentRecording) return;
            const prevFrameData = frameIndex > 0
                ? await this.dataLoader.loadFrameData(frameIndex - 1)
                : null;
            if (requestId !== this.frameLoadRequestId || requestRecording !== this.currentRecording) return;
            const prevPrevFrameData = frameIndex > 1
                ? await this.dataLoader.loadFrameData(frameIndex - 2)
                : null;
            if (requestId !== this.frameLoadRequestId || requestRecording !== this.currentRecording) return;
            this.currentLongitudinalMetrics = this.computeLongitudinalMetrics(
                this.currentFrameData,
                prevFrameData,
                prevPrevFrameData
            );
            
            // Load camera images
            try {
                const imageDataUrl = await this.dataLoader.loadFrameImage(frameIndex, 'front_center');
                if (requestId !== this.frameLoadRequestId || requestRecording !== this.currentRecording) return;
                const drewFront = await this.loadImage(imageDataUrl, 'camera-canvas', requestId, requestRecording);
                if (!drewFront) return;
            } catch (error) {
                if (requestId !== this.frameLoadRequestId || requestRecording !== this.currentRecording) return;
                console.error('Error loading front camera image:', error);
                this.clearCanvas('camera-canvas');
                this.currentImage = null;
            }
            if (this.topdownAvailable) {
                try {
                    const topdownUrl = await this.dataLoader.loadFrameImage(frameIndex, 'top_down');
                    if (requestId !== this.frameLoadRequestId || requestRecording !== this.currentRecording) return;
                    const drewTopdown = await this.loadImage(topdownUrl, 'topdown-canvas', requestId, requestRecording);
                    if (!drewTopdown) return;
                    this.setTopdownAvailability(true);
                    this.updateTopdownOverlay();
                } catch (error) {
                    if (error && error.status === 404) {
                        this.topdownAvailable = false;
                        if (this.currentRecordingMeta) {
                            this.currentRecordingMeta.topdown_available = false;
                            this.updateRecordingMetaBadges();
                        }
                        this.setTopdownAvailability(false);
                    } else {
                        console.error('Error loading top-down image:', error);
                    }
                    this.clearCanvas('topdown-canvas');
                    this.currentTopdownImage = null;
                }
            }
            
            // Update displays
            this.updateDataPanel();
            this.updateOverlays();
            this.updateDebugOverlays();
            this.updateTopdownOverlay();
            this.updateChartCursor();
            this.updateQuickChartValuesTable();
            
            // Update timestamp
            if (this.currentFrameData.camera) {
                document.getElementById('frame-time').textContent = 
                    this.currentFrameData.camera.timestamp.toFixed(2);
            }
        } catch (error) {
            console.error('Error loading frame:', error);
        }
    }

    // ═══════════════════════════════════════════════════════════════════════════
    // Phase 3 — Layer Attribution Engine
    // ═══════════════════════════════════════════════════════════════════════════

    async loadLayers() {
        if (!this.currentRecording) return;
        const content = document.getElementById('layers-content');
        if (!content) return;
        content.innerHTML = '<p style="color:#888;text-align:center;padding:2rem;">Computing layer health…</p>';
        try {
            const response = await fetch(`/api/recording/${this.currentRecording}/layer-health`);
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const data = await response.json();
            if (data.error) {
                content.innerHTML = `<p style="color:#ff6b6b;padding:1rem;">Error: ${this.escapeHtml(data.error)}</p>`;
                return;
            }
            content.innerHTML = this.renderLayersHtml(data);
            this._initLayersCanvases(data);
        } catch (e) {
            content.innerHTML = `<p style="color:#ff6b6b;">Error: ${this.escapeHtml(e.message)}</p>`;
        }
    }

    renderLayersHtml(data) {
        const { summary, frame_count } = data;
        const layers = [
            { key: 'perception', label: 'Perception', color: '#7ecfff' },
            { key: 'trajectory', label: 'Trajectory', color: '#a8e6a3' },
            { key: 'control',    label: 'Control',    color: '#f0b27a' },
        ];

        let summaryHtml = '<table class="layers-summary-table"><thead><tr>' +
            '<th>Layer</th><th>Mean Score</th><th>🟢 Green</th><th>🟡 Yellow</th><th>🔴 Red</th>' +
            '</tr></thead><tbody>';
        for (const { key, label } of layers) {
            const s = summary[key] || {};
            summaryHtml += `<tr>
                <td>${label}</td>
                <td>${((s.mean_score || 0) * 100).toFixed(1)}%</td>
                <td>${((s.pct_green || 0) * 100).toFixed(1)}%</td>
                <td>${((s.pct_yellow || 0) * 100).toFixed(1)}%</td>
                <td>${((s.pct_red || 0) * 100).toFixed(1)}%</td>
            </tr>`;
        }
        summaryHtml += '</tbody></table>';

        let canvasHtml = '';
        for (const { key, label } of layers) {
            canvasHtml += `
                <div class="layer-row">
                    <div class="layer-label">${label}</div>
                    <canvas id="layer-canvas-${key}" class="layer-canvas"
                            width="${frame_count}" height="40"
                            data-layer="${key}" title="Click to navigate to frame"></canvas>
                </div>`;
        }

        return `
            <div class="layers-container">
                <h3>Layer Health Timeline <span style="color:#888;font-size:0.85em;">(${frame_count} frames)</span></h3>
                ${summaryHtml}
                <div class="layer-timeline" id="layer-timeline">
                    ${canvasHtml}
                    <div class="layer-axis">
                        <span>Frame 0</span>
                        <span>Frame ${Math.floor(frame_count / 2)}</span>
                        <span>Frame ${frame_count - 1}</span>
                    </div>
                </div>
                <div id="layer-hover-info" class="layer-hover-info" style="display:none;"></div>
            </div>`;
    }

    _initLayersCanvases(data) {
        const { frames } = data;
        const layers = ['perception', 'trajectory', 'control'];
        const GREEN = '#4caf50', YELLOW = '#ff9800', RED = '#f44336';

        for (const layer of layers) {
            const canvas = document.getElementById(`layer-canvas-${layer}`);
            if (!canvas) continue;
            const ctx = canvas.getContext('2d');
            const w = canvas.width, h = canvas.height;
            ctx.clearRect(0, 0, w, h);

            frames.forEach((fr, i) => {
                const score = fr[`${layer}_score`];
                ctx.fillStyle = score >= 0.8 ? GREEN : score >= 0.5 ? YELLOW : RED;
                ctx.fillRect(i, 0, 1, h);
            });

            // Click → navigate to frame in Replay tab
            canvas.addEventListener('click', (e) => {
                const rect = canvas.getBoundingClientRect();
                const x = e.clientX - rect.left;
                const frameIdx = Math.round((x / rect.width) * (frames.length - 1));
                if (frameIdx >= 0 && frameIdx < frames.length) {
                    this.goToFrame(frameIdx);
                    this.switchTab('all-data');
                }
            });

            // Hover → show score + flags
            canvas.addEventListener('mousemove', (e) => {
                const rect = canvas.getBoundingClientRect();
                const x = e.clientX - rect.left;
                const frameIdx = Math.round((x / rect.width) * (frames.length - 1));
                const fr = frames[frameIdx];
                if (!fr) return;
                const score = fr[`${layer}_score`];
                const flags = fr[`${layer}_flags`].join(', ') || '—';
                const info = document.getElementById('layer-hover-info');
                if (info) {
                    info.textContent = `Frame ${frameIdx} | ${layer}: ${(score * 100).toFixed(1)}% | ${flags}`;
                    info.style.display = 'block';
                    info.style.left = `${e.clientX - canvas.getBoundingClientRect().left + 12}px`;
                }
            });

            canvas.addEventListener('mouseleave', () => {
                const info = document.getElementById('layer-hover-info');
                if (info) info.style.display = 'none';
            });
        }
    }

    // ═══════════════════════════════════════════════════════════════════════════
    // Phase 4 — Root Cause Tracer
    // ═══════════════════════════════════════════════════════════════════════════

    async showBlamePanel(frameIdx, metric = 'lateral_error') {
        const panel = document.getElementById('chain-blame-panel');
        const display = document.getElementById('blame-chain-display');
        if (!panel || !display) return;
        panel.style.display = 'block';
        display.innerHTML = '<em style="color:#888;">Tracing blame…</em>';
        try {
            const params = new URLSearchParams({ frame: frameIdx, metric });
            const resp = await fetch(
                `/api/recording/${this.currentRecording}/blame-trace?${params}`
            );
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            const data = await resp.json();
            if (data.error) {
                display.innerHTML = `<span style="color:#ff6b6b;">${this.escapeHtml(data.error)}</span>`;
                return;
            }

            const blameColors = {
                perception: '#7ecfff', trajectory: '#a8e6a3',
                control: '#f0b27a', unknown: '#888'
            };
            const bColor = blameColors[data.primary_blame] || '#888';

            let html = `<div class="blame-summary">
                Primary blame: <span style="color:${bColor};font-weight:bold;">${data.primary_blame}</span>
                &nbsp;(${(data.confidence * 100).toFixed(0)}% confidence, ${data.lag_frames} frame lag)
            </div>`;

            html += '<div class="blame-chain-arrows">';
            for (const lnk of data.chain) {
                html += `<div class="blame-link">
                    <span class="blame-frame">Frame ${lnk.frame_idx}</span>
                    <span class="blame-layer">[${lnk.layer}]</span>
                    <span class="blame-signal">${this.escapeHtml(lnk.signal)}</span>
                    <span class="blame-delta">Δ${lnk.delta.toFixed(3)}</span>
                    <span class="blame-arrow">→</span>
                </div>`;
            }
            html += `<div class="blame-link blame-target">
                <span class="blame-frame">Frame ${data.target_frame}</span>
                <span class="blame-layer">[${data.target_metric}]</span>
                <span class="blame-signal">spike detected</span>
            </div></div>`;

            display.innerHTML = html;

            const jumpBtn = document.getElementById('blame-jump-source-btn');
            if (jumpBtn && data.chain.length > 0) {
                jumpBtn.style.display = 'inline-block';
                jumpBtn.onclick = () => {
                    this.goToFrame(data.chain[0].frame_idx);
                    this.switchTab('all-data');
                };
            }
        } catch (e) {
            display.innerHTML = `<span style="color:#ff6b6b;">${this.escapeHtml(e.message)}</span>`;
        }
    }

    async loadGradeLateral() {
        if (!this.currentRecording) return;
        const display = document.getElementById('grade-lateral-display');
        const canvas = document.getElementById('grade-lateral-sparkline');
        if (!display) return;
        display.innerHTML = '<em style="color:#888;">Loading grade–lateral…</em>';
        try {
            const q = new URLSearchParams({ pre_failure_only: 'true', grade_threshold: '0.02' });
            const resp = await fetch(
                philvizRecordingApiUrl(
                    `/recording/${encodeURIComponent(this.currentRecording)}/grade-lateral?${q}`
                )
            );
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            const data = await resp.json();
            if (data.error) {
                display.innerHTML = `<span style="color:#ff6b6b;">${this.escapeHtml(data.error)}</span>`;
                return;
            }
            const bins = data.bins || {};
            const rows = ['down', 'flat', 'up']
                .filter((k) => bins[k])
                .map((k) => {
                    const b = bins[k];
                    return `<tr><td>${k}</td><td>${b.frame_count}</td><td>${(100 * (b.time_fraction || 0)).toFixed(1)}%</td>` +
                        `<td>${b.lateral_error_abs_mean_m}</td><td>${b.steering_zero_crossing_rate_hz_detrended}</td></tr>`;
                })
                .join('');
            const corr = (data.correlation_summary || {}).downhill_vs_flat_steering_chatter_ratio;
            const corrHtml = corr != null
                ? `<div style="margin-top:0.5rem;color:#888;font-size:0.78rem;">Down–flat chatter ratio: ${corr}</div>`
                : '';
            let html =
                '<table class="data-table" style="font-size:0.82rem;"><thead><tr>' +
                '<th>Bin</th><th>Frames</th><th>% time</th><th>|lat| mean (m)</th><th>Steer ZC Hz</th></tr></thead><tbody>' +
                rows +
                '</tbody></table>' + corrHtml;

            try {
                const ffResp = await fetch(
                    philvizRecordingApiUrl(
                        `/recording/${encodeURIComponent(this.currentRecording)}/grade-lateral-flat-focus`
                    )
                );
                if (ffResp.ok) {
                    const ff = await ffResp.json();
                    if (!ff.error && Array.isArray(ff.flat_high_lateral_ranges) && ff.flat_high_lateral_ranges.length) {
                        const thr = ff.flat_bin && ff.flat_bin.focus_threshold_m != null
                            ? ff.flat_bin.focus_threshold_m
                            : '—';
                        const rangeLines = ff.flat_high_lateral_ranges.slice(0, 14).map((r) => {
                            const label = `${r.start_frame}–${r.end_frame} (${r.length_frames}f)`;
                            const go = `onclick="visualizer.goToFrame(${r.start_frame})"`;
                            return `<li style="margin:0.15rem 0;"><button type="button" class="btn-tiny" ${go}>→</button> ${this.escapeHtml(label)}</li>`;
                        }).join('');
                        const more = ff.flat_high_lateral_ranges.length > 14
                            ? `<li style="color:#888;">… +${ff.flat_high_lateral_ranges.length - 14} more</li>`
                            : '';
                        html += `<div style="margin-top:0.75rem;padding-top:0.5rem;border-top:1px solid #444;">
                            <div style="color:#aaa;font-size:0.78rem;margin-bottom:0.35rem;">Flat bin + high |lat| (≥ ${thr} m)</div>
                            <ul style="margin:0;padding-left:1.2rem;font-size:0.8rem;max-height:9rem;overflow:auto;">${rangeLines}${more}</ul>
                        </div>`;
                    }
                }
            } catch (_) { /* optional */ }

            display.innerHTML = html;

            if (canvas && canvas.getContext) {
                const tsResp = await fetch(
                    philvizRecordingApiUrl(
                        `/recording/${encodeURIComponent(this.currentRecording)}/timeseries?signals=vehicle/road_grade`
                    )
                );
                if (tsResp.ok) {
                    const tsData = await tsResp.json();
                    const vals = (tsData.signals && tsData.signals['vehicle/road_grade']) || [];
                    this._drawSparkline(canvas, vals);
                }
            }
        } catch (e) {
            display.innerHTML = `<span style="color:#ff6b6b;">${this.escapeHtml(e.message)}</span>`;
        }
    }

    _drawSparkline(canvas, values) {
        const ctx = canvas.getContext('2d');
        if (!ctx || !values || values.length < 2) return;
        const dpr = window.devicePixelRatio || 1;
        const cw = Math.max(120, canvas.clientWidth || 300);
        const ch = 72;
        canvas.width = Math.floor(cw * dpr);
        canvas.height = Math.floor(ch * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, cw, ch);
        ctx.fillStyle = '#1a1a1a';
        ctx.fillRect(0, 0, cw, ch);
        ctx.fillStyle = 'rgba(80,120,200,0.15)';
        ctx.fillRect(0, 0, cw * 0.33, ch);
        ctx.fillStyle = 'rgba(120,120,120,0.12)';
        ctx.fillRect(cw * 0.33, 0, cw * 0.34, ch);
        ctx.fillStyle = 'rgba(200,140,80,0.15)';
        ctx.fillRect(cw * 0.67, 0, cw * 0.33, ch);
        let vmin = values[0];
        let vmax = values[0];
        for (let i = 0; i < values.length; i++) {
            const v = values[i];
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
        }
        const span = (vmax - vmin) || 1e-6;
        ctx.beginPath();
        ctx.strokeStyle = '#7ecfff';
        ctx.lineWidth = 1.5;
        values.forEach((v, i) => {
            const x = (i / (values.length - 1)) * (cw - 4) + 2;
            const y = ch - 4 - ((v - vmin) / span) * (ch - 8);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.setTransform(1, 0, 0, 1, 0, 0);
    }

    async loadOscillationAttribution() {
        if (!this.currentRecording) return;
        const display = document.getElementById('oscillation-attribution-display');
        if (!display) return;
        display.innerHTML = '<em style="color:#888;">Computing oscillation attribution…</em>';
        try {
            const q = new URLSearchParams({ pre_failure_only: 'true' });
            const resp = await fetch(
                philvizRecordingApiUrl(
                    `/recording/${encodeURIComponent(this.currentRecording)}/oscillation-attribution?${q}`
                )
            );
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            const data = await resp.json();
            if (data.error) {
                display.innerHTML = `<span style="color:#ff6b6b;">${this.escapeHtml(data.error)}</span>`;
                return;
            }
            const st = data.subtype || '—';
            const pl = data.primary_layer || '—';
            const fixes = data.recommended_fixes || [];
            const hh = data.hill_highway || {};
            const hhSrc = hh.source ? ` · co-tuning: ${hh.source}` : '';
            let html = `<div style="margin-bottom:0.6rem;"><strong>Subtype</strong>: ${this.escapeHtml(st)} &nbsp;|&nbsp; <strong>Primary layer</strong>: <span style="color:#7ecfff;">${this.escapeHtml(pl)}</span><span style="color:#666;font-size:0.78rem;">${this.escapeHtml(hhSrc)}</span></div>`;
            html += `<div style="color:#888;font-size:0.8rem;margin-bottom:0.4rem;">${this.escapeHtml(data.lag_rationale || '')}</div>`;
            html += '<div style="margin-top:0.5rem;"><strong>What to fix (prioritized)</strong><ol style="margin:0.4rem 0 0 1.1rem;padding:0;">';
            for (const r of fixes) {
                const a = r.action || '';
                html += `<li style="margin-bottom:0.35rem;"><span style="color:#9aa0a6;">[${this.escapeHtml(r.area || '')}]</span> ${this.escapeHtml(a)}</li>`;
            }
            html += '</ol></div>';
            const m = data.metrics || {};
            const lr = (m.limiter_active_rate != null) ? (Number(m.limiter_active_rate) * 100).toFixed(1) : 'n/a';
            const rj = m.reference_jump_p95_m != null ? m.reference_jump_p95_m : 'n/a';
            const pr = m.perception_reference_rms_m != null ? m.perception_reference_rms_m : 'n/a';
            html += `<div style="margin-top:0.6rem;color:#666;font-size:0.78rem;">Limiter rate ${lr}% · ref jump p95 ${rj}m · perc–ref RMS ${pr}m</div>`;
            display.innerHTML = html;
        } catch (e) {
            display.innerHTML = `<span style="color:#ff6b6b;">${this.escapeHtml(e.message)}</span>`;
        }
    }

    async loadStaleEvents() {
        if (!this.currentRecording) return;
        const container = document.getElementById('stale-events-table');
        const panel = document.getElementById('chain-stale-events');
        if (!container || !panel) return;
        panel.style.display = 'block';
        container.innerHTML = '<em style="color:#888;">Loading stale events…</em>';
        try {
            const resp = await fetch(
                `/api/recording/${this.currentRecording}/stale-propagation`
            );
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            const data = await resp.json();
            // Filter out stale events caused by known-benign reasons (e.g. left_lane_low_visibility).
            const events = (data.events || []).filter(
                ev => !BENIGN_STALE_REASONS.has(ev.stale_reason || '')
            );
            if (events.length === 0) {
                container.innerHTML = '<em style="color:#888;">No stale propagation events detected.</em>';
                return;
            }
            let html = '<table class="stale-events-table"><thead><tr>' +
                '<th>Start Frame</th><th>Duration</th><th>Traj Lag</th>' +
                '<th>Ctrl Lag</th><th>Max Traj Δ</th><th>Max Ctrl Δ</th><th></th>' +
                '</tr></thead><tbody>';
            for (const ev of events) {
                html += `<tr>
                    <td>${ev.stale_start_frame}</td>
                    <td>${ev.stale_duration}f</td>
                    <td>${ev.trajectory_lag_frames}f</td>
                    <td>${ev.control_lag_frames}f</td>
                    <td>${ev.max_trajectory_delta.toFixed(3)}</td>
                    <td>${ev.max_control_delta.toFixed(3)}</td>
                    <td><button class="btn-tiny" onclick="visualizer.goToFrame(${ev.stale_start_frame})">→</button></td>
                </tr>`;
            }
            html += '</tbody></table>';
            container.innerHTML = html;
        } catch (e) {
            container.innerHTML = `<span style="color:#ff6b6b;">${this.escapeHtml(e.message)}</span>`;
        }
    }

    async loadTrajectoryDegradationEvents() {
        if (!this.currentRecording) return;
        const container = document.getElementById('traj-events-table');
        const panel = document.getElementById('chain-traj-events');
        if (!container || !panel) return;
        panel.style.display = 'block';
        container.innerHTML = '<em style="color:#888;">Loading trajectory events…</em>';
        const FLAG_LABELS = {
            ref_rate_clamped:    'Rate clamped',
            ref_error_high:      'Ref error high',
            lookahead_out_of_range: 'Lookahead OOR',
            unknown:             '—',
        };
        try {
            const resp = await fetch(
                `/api/recording/${this.currentRecording}/trajectory-degradation`
            );
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            const data = await resp.json();
            if (!data.events || data.events.length === 0) {
                container.innerHTML = '<em style="color:#888;">No trajectory degradation events detected.</em>';
                return;
            }
            let html = '<table class="stale-events-table"><thead><tr>' +
                '<th>Start Frame</th><th>Duration</th><th>Flag</th>' +
                '<th>Traj Lag</th><th>Ctrl Lag</th><th>Max Traj Δ</th><th>Max Ctrl Δ</th><th></th>' +
                '</tr></thead><tbody>';
            for (const ev of data.events) {
                const flagLabel = FLAG_LABELS[ev.primary_flag] || this.escapeHtml(ev.primary_flag);
                html += `<tr>
                    <td>${ev.traj_start_frame}</td>
                    <td>${ev.traj_duration}f</td>
                    <td style="color:#90caf9;">${flagLabel}</td>
                    <td>${ev.traj_lag_frames}f</td>
                    <td>${ev.control_lag_frames}f</td>
                    <td>${ev.max_traj_delta.toFixed(3)}</td>
                    <td>${ev.max_control_delta.toFixed(3)}</td>
                    <td><button class="btn-tiny" onclick="visualizer.goToFrame(${ev.traj_start_frame})">→</button></td>
                </tr>`;
            }
            html += '</tbody></table>';
            container.innerHTML = html;
        } catch (e) {
            container.innerHTML = `<span style="color:#ff6b6b;">${this.escapeHtml(e.message)}</span>`;
        }
    }

    // ═══════════════════════════════════════════════════════════════════════════
    // Cadence breakdown (wait_input vs pipeline, queue, recommendations)
    // ═══════════════════════════════════════════════════════════════════════════

    renderCadenceBreakdownHtml(data) {
        const fmt = (v, d = 2) => (v == null || !Number.isFinite(Number(v)) ? 'N/A' : Number(v).toFixed(d));
        const sev = data.severe || {};
        const rates = data.rates_hz || {};
        const avail = data.availability || {};
        let warnHtml = '';
        if (Array.isArray(data.warnings) && data.warnings.length) {
            warnHtml = `<div style="background:#3e2723;padding:0.75rem;border-radius:8px;margin-bottom:1rem;border-left:4px solid #ff9800;">
                <strong>Warnings</strong><ul style="margin:0.5rem 0 0 1rem;">${data.warnings.map(w => `<li>${this.escapeHtml(w)}</li>`).join('')}</ul></div>`;
        }
        let availRows = Object.entries(avail).map(([k, v]) =>
            `<tr><td>${this.escapeHtml(k)}</td><td style="color:${v ? '#4caf50' : '#888'}">${v ? 'yes' : 'no'}</td></tr>`).join('');
        let statsRows = '';
        const statsAll = data.stats_all || {};
        for (const [name, st] of Object.entries(statsAll)) {
            if (!st || !st.count) continue;
            statsRows += `<tr><td>${this.escapeHtml(name)}</td><td>${st.count}</td><td>${fmt(st.p50)}</td><td>${fmt(st.p95)}</td><td>${fmt(st.max)}</td></tr>`;
        }
        const recs = data.recommendations || [];
        const recHtml = recs.length
            ? `<ul style="margin:0.5rem 0 0 1rem;">${recs.map(r => {
                const col = r.severity === 'alert' ? '#ff6b6b' : r.severity === 'warn' ? '#ff9800' : '#9e9e9e';
                return `<li style="color:${col};margin-bottom:0.35rem;"><strong>${this.escapeHtml(r.code)}</strong> — ${this.escapeHtml(r.detail)}</li>`;
            }).join('')}</ul>`
            : '<p style="color:#888;">No recommendations.</p>';
        const corr = data.correlation_hints || {};
        let corrTxt = '';
        if (corr.pearson_wait_vs_wall_severe != null) {
            corrTxt = `<tr><td>Pearson(wait, wall | severe)</td><td>${fmt(corr.pearson_wait_vs_wall_severe, 4)}</td></tr>`;
        }
        return `
            ${warnHtml}
            <div style="background:#2a2a2a;padding:1rem;border-radius:8px;margin-bottom:1rem;border-left:4px solid #4a90e2;">
                <h3 style="margin:0 0 0.75rem;color:#e0e0e0;">Cadence health</h3>
                <table class="data-table">
                    <tr><td>Frames</td><td>${data.frame_count ?? '—'}</td></tr>
                    <tr><td>Sync policy</td><td>${this.escapeHtml(String(data.sync_policy || '—'))}</td></tr>
                    <tr><td>Mean control rate</td><td>${rates.control_mean != null ? fmt(rates.control_mean, 2) + ' Hz' : 'N/A'} (target ${fmt(data.target_hz, 1)} Hz)</td></tr>
                    <tr><td>Loop period p50 / p95 (ms)</td><td>${fmt(rates.control_p50_ms)} / ${fmt(rates.control_p95_ms)}</td></tr>
                    <tr><td>Severe (&gt; ${fmt(data.severe_ms_threshold, 0)} ms)</td><td>${fmt((sev.rate || 0) * 100, 2)}% (${sev.count ?? '—'} / ${sev.denom ?? '—'})</td></tr>
                    ${corrTxt}
                </table>
                ${data.headroom_hint ? `<p style="color:#9ccc65;margin-top:0.75rem;">${this.escapeHtml(data.headroom_hint)}</p>` : ''}
            </div>
            <div style="background:#2a2a2a;padding:1rem;border-radius:8px;margin-bottom:1rem;">
                <h4 style="margin:0 0 0.5rem;color:#bdbdbd;">Dataset availability</h4>
                <table class="data-table"><tbody>${availRows}</tbody></table>
            </div>
            <div style="background:#2a2a2a;padding:1rem;border-radius:8px;margin-bottom:1rem;">
                <h4 style="margin:0 0 0.5rem;color:#bdbdbd;">Stats (all frames)</h4>
                <table class="data-table"><thead><tr><th>Metric</th><th>n</th><th>p50</th><th>p95</th><th>max</th></tr></thead><tbody>${statsRows}</tbody></table>
                <p style="color:#888;font-size:0.8rem;margin:0.5rem 0 0;">stream_front_unity_dt_ms = camera timestamp minus Unity time (lag), not frame Δt. Use unity_render_frame_dt_ms for render cadence.</p>
            </div>
            <div style="background:#2a2a2a;padding:1rem;border-radius:8px;">
                <h4 style="margin:0 0 0.5rem;color:#bdbdbd;">Recommendations</h4>
                ${recHtml}
            </div>`;
    }

    async loadCadenceBreakdown() {
        if (!this.currentRecording) return;
        const content = document.getElementById('cadence-content');
        if (!content) return;
        const analyzeToFailure = document.getElementById('analyze-to-failure')?.checked;
        content.innerHTML = '<p style="color:#888;text-align:center;padding:2rem;">Loading cadence breakdown…</p>';
        try {
            const params = new URLSearchParams();
            if (analyzeToFailure) params.set('pre_failure_only', 'true');
            const q = params.toString();
            const url = philvizRecordingApiUrl(
                `/recording/${encodeURIComponent(this.currentRecording)}/cadence-breakdown${q ? `?${q}` : ''}`
            );
            const response = await fetch(url);
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const data = await response.json();
            if (data.error) {
                content.innerHTML = `<p style="color:#ff6b6b;padding:1rem;">${this.escapeHtml(data.error)}</p>`;
                return;
            }
            content.innerHTML = this.renderCadenceBreakdownHtml(data);
        } catch (e) {
            content.innerHTML = `<p style="color:#ff6b6b;">Error: ${this.escapeHtml(e.message)}</p>`;
        }
    }

    // ═══════════════════════════════════════════════════════════════════════════
    // Phase 5 — Triage Report
    // ═══════════════════════════════════════════════════════════════════════════

    async loadTriage() {
        if (!this.currentRecording) return;
        const content = document.getElementById('triage-content');
        if (!content) return;
        content.innerHTML = '<p style="color:#888;text-align:center;padding:2rem;">Generating triage report…</p>';
        try {
            const response = await fetch(`/api/recording/${this.currentRecording}/triage-report`);
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const data = await response.json();
            if (data.error) {
                content.innerHTML = `<p style="color:#ff6b6b;padding:1rem;">${this.escapeHtml(data.error)}</p>`;
                return;
            }
            content.innerHTML = this.renderTriageHtml(data);
            this._drawAttributionPie(data.attribution);
            this._wireTriageExport(data);
        } catch (e) {
            content.innerHTML = `<p style="color:#ff6b6b;">Error: ${this.escapeHtml(e.message)}</p>`;
        }
    }

    // ── MPC Pipeline Tab ────────────────────────────────────────────────────

    async loadMpcPipeline() {
        if (!this.currentRecording) return;
        const content = document.getElementById('mpc-pipeline-content');
        if (!content) return;
        content.innerHTML = '<p style="color:#888;text-align:center;padding:2rem;">Loading MPC pipeline diagnostics…</p>';
        try {
            const response = await fetch(`/api/recording/${this.currentRecording}/mpc-pipeline`);
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const data = await response.json();
            if (data.error) {
                content.innerHTML = `<p style="color:#ff6b6b;padding:1rem;">${this.escapeHtml(data.error)}</p>`;
                return;
            }
            if (!data.has_mpc) {
                content.innerHTML = '<p style="color:#888;text-align:center;padding:2rem;">PP-only recording — MPC was not active. Switch to an MPC-enabled recording (highway or mixed_radius).</p>';
                return;
            }
            content.innerHTML = this.renderMpcPipelineHtml(data);
        } catch (e) {
            content.innerHTML = `<p style="color:#ff6b6b;">Error: ${this.escapeHtml(e.message)}</p>`;
        }
    }

    renderMpcPipelineHtml(data) {
        const { card1, card2, card3, card4 } = data;
        const pct = v => (v == null ? 'N/A' : (v * 100).toFixed(1) + '%');
        const fmt = (v, d = 3) => (v == null ? 'N/A' : v.toFixed(d));
        const gate = (pass, yes = 'PASS', no = 'FAIL') => pass == null ? ''
            : `<span style="color:${pass ? '#4caf50' : '#f44336'};font-weight:bold;margin-left:0.4rem;">[${pass ? yes : no}]</span>`;

        // Card 1 — Regime Health
        const c1 = card1;
        const deltaColor = c1.transition_delta_gate_pass ? '#4caf50' : '#f44336';
        let transTable = '';
        if (c1.transitions && c1.transitions.length) {
            transTable = `<table class="data-table" style="margin-top:0.5rem;font-size:0.8rem;">
                <tr><th>Frame</th><th>Direction</th><th>|ΔSteering|</th><th>Blend Weight</th></tr>
                ${c1.transitions.slice(0, 10).map(t =>
                    `<tr><td>${t.frame}</td><td>${this.escapeHtml(t.direction)}</td>
                     <td style="color:${t.delta_steering > 0.05 ? '#f44336' : '#4caf50'}">${fmt(t.delta_steering, 4)}</td>
                     <td>${fmt(t.blend_weight, 3)}</td></tr>`).join('')}
                </table>`;
        }

        const card1Html = `
            <div style="background:#2a2a2a;border-radius:8px;padding:1rem;margin-bottom:1rem;">
                <h4 style="margin:0 0 0.75rem;color:#e0e0e0;">Card 1 — Regime Health</h4>
                <table class="data-table">
                    <tr><td>PP frames</td><td>${c1.pp_frames} / ${c1.total_frames} (${pct(c1.pp_rate)})</td></tr>
                    <tr><td>MPC frames</td><td>${c1.mpc_frames} / ${c1.total_frames} (${pct(c1.mpc_rate)})
                        ${c1.blend_frames ? `<small style="color:#888"> [${c1.blend_frames} ramping]</small>` : ''}</td></tr>
                    <tr><td>PP→MPC transitions</td><td>${c1.pp_to_mpc_count}</td></tr>
                    <tr><td>MPC→PP transitions</td><td>${c1.mpc_to_pp_count}</td></tr>
                    <tr><td>Max |ΔSteering| at transition</td>
                        <td style="color:${deltaColor}">${fmt(c1.max_steering_delta_at_transition, 4)}
                        ${gate(c1.transition_delta_gate_pass)}</td></tr>
                    <tr><td>MPC activation speed (P50 / P95)</td>
                        <td>${fmt(c1.mpc_activation_speed_median, 1)} m/s / ${fmt(c1.mpc_activation_speed_p95, 1)} m/s</td></tr>
                </table>
                ${transTable}
            </div>`;

        // Card 2 — Pipeline Fix Status
        const c2 = card2 || {};
        const rlColor = c2.rate_limiter_gate === 'green' ? '#4caf50' : c2.rate_limiter_gate === 'yellow' ? '#ff9800' : '#f44336';
        const card2Html = `
            <div style="background:#2a2a2a;border-radius:8px;padding:1rem;margin-bottom:1rem;">
                <h4 style="margin:0 0 0.75rem;color:#e0e0e0;">Card 2 — Pipeline Fix Status (Phase 2.8)</h4>
                <table class="data-table">
                    <tr><td><b>2.8.1</b> Recovery suppressed on MPC frames</td>
                        <td>${c2.recovery_suppressed_n != null ? c2.recovery_suppressed_n : 'N/A'} frames (${pct(c2.recovery_suppressed_rate)})</td></tr>
                    <tr><td><b>2.8.2</b> Steering feedback error P50 / P95 / MAX</td>
                        <td>${fmt(c2.feedback_error_p50)} / ${fmt(c2.feedback_error_p95)} / ${fmt(c2.feedback_error_max)}
                        ${gate(c2.feedback_error_gate_pass)}</td></tr>
                    <tr><td><b>2.8.3</b> Rate limiter activations</td>
                        <td style="color:${rlColor}">
                            ${c2.rate_limiter_activations != null ? c2.rate_limiter_activations : 'N/A'} frames (${pct(c2.rate_limiter_rate)})
                            [${c2.rate_limiter_gate || 'N/A'}]</td></tr>
                    <tr><td><b>2.8.4</b> Smith correction |pred−raw| P50 / P95</td>
                        <td>${fmt(c2.smith_delta_p50)}m / ${fmt(c2.smith_delta_p95)}m</td></tr>
                    <tr><td><b>2.8.4</b> Delay frames used P50</td>
                        <td>${c2.smith_delay_frames_p50 != null ? c2.smith_delay_frames_p50 + ' fr' : 'N/A'}</td></tr>
                </table>
            </div>`;

        // Card 3 — MPC State Quality
        const c3 = card3 || {};
        const card3Html = `
            <div style="background:#2a2a2a;border-radius:8px;padding:1rem;margin-bottom:1rem;">
                <h4 style="margin:0 0 0.75rem;color:#e0e0e0;">Card 3 — MPC State Quality</h4>
                <table class="data-table">
                    <tr><th></th><th>P50</th><th>P95</th><th>MAX</th></tr>
                    <tr><td>mpc_e_lat (m)</td>
                        <td>${fmt(c3.e_lat_p50)}</td><td>${fmt(c3.e_lat_p95)}</td><td>${fmt(c3.e_lat_max)}</td></tr>
                    <tr><td>mpc_e_heading (rad)</td>
                        <td>${fmt(c3.e_heading_p50)}</td><td>${fmt(c3.e_heading_p95)}</td><td>${fmt(c3.e_heading_max)}</td></tr>
                    <tr><td>solve_time (ms)</td>
                        <td>${fmt(c3.solve_time_p50, 2)}</td>
                        <td>${fmt(c3.solve_time_p95, 2)}</td>
                        <td>${fmt(c3.solve_time_max, 2)} ${gate(c3.solve_time_gate_pass)}</td></tr>
                    <tr><td>Fallback rate</td><td colspan="3">${pct(c3.fallback_rate)}</td></tr>
                </table>
            </div>`;

        // Card 4 — Severe Frame Inspector
        const c4 = card4 || {};
        let sfRows = '';
        if (c4.severe_frames && c4.severe_frames.length) {
            sfRows = c4.severe_frames.map(sf => {
                const elColor = Math.abs(sf.e_lat) > 1.0 ? '#f44336' : Math.abs(sf.e_lat) > 0.5 ? '#ff9800' : '#e0e0e0';
                return `<tr>
                    <td><a href="#" onclick="window.visualizer.jumpToFrame(${sf.frame});return false;" style="color:#64b5f6;">${sf.frame}</a></td>
                    <td style="color:${elColor}">${sf.e_lat.toFixed(3)}</td>
                    <td>${sf.e_heading.toFixed(3)}</td>
                    <td>${sf.speed.toFixed(1)}</td>
                    <td>${sf.kappa.toFixed(4)}</td>
                    <td>${sf.recovery_suppressed == null ? '?' : sf.recovery_suppressed ? '<span style="color:#ff9800">Y</span>' : 'N'}</td>
                    <td>${sf.rate_limiter_active == null ? '?' : sf.rate_limiter_active ? '<span style="color:#ff9800">Y</span>' : 'N'}</td>
                    <td>${fmt(sf.smith_delta, 4)}</td>
                </tr>`;
            }).join('');
        } else {
            sfRows = '<tr><td colspan="8" style="color:#888;text-align:center;">No MPC frames</td></tr>';
        }
        const card4Html = `
            <div style="background:#2a2a2a;border-radius:8px;padding:1rem;margin-bottom:1rem;">
                <h4 style="margin:0 0 0.75rem;color:#e0e0e0;">Card 4 — Top-10 Worst MPC Frames by |mpc_e_lat|</h4>
                <p style="font-size:0.8rem;color:#888;margin:0 0 0.5rem;">Click frame number to jump to it in the viewer.</p>
                <table class="data-table" style="font-size:0.8rem;">
                    <tr><th>Frame</th><th>e_lat (m)</th><th>e_hdg (r)</th><th>spd (m/s)</th><th>kappa</th><th>RecSup</th><th>RtLim</th><th>SmithΔ</th></tr>
                    ${sfRows}
                </table>
            </div>`;

        return `<div style="padding:1rem;">${card1Html}${card2Html}${card3Html}${card4Html}</div>`;
    }

    renderTriageHtml(data) {
        const { attribution, overall_health, matched_patterns, action_checklist,
                recording_id, total_frames, stale_event_count } = data;
        const healthPct = (overall_health * 100).toFixed(1);
        const healthColor = overall_health > 0.8 ? '#4caf50' : overall_health > 0.6 ? '#ff9800' : '#f44336';
        const sevColor = { measurement: '#ba68c8', safety: '#f44336', instability: '#ff9800', comfort: '#4caf50' };

        // Tab suggestions per pattern — ordered by most useful first.
        const PATTERN_TABS = {
            safety_ool_event:         [['chain', 'Chain'], ['layers', 'Layers']],
            perc_stale_cascade:       [['chain', 'Chain'], ['perception', 'Perception']],
            perc_low_confidence:      [['perception', 'Perception'], ['layers', 'Layers']],
            perc_single_lane_only:    [['perception', 'Perception'], ['chain', 'Chain']],
            traj_ref_rate_clamped:    [['chain', 'Chain'], ['trajectory', 'Trajectory']],
            traj_overcorrection:      [['chain', 'Chain'], ['trajectory', 'Trajectory']],
            traj_short_lookahead:     [['trajectory', 'Trajectory'], ['diagnostics', 'Diagnostics']],
            ctrl_jerk_spike:          [['control', 'Control'], ['diagnostics', 'Diagnostics']],
            ctrl_throttle_surge:      [['control', 'Control']],
            ctrl_steering_jerk:       [['control', 'Control']],
            ctrl_lateral_oscillation: [['control', 'Control'], ['chain', 'Chain']],
            traj_curvature_error:     [['trajectory', 'Trajectory'], ['perception', 'Perception']],
        };

        let patternsHtml = '';
        if (!matched_patterns || !matched_patterns.length) {
            patternsHtml = '<p style="color:#4caf50;padding:0.5rem;">✓ No significant failure patterns detected.</p>';
        } else {
            patternsHtml = '<table class="triage-pattern-table"><thead><tr>' +
                '<th>Pattern</th><th>Severity</th><th>Frames</th>' +
                '<th>Code Pointer</th><th>Config Lever</th><th>Diagnose in</th><th></th>' +
                '</tr></thead><tbody>';
            for (const pat of matched_patterns) {
                const tabLinks = (PATTERN_TABS[pat.pattern_id] || [])
                    .map(([tab, label]) =>
                        `<button class="btn-tiny" style="margin:1px 2px;" ` +
                        `onclick="window.visualizer.switchTab('${tab}')" ` +
                        `title="Go to ${label} tab">${label}</button>`)
                    .join('');
                patternsHtml += `<tr title="${this.escapeHtml(pat.fix_hint)}">
                    <td>${this.escapeHtml(pat.name)}</td>
                    <td><span class="sev-badge" style="color:${sevColor[pat.severity]||'#ccc'};">${pat.severity}</span></td>
                    <td>${pat.occurrences} (${(pat.pct_of_recording * 100).toFixed(1)}%)</td>
                    <td class="code-pointer">${this.escapeHtml(pat.code_pointer)}</td>
                    <td class="config-lever">${this.escapeHtml(pat.config_lever)}</td>
                    <td style="white-space:nowrap;">${tabLinks}</td>
                    <td>${pat.example_frames && pat.example_frames.length ?
                        `<button class="btn-tiny" onclick="visualizer.goToFrame(${pat.example_frames[0]})">→</button>` :
                        ''}</td>
                </tr>`;
            }
            patternsHtml += '</tbody></table>';
        }

        const checklistHtml = (action_checklist || []).map(item =>
            `<li><label><input type="checkbox"> ${this.escapeHtml(item)}</label></li>`
        ).join('');

        const staleNote = stale_event_count > 0
            ? `<span style="color:#ff9800;font-size:0.85em;"> · ${stale_event_count} stale propagation event(s) — see Chain tab</span>`
            : '';

        return `
            <div class="triage-container">
                <div class="triage-header">
                    <h3 style="margin:0;">Triage — ${this.escapeHtml(recording_id)}</h3>
                    <span style="color:#888;font-size:0.85em;">${total_frames} frames${staleNote}</span>
                    <button id="triage-export-btn" class="btn btn-secondary" style="margin-left:auto;font-size:0.82em;">Export JSON</button>
                </div>

                <div class="triage-top-row">
                    <div class="triage-attribution">
                        <h4 style="margin:0 0 0.5rem 0;">Error Attribution</h4>
                        <canvas id="attribution-pie" width="180" height="180"></canvas>
                        <div class="attribution-legend">
                            <span style="color:#7ecfff;">■ Perception ${((attribution.perception||0) * 100).toFixed(0)}%</span>
                            <span style="color:#a8e6a3;">■ Trajectory ${((attribution.trajectory||0) * 100).toFixed(0)}%</span>
                            <span style="color:#f0b27a;">■ Control ${((attribution.control||0) * 100).toFixed(0)}%</span>
                        </div>
                    </div>
                    <div class="triage-health">
                        <h4 style="margin:0 0 0.5rem 0;">Overall Health</h4>
                        <div class="health-meter">
                            <div class="health-bar" style="width:${healthPct}%;background:${healthColor};"></div>
                        </div>
                        <span class="health-value" style="color:${healthColor};">${healthPct}%</span>
                    </div>
                </div>

                <h4>Detected Patterns (${(matched_patterns||[]).length})</h4>
                ${patternsHtml}

                <h4 style="margin-top:1rem;">Recommended Actions</h4>
                <ul class="triage-checklist">${checklistHtml || '<li style="color:#888;">No actions required.</li>'}</ul>
            </div>`;
    }

    _drawAttributionPie(attribution) {
        const canvas = document.getElementById('attribution-pie');
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        const cx = 90, cy = 90, r = 75;
        const colors = { perception: '#7ecfff', trajectory: '#a8e6a3', control: '#f0b27a' };
        let startAngle = -Math.PI / 2;
        ctx.clearRect(0, 0, 180, 180);
        for (const [layer, fraction] of Object.entries(attribution)) {
            if (!fraction) continue;
            const sliceAngle = fraction * 2 * Math.PI;
            ctx.beginPath();
            ctx.moveTo(cx, cy);
            ctx.arc(cx, cy, r, startAngle, startAngle + sliceAngle);
            ctx.closePath();
            ctx.fillStyle = colors[layer] || '#888';
            ctx.fill();
            ctx.strokeStyle = '#111';
            ctx.lineWidth = 1;
            ctx.stroke();
            startAngle += sliceAngle;
        }
    }

    _wireTriageExport(data) {
        const btn = document.getElementById('triage-export-btn');
        if (!btn) return;
        btn.onclick = () => {
            const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `triage_${data.recording_id}.json`;
            a.click();
            URL.revokeObjectURL(url);
        };
    }

    async loadImage(imageDataUrl, canvasId = 'camera-canvas', requestId = null, requestRecording = null) {
        return new Promise((resolve, reject) => {
            if (!imageDataUrl || typeof imageDataUrl !== 'string') {
                reject(new Error(`Invalid image payload for ${canvasId}`));
                return;
            }
            const isBlobUrl = imageDataUrl.startsWith('blob:');
            const releaseBlobUrl = () => {
                if (isBlobUrl) {
                    try { URL.revokeObjectURL(imageDataUrl); } catch (_) {}
                }
            };
            const img = new Image();
            img.onload = () => {
                if (
                    requestId !== null &&
                    (requestId !== this.frameLoadRequestId || requestRecording !== this.currentRecording)
                ) {
                    releaseBlobUrl();
                    resolve(false);
                    return;
                }
                const canvas = document.getElementById(canvasId);
                if (!canvas) {
                    releaseBlobUrl();
                    resolve(false);
                    return;
                }
                const ctx = canvas.getContext('2d');
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                ctx.drawImage(img, 0, 0);
                this.currentImage = img;
                if (canvasId === 'topdown-canvas') {
                    this.currentTopdownImage = img;
                }
                releaseBlobUrl();
                resolve(true);
            };
            img.onerror = () => {
                releaseBlobUrl();
                reject(new Error(`Image decode failed for ${canvasId}`));
            };
            img.src = imageDataUrl;
        });
    }

    clearCanvas(canvasId) {
        const canvas = document.getElementById(canvasId);
        if (!canvas) {
            return;
        }
        const ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, canvas.width, canvas.height);
    }

    setTopdownAvailability(isAvailable) {
        const topdownContainer = document.getElementById('topdown-container');
        const quickPanelTitle = document.querySelector('.quick-debug-panel h3');
        if (!topdownContainer) {
            return;
        }
        if (isAvailable) {
            topdownContainer.style.display = '';
            if (quickPanelTitle) {
                quickPanelTitle.textContent = 'Quick Chart Focus';
            }
        } else {
            topdownContainer.style.display = 'none';
            if (quickPanelTitle) {
                const recType = this.currentRecordingMeta?.recording_type || 'unknown';
                quickPanelTitle.textContent = `Quick Chart Focus (Top-Down unavailable: ${this.humanizeRecordingType(recType)})`;
            }
        }
    }

    updateDataPanel() {
        if (!this.currentFrameData) return;

        // Keep overlay redraw resilient: one panel failure should not block frame rendering.
        const safeUpdate = (label, fn) => {
            try {
                fn();
            } catch (error) {
                console.error(`Error updating ${label} panel:`, error);
            }
        };

        // Update all tabs (including "All Data" tab).
        safeUpdate('perception', () => this.updatePerceptionData());
        safeUpdate('chain', () => this.updateChainData());
        safeUpdate('trajectory', () => this.updateTrajectoryData());
        safeUpdate('projection', () => this.updateProjectionData());
        safeUpdate('control', () => this.updateControlData());
        safeUpdate('vehicle', () => this.updateVehicleData());
        safeUpdate('ground_truth', () => this.updateGroundTruthData());
    }

    quatMultiply(a, b) {
        return [
            a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
            a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
            a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
            a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]
        ];
    }

    quatRotateVec(v, q) {
        const vq = [v.x, v.y, v.z, 0];
        const qConj = [-q[0], -q[1], -q[2], q[3]];
        const res = this.quatMultiply(this.quatMultiply(q, vq), qConj);
        return { x: res[0], y: res[1], z: res[2] };
    }

    projectTrajectoryToImage(trajPoints) {
        if (!this.currentFrameData || !this.currentFrameData.vehicle) {
            return null;
        }
        const vehicle = this.currentFrameData.vehicle;
        if (!vehicle.rotation || !vehicle.position) {
            return null;
        }
        if (vehicle.camera_pos_x === null || vehicle.camera_forward_x === null) {
            return null;
        }

        const q = vehicle.rotation;
        if (!Array.isArray(q) || q.length < 4) {
            return null;
        }
        // camera_pos_y is vehicle-relative height (~1.4m above car body), not world Y.
        // Add road_center_at_car_y (world elevation of road at vehicle) to get true world Y.
        // Backward-compatible: on flat tracks road_center_at_car_y ≈ 0.
        const camPosWorld = {
            x: vehicle.camera_pos_x,
            y: (vehicle.camera_pos_y || 0) + (vehicle.road_center_at_car_y || 0),
            z: vehicle.camera_pos_z
        };
        const vehPosWorld = {
            x: vehicle.position[0],
            y: vehicle.position[1],
            z: vehicle.position[2]
        };
        const camForwardWorld = {
            x: vehicle.camera_forward_x,
            y: vehicle.camera_forward_y,
            z: vehicle.camera_forward_z
        };

        // Build camera basis in WORLD frame and project world points into camera frame.
        // Trajectory points are in vehicle frame: x=right, y=forward on road plane.
        const forwardNorm = Math.hypot(camForwardWorld.x, camForwardWorld.y, camForwardWorld.z) || 1.0;
        const forward = {
            x: camForwardWorld.x / forwardNorm,
            y: camForwardWorld.y / forwardNorm,
            z: camForwardWorld.z / forwardNorm
        };

        // Unity world up is +Y. Build right-handed camera basis in world frame.
        const worldUp = { x: 0, y: 1, z: 0 };
        // Right = up x forward (not forward x up), otherwise X can be mirrored.
        const right = {
            x: worldUp.y * forward.z - worldUp.z * forward.y,
            y: worldUp.z * forward.x - worldUp.x * forward.z,
            z: worldUp.x * forward.y - worldUp.y * forward.x
        };
        const rightNorm = Math.hypot(right.x, right.y, right.z) || 1.0;
        right.x /= rightNorm;
        right.y /= rightNorm;
        right.z /= rightNorm;
        // Up = forward x right to keep basis orthonormal.
        const up = {
            x: forward.y * right.z - forward.z * right.y,
            y: forward.z * right.x - forward.x * right.z,
            z: forward.x * right.y - forward.y * right.x
        };

        const width = this.overlayRenderer.imageWidth;
        const height = this.overlayRenderer.imageHeight;
        const cx = width / 2.0;
        const cy = height / 2.0;
        const hfov = vehicle.camera_horizontal_fov && vehicle.camera_horizontal_fov > 0
            ? vehicle.camera_horizontal_fov
            : this.overlayRenderer.cameraFov;
        const vfov = vehicle.camera_field_of_view && vehicle.camera_field_of_view > 0
            ? vehicle.camera_field_of_view
            : (2.0 * Math.atan(Math.tan((hfov * Math.PI) / 360.0) * (height / width)) * (180 / Math.PI));

        const fx = (width / 2.0) / Math.tan((hfov * Math.PI) / 360.0);
        const fy = (height / 2.0) / Math.tan((vfov * Math.PI) / 360.0);

        const vehForwardRaw = this.quatRotateVec({ x: 0, y: 0, z: 1 }, q);
        const vehRightRaw = this.quatRotateVec({ x: 1, y: 0, z: 0 }, q);
        const forward2DNorm = Math.hypot(vehForwardRaw.x, vehForwardRaw.z) || 1.0;
        const vehForward2D = {
            x: vehForwardRaw.x / forward2DNorm,
            y: 0.0,
            z: vehForwardRaw.z / forward2DNorm
        };
        let vehRight2DNorm = Math.hypot(vehRightRaw.x, vehRightRaw.z);
        let vehRight2D;
        if (vehRight2DNorm < 1e-6) {
            // Fallback right vector derived from flattened forward vector.
            vehRight2D = {
                x: vehForward2D.z,
                y: 0.0,
                z: -vehForward2D.x
            };
            vehRight2DNorm = Math.hypot(vehRight2D.x, vehRight2D.z) || 1.0;
            vehRight2D.x /= vehRight2DNorm;
            vehRight2D.z /= vehRight2DNorm;
        } else {
            vehRight2D = {
                x: vehRightRaw.x / vehRight2DNorm,
                y: 0.0,
                z: vehRightRaw.z / vehRight2DNorm
            };
        }
        const groundY = Number.isFinite(Number(vehicle.road_center_at_car_y))
            ? Number(vehicle.road_center_at_car_y)
            : (Number.isFinite(Number(vehPosWorld.y)) ? Number(vehPosWorld.y) : 0.0);
        const localToWorldGround = (xLocal, yLocal) => {
            const yForward = Number.isFinite(Number(yLocal)) ? Number(yLocal) : 0.0;
            const blendDen = Math.max(1e-3, Number(this.projectionNearFieldBlendDistanceMeters) || 10.0);
            const nearWeightRaw = Math.max(0.0, Math.min(1.0, 1.0 - (Math.max(0.0, yForward) / blendDen)));
            const nearWeight = this.projectionNearFieldBlendEnabled ? nearWeightRaw : 0.0;
            const blendedGroundY = groundY + ((Number(this.projectionNearFieldGroundYOffsetMeters) || 0.0) * nearWeight);
            return {
                x: vehPosWorld.x + (vehRight2D.x * xLocal) + (vehForward2D.x * yForward),
                y: blendedGroundY,
                z: vehPosWorld.z + (vehRight2D.z * xLocal) + (vehForward2D.z * yForward)
            };
        };

        const points = [];
        let sanityProjectedRightPx = null;
        let sanityProjectedLeftPx = null;
        let firstVisibleSrcY = null;
        for (const point of trajPoints) {
            if (point.y < 0) {
                continue;
            }
            const localX = Number(point.x);
            const localY = Number(point.y);
            if (!Number.isFinite(localX) || !Number.isFinite(localY)) {
                continue;
            }
            // Keep overlays on road plane: ignore body pitch/roll when mapping local x/y to world.
            const worldPoint = localToWorldGround(localX, localY);
            const p = {
                x: worldPoint.x - camPosWorld.x,
                y: worldPoint.y - camPosWorld.y,
                z: worldPoint.z - camPosWorld.z
            };
            const xCam = p.x * right.x + p.y * right.y + p.z * right.z;
            const yCam = p.x * up.x + p.y * up.y + p.z * up.z;
            const zCam = p.x * forward.x + p.y * forward.y + p.z * forward.z;
            if (zCam <= 0.1) {
                continue;
            }
            const xImg = cx + (xCam / zCam) * fx;
            const yImg = cy - (yCam / zCam) * fy;
            points.push({ x: xImg, y: yImg, srcX: Number(point.x), srcY: Number(point.y) });
            if (firstVisibleSrcY === null) {
                firstVisibleSrcY = Number(point.y);
            }
        }

        // Projection sanity check: at the same forward distance, +x should land right of -x.
        // This catches accidental handedness/sign flips in camera basis.
        const sanityDistance = 8.0;
        const sanityOffset = 1.0;
        const sanityProject = (xLocal, zLocal) => {
            const worldPoint = localToWorldGround(xLocal, zLocal);
            const p = {
                x: worldPoint.x - camPosWorld.x,
                y: worldPoint.y - camPosWorld.y,
                z: worldPoint.z - camPosWorld.z
            };
            const xCam = p.x * right.x + p.y * right.y + p.z * right.z;
            const yCam = p.x * up.x + p.y * up.y + p.z * up.z;
            const zCam = p.x * forward.x + p.y * forward.y + p.z * forward.z;
            if (zCam <= 0.1) return null;
            return { x: cx + (xCam / zCam) * fx, y: cy - (yCam / zCam) * fy };
        };
        const sanityRight = sanityProject(+sanityOffset, sanityDistance);
        const sanityLeft = sanityProject(-sanityOffset, sanityDistance);
        if (sanityRight && sanityLeft) {
            sanityProjectedRightPx = sanityRight.x;
            sanityProjectedLeftPx = sanityLeft.x;
            if (
                this._projectionSanityLoggedFrame !== this.currentFrameIndex &&
                sanityProjectedRightPx <= sanityProjectedLeftPx
            ) {
                console.warn(
                    '[Projection sanity] possible mirrored X in main camera projection',
                    {
                        frameIndex: this.currentFrameIndex,
                        sanityProjectedRightPx,
                        sanityProjectedLeftPx
                    }
                );
                this._projectionSanityLoggedFrame = this.currentFrameIndex;
            }
        }

        points._diag = {
            main_first_visible_src_y_m: firstVisibleSrcY,
            main_mirror_sanity: (
                Number.isFinite(sanityProjectedRightPx) &&
                Number.isFinite(sanityProjectedLeftPx) &&
                sanityProjectedRightPx > sanityProjectedLeftPx
            ) ? 'ok' : 'check',
            main_nearfield_blend: this.projectionNearFieldBlendEnabled ? 'on' : 'off',
            main_nearfield_y_offset_m: Number(this.projectionNearFieldGroundYOffsetMeters),
            main_nearfield_blend_distance_m: Number(this.projectionNearFieldBlendDistanceMeters),
        };

        return points;
    }

    projectWorldPointsToImage(worldPoints) {
        if (!this.currentFrameData || !this.currentFrameData.vehicle || !Array.isArray(worldPoints)) {
            return null;
        }
        const vehicle = this.currentFrameData.vehicle;
        if (!vehicle.position || vehicle.camera_pos_x === null || vehicle.camera_forward_x === null) {
            return null;
        }
        // camera_pos_y is vehicle-relative height (~1.4m above car body), not world Y.
        // Add road_center_at_car_y (world elevation of road at vehicle) to get true world Y.
        const camPosWorld = {
            x: vehicle.camera_pos_x,
            y: (vehicle.camera_pos_y || 0) + (vehicle.road_center_at_car_y || 0),
            z: vehicle.camera_pos_z
        };
        const camForwardWorld = {
            x: vehicle.camera_forward_x,
            y: vehicle.camera_forward_y,
            z: vehicle.camera_forward_z
        };
        const forwardNorm = Math.hypot(camForwardWorld.x, camForwardWorld.y, camForwardWorld.z) || 1.0;
        const forward = {
            x: camForwardWorld.x / forwardNorm,
            y: camForwardWorld.y / forwardNorm,
            z: camForwardWorld.z / forwardNorm
        };
        const worldUp = { x: 0, y: 1, z: 0 };
        const right = {
            x: worldUp.y * forward.z - worldUp.z * forward.y,
            y: worldUp.z * forward.x - worldUp.x * forward.z,
            z: worldUp.x * forward.y - worldUp.y * forward.x
        };
        const rightNorm = Math.hypot(right.x, right.y, right.z) || 1.0;
        right.x /= rightNorm;
        right.y /= rightNorm;
        right.z /= rightNorm;
        const up = {
            x: forward.y * right.z - forward.z * right.y,
            y: forward.z * right.x - forward.x * right.z,
            z: forward.x * right.y - forward.y * right.x
        };

        const width = this.overlayRenderer.imageWidth;
        const height = this.overlayRenderer.imageHeight;
        const cx = width / 2.0;
        const cy = height / 2.0;
        const hfov = vehicle.camera_horizontal_fov && vehicle.camera_horizontal_fov > 0
            ? vehicle.camera_horizontal_fov
            : this.overlayRenderer.cameraFov;
        const vfov = vehicle.camera_field_of_view && vehicle.camera_field_of_view > 0
            ? vehicle.camera_field_of_view
            : (2.0 * Math.atan(Math.tan((hfov * Math.PI) / 360.0) * (height / width)) * (180 / Math.PI));
        const fx = (width / 2.0) / Math.tan((hfov * Math.PI) / 360.0);
        const fy = (height / 2.0) / Math.tan((vfov * Math.PI) / 360.0);

        const points = [];
        for (const point of worldPoints) {
            const wx = Number(point?.x);
            const wy = Number(point?.y);
            const wz = Number(point?.z);
            if (!Number.isFinite(wx) || !Number.isFinite(wy) || !Number.isFinite(wz)) {
                continue;
            }
            const p = {
                x: wx - camPosWorld.x,
                y: wy - camPosWorld.y,
                z: wz - camPosWorld.z
            };
            const xCam = p.x * right.x + p.y * right.y + p.z * right.z;
            const yCam = p.x * up.x + p.y * up.y + p.z * up.z;
            const zCam = p.x * forward.x + p.y * forward.y + p.z * forward.z;
            if (zCam <= 0.1) {
                points.push(null);
                continue;
            }
            const xImg = cx + (xCam / zCam) * fx;
            const yImg = cy - (yCam / zCam) * fy;
            points.push({ x: xImg, y: yImg });
        }
        return points;
    }

    getDisplayTrajectoryPoints(trajPoints) {
        if (!Array.isArray(trajPoints) || trajPoints.length === 0) return [];
        const plannerOnly = Boolean(document.getElementById('toggle-planner-only-trajectory')?.checked);
        if (!plannerOnly || trajPoints.length < 2) return trajPoints;
        const rp = this.currentFrameData?.trajectory?.reference_point;
        if (!rp || !Number.isFinite(Number(rp.x)) || !Number.isFinite(Number(rp.y))) {
            return trajPoints;
        }
        const p0 = trajPoints[0];
        const p0x = Number(p0?.x);
        const p0y = Number(p0?.y);
        if (!Number.isFinite(p0x) || !Number.isFinite(p0y)) {
            return trajPoints;
        }
        // Drop only if first point is effectively the prepended reference point.
        if (Math.abs(p0x - Number(rp.x)) < 1e-6 && Math.abs(p0y - Number(rp.y)) < 1e-6) {
            return trajPoints.slice(1);
        }
        return trajPoints;
    }

    toForwardMonotonicPath(points) {
        if (!Array.isArray(points) || points.length === 0) return [];
        const validForward = points
            .map((p) => ({ x: Number(p?.x), y: Number(p?.y) }))
            .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && p.y >= 0);
        if (validForward.length === 0) return [];

        let minYIdx = 0;
        let minY = Number.POSITIVE_INFINITY;
        for (let i = 0; i < validForward.length; i++) {
            if (validForward[i].y < minY) {
                minY = validForward[i].y;
                minYIdx = i;
            }
        }

        const out = [];
        let lastY = null;
        for (let i = minYIdx; i < validForward.length; i++) {
            const p = validForward[i];
            if (lastY !== null && p.y + 1e-6 < lastY) {
                continue;
            }
            out.push(p);
            lastY = p.y;
        }
        return out;
    }

    alignPathStartToAnchor(points, anchorPoint) {
        const path = this.toForwardMonotonicPath(points);
        if (!Array.isArray(path) || path.length === 0) return [];
        const p0 = path[0] || {};
        const p0x = Number(p0?.x);
        const p0y = Number(p0?.y);
        const ax = Number(anchorPoint?.x);
        const ay = Number(anchorPoint?.y);
        if (!Number.isFinite(p0x) || !Number.isFinite(p0y) || !Number.isFinite(ax) || !Number.isFinite(ay)) {
            return path;
        }
        return path.map((p) => ({
            x: Number(p?.x) - p0x + ax,
            y: Number(p?.y) - p0y + ay,
        }));
    }

    trimPathToForwardHorizon(points, horizonMeters) {
        const path = this.toForwardMonotonicPath(points);
        const hz = Number(horizonMeters);
        if (!Array.isArray(path) || path.length === 0 || !Number.isFinite(hz)) return path;
        const maxY = Math.max(0.0, hz);
        const out = [];

        for (let i = 0; i < path.length; i++) {
            const curr = path[i];
            const currY = Number(curr?.y);
            const currX = Number(curr?.x);
            if (!Number.isFinite(currY) || !Number.isFinite(currX)) continue;

            if (currY <= maxY + 1e-6) {
                out.push({ x: currX, y: currY });
                continue;
            }

            if (i > 0) {
                const prev = path[i - 1];
                const prevY = Number(prev?.y);
                const prevX = Number(prev?.x);
                const dy = currY - prevY;
                if (
                    Number.isFinite(prevY) &&
                    Number.isFinite(prevX) &&
                    Number.isFinite(dy) &&
                    Math.abs(dy) > 1e-6 &&
                    prevY < maxY
                ) {
                    const t = (maxY - prevY) / dy;
                    out.push({
                        x: prevX + ((currX - prevX) * t),
                        y: maxY,
                    });
                }
            }
            break;
        }

        return out.length > 0 ? out : [];
    }

    sampleLateralAtForwardDistance(pathPoints, forwardMeters) {
        if (!Array.isArray(pathPoints) || pathPoints.length < 2 || !Number.isFinite(forwardMeters)) {
            return null;
        }
        const pts = pathPoints
            .map((p) => ({ x: Number(p?.x), y: Number(p?.y) }))
            .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y))
            .sort((a, b) => a.y - b.y);
        if (pts.length < 2) return null;
        const yTarget = Number(forwardMeters);
        if (yTarget < pts[0].y || yTarget > pts[pts.length - 1].y) return null;
        for (let i = 1; i < pts.length; i++) {
            const p0 = pts[i - 1];
            const p1 = pts[i];
            if (p1.y < yTarget) continue;
            const dy = p1.y - p0.y;
            if (Math.abs(dy) < 1e-6) return p1.x;
            const t = (yTarget - p0.y) / dy;
            return p0.x + (p1.x - p0.x) * t;
        }
        return null;
    }

    samplePathShapeAtForwardDistance(pathPoints, forwardMeters, halfWindowMeters = 0.5) {
        if (!Array.isArray(pathPoints) || pathPoints.length < 3 || !Number.isFinite(forwardMeters)) {
            return null;
        }
        const h = Number(halfWindowMeters);
        if (!Number.isFinite(h) || h <= 0) return null;
        const y0 = Number(forwardMeters) - h;
        const y1 = Number(forwardMeters);
        const y2 = Number(forwardMeters) + h;
        const x0 = this.sampleLateralAtForwardDistance(pathPoints, y0);
        const x1 = this.sampleLateralAtForwardDistance(pathPoints, y1);
        const x2 = this.sampleLateralAtForwardDistance(pathPoints, y2);
        if (!Number.isFinite(x0) || !Number.isFinite(x1) || !Number.isFinite(x2)) {
            return null;
        }

        const dxdy = (x2 - x0) / (2.0 * h);
        const d2xdy2 = (x2 - (2.0 * x1) + x0) / (h * h);
        const headingRad = Math.atan2(dxdy, 1.0);
        const denom = Math.pow(1.0 + (dxdy * dxdy), 1.5);
        const curvature = Math.abs(denom) > 1e-8 ? (d2xdy2 / denom) : null;
        return {
            headingRad,
            curvature,
        };
    }

    computeLateralErrorMetrics(plannerPath, oraclePath) {
        const lookaheads = [5, 10, 15];
        const out = {
            source: 'unavailable',
            err5m: null,
            err10m: null,
            err15m: null,
        };
        if (!Array.isArray(plannerPath) || plannerPath.length < 2) {
            return out;
        }

        let baselinePath = null;
        if (Array.isArray(oraclePath) && oraclePath.length >= 2) {
            baselinePath = oraclePath;
            out.source = 'oracle';
        } else {
            const gt = this.currentFrameData?.ground_truth || {};
            const left = Number(gt.left_lane_line_x ?? gt.left_lane_x);
            const right = Number(gt.right_lane_line_x ?? gt.right_lane_x);
            const center = Number(gt.lane_center_x);
            const centerX = Number.isFinite(center)
                ? center
                : (Number.isFinite(left) && Number.isFinite(right) ? (left + right) * 0.5 : null);
            if (centerX !== null) {
                baselinePath = lookaheads.map((y) => ({ x: centerX, y }));
                out.source = 'gt_lane_center_constant_x';
            }
        }
        if (!baselinePath || baselinePath.length < 2) return out;

        const plannerMonotonic = this.toForwardMonotonicPath(plannerPath);
        const baselineMonotonic = this.toForwardMonotonicPath(baselinePath);
        if (plannerMonotonic.length < 2 || baselineMonotonic.length < 2) return out;

        const errors = lookaheads.map((y) => {
            const px = this.sampleLateralAtForwardDistance(plannerMonotonic, y);
            const bx = this.sampleLateralAtForwardDistance(baselineMonotonic, y);
            if (!Number.isFinite(px) || !Number.isFinite(bx)) return null;
            return px - bx;
        });
        [out.err5m, out.err10m, out.err15m] = errors;
        return out;
    }

    computeTurnStrengthMismatchMetrics(plannerPath, oraclePath) {
        const out = {
            source: 'unavailable',
            headingDelta5mDeg: null,
            headingDelta10mDeg: null,
            headingDelta15mDeg: null,
            curvatureRatio5m: null,
            curvatureRatio10m: null,
            curvatureRatio15m: null,
        };
        if (!Array.isArray(plannerPath) || plannerPath.length < 3 || !Array.isArray(oraclePath) || oraclePath.length < 3) {
            return out;
        }
        const lookaheads = [5, 10, 15];
        const plannerMonotonic = this.toForwardMonotonicPath(plannerPath);
        const oracleMonotonic = this.toForwardMonotonicPath(oraclePath);
        if (plannerMonotonic.length < 3 || oracleMonotonic.length < 3) return out;

        const headingDeltas = [];
        const curvatureRatios = [];
        const wrapAngleRad = (a) => {
            let out = Number(a);
            if (!Number.isFinite(out)) return null;
            while (out > Math.PI) out -= (2.0 * Math.PI);
            while (out < -Math.PI) out += (2.0 * Math.PI);
            return out;
        };
        for (const y of lookaheads) {
            const plannerShape = this.samplePathShapeAtForwardDistance(plannerMonotonic, y);
            const oracleShape = this.samplePathShapeAtForwardDistance(oracleMonotonic, y);
            if (!plannerShape || !oracleShape) {
                headingDeltas.push(null);
                curvatureRatios.push(null);
                continue;
            }
            const dhWrapped = wrapAngleRad(Number(plannerShape.headingRad) - Number(oracleShape.headingRad));
            const dh = dhWrapped === null ? null : (dhWrapped * (180 / Math.PI));
            headingDeltas.push(Number.isFinite(dh) ? dh : null);

            const kp = Number(plannerShape.curvature);
            const ko = Number(oracleShape.curvature);
            if (Number.isFinite(kp) && Number.isFinite(ko) && Math.abs(ko) >= 1e-4) {
                curvatureRatios.push(kp / ko);
            } else {
                curvatureRatios.push(null);
            }
        }
        [out.headingDelta5mDeg, out.headingDelta10mDeg, out.headingDelta15mDeg] = headingDeltas;
        [out.curvatureRatio5m, out.curvatureRatio10m, out.curvatureRatio15m] = curvatureRatios;
        out.source = 'planner_vs_oracle';
        return out;
    }

    computeTrajectorySuppressionWaterfall(plannerPath, oraclePath, turnMismatch) {
        const out = {
            source: 'proxy_from_current_frame',
            headingZeroGate: null,
            headingZeroGateCenterA: null,
            headingZeroGateThreshold: 0.004,
            headingZeroGateCenterAOnThreshold: 0.004,
            headingZeroGateCenterAOffThreshold: 0.008,
            headingZeroGateHeadingOnThresholdRad: 0.035,
            headingZeroGateHeadingOffThresholdRad: 0.061,
            smallHeadingGate: null,
            smallHeadingGateHeadingRad: null,
            smallHeadingGateThresholdRad: (Math.PI / 180.0),
            multiLookaheadActive: null,
            multiLookaheadMethod: null,
            smoothingJumpReject: null,
            refXRateLimitActive: null,
            rawRefHeading: null,
            smoothedRefHeading: null,
            headingSuppressionAbs: null,
            rawRefX: null,
            smoothedRefX: null,
            refXSuppressionAbs: null,
            smoothingAlpha: null,
            smoothingAlphaX: null,
            mlHeadingBase: null,
            mlHeadingFar: null,
            mlHeadingBlended: null,
            mlBlendAlpha: null,
            dynamicHorizonM: null,
            dynamicHorizonBaseM: null,
            dynamicHorizonMinM: null,
            dynamicHorizonMaxM: null,
            dynamicHorizonSpeedScale: null,
            dynamicHorizonCurvatureScale: null,
            dynamicHorizonConfidenceScale: null,
            dynamicHorizonFinalScale: null,
            dynamicHorizonSpeedMps: null,
            dynamicHorizonCurvatureAbs: null,
            dynamicHorizonConfidenceUsed: null,
            dynamicHorizonLimiterCode: null,
            dynamicHorizonApplied: null,
            speedHorizonGuardrailActive: null,
            speedHorizonGuardrailMarginM: null,
            speedHorizonGuardrailHorizonM: null,
            speedHorizonGuardrailTimeHeadwayS: null,
            speedHorizonGuardrailMarginBufferM: null,
            speedHorizonGuardrailAllowedSpeedMps: null,
            speedHorizonGuardrailTargetSpeedBeforeMps: null,
            speedHorizonGuardrailTargetSpeedAfterMps: null,
            farBandContributionLimitedActive: null,
            farBandContributionLimitStartM: null,
            farBandContributionLimitGain: null,
            farBandContributionScaleMean12to20m: null,
            farBandContributionLimitedFrac12to20m: null,
            xClipCount: null,
            heavyXClipping: null,
            preclipXAbsMax: null,
            preclipXAbsP95: null,
            preclipAbsMean0to8m: null,
            preclipAbsMean8to12m: null,
            preclipAbsMean12to20m: null,
            preclipAbsMean12to20mLaneSourceX: null,
            preclipAbsMean12to20mDistanceScaleDeltaX: null,
            preclipAbsMean12to20mCameraOffsetDeltaX: null,
            preclipMean12to20mLaneSourceX: null,
            preclipMean12to20mDistanceScaleDeltaX: null,
            preclipMean12to20mCameraOffsetDeltaX: null,
            postclipAbsMean12to20m: null,
            postclipNearClipFrac12to20m: null,
            frontFrameIdDelta: null,
            frontUnityDtMs: null,
            overlaySnapRisk: null,
            controlCurvVsOracleRatio10m: null,
            underTurnFlag10m: null,
            syncOverallStatus: null,
            syncTrajStatus: null,
            syncTrajReason: null,
            syncControlStatus: null,
            syncControlReason: null,
            syncWindowMs: null,
            syncDtCamTrajMs: null,
            syncDtCamControlMs: null,
            syncDtCamVehicleMs: null,
            frontTsReused: null,
            frontTsNonMonotonic: null,
            frontIdReused: null,
            frontNegativeDelta: null,
            frontClockJump: null,
            topTsReused: null,
            topTsNonMonotonic: null,
            topIdReused: null,
            topNegativeDelta: null,
            topClockJump: null,
            contractMisalignedRisk: null,
            cadenceRisk: null,
            cadencePolicy: null,
            cadenceFrameDeltaRiskThreshold: null,
            cadenceUnityDtRiskThresholdMs: null,
            cadenceFrameDeltaRisk: null,
            cadenceUnityDtRisk: null,
            bandErr0to8m: null,
            bandErr8to12m: null,
            bandErr12to20m: null,
            bandPlannerAbsXMax12to20m: null,
            bandNearClipFrac12to20m: null,
            dominantFailureBand: null,
            triageHint: null,
        };
        const p = this.currentFrameData?.perception || {};
        const t = this.currentFrameData?.trajectory || {};
        const c = this.currentFrameData?.control || {};
        const v = this.currentFrameData?.vehicle || {};
        const trajCfg = this.summaryConfig?.trajectory || {};
        const cfgHeadingAOn = Number(trajCfg?.traj_heading_zero_gate_center_a_on_abs_max);
        const cfgHeadingAOff = Number(trajCfg?.traj_heading_zero_gate_center_a_off_abs_max);
        const cfgHeadingOn = Number(trajCfg?.traj_heading_zero_gate_heading_on_abs_rad);
        const cfgHeadingOff = Number(trajCfg?.traj_heading_zero_gate_heading_off_abs_rad);
        if (Number.isFinite(cfgHeadingAOn)) {
            out.headingZeroGateCenterAOnThreshold = cfgHeadingAOn;
            out.headingZeroGateThreshold = cfgHeadingAOn;
        }
        if (Number.isFinite(cfgHeadingAOff)) {
            out.headingZeroGateCenterAOffThreshold = cfgHeadingAOff;
        }
        if (Number.isFinite(cfgHeadingOn)) {
            out.headingZeroGateHeadingOnThresholdRad = cfgHeadingOn;
        }
        if (Number.isFinite(cfgHeadingOff)) {
            out.headingZeroGateHeadingOffThresholdRad = cfgHeadingOff;
        }

        const coeffs = Array.isArray(p?.lane_line_coefficients) ? p.lane_line_coefficients : null;
        if (coeffs && coeffs.length >= 2) {
            const leftA = Number(Array.isArray(coeffs[0]) ? coeffs[0][0] : null);
            const rightA = Number(Array.isArray(coeffs[1]) ? coeffs[1][0] : null);
            if (Number.isFinite(leftA) && Number.isFinite(rightA)) {
                const centerA = 0.5 * (leftA + rightA);
                out.headingZeroGateCenterA = centerA;
                out.headingZeroGate = Math.abs(centerA) < 0.01;
            }
        }

        const headingRad = Number(t?.reference_point?.heading ?? t?.reference_point_heading);
        if (Number.isFinite(headingRad)) {
            out.smallHeadingGateHeadingRad = headingRad;
            out.smallHeadingGate = Math.abs(headingRad) < (Math.PI / 180.0);
        }

        const method = String(t?.reference_point_method ?? '');
        if (method) {
            out.multiLookaheadMethod = method;
            out.multiLookaheadActive = (method === 'multi_lookahead_heading_blend');
        }
        const diagHeadingZeroGate = Number(t?.diag_heading_zero_gate_active);
        if (Number.isFinite(diagHeadingZeroGate)) {
            out.headingZeroGate = diagHeadingZeroGate > 0.5;
        }
        const diagSmallHeadingGate = Number(t?.diag_small_heading_gate_active);
        if (Number.isFinite(diagSmallHeadingGate)) {
            out.smallHeadingGate = diagSmallHeadingGate > 0.5;
        }
        const diagMultiLookaheadActive = Number(t?.diag_multi_lookahead_active);
        if (Number.isFinite(diagMultiLookaheadActive)) {
            out.multiLookaheadActive = diagMultiLookaheadActive > 0.5;
        }
        const diagSmoothingJumpReject = Number(t?.diag_smoothing_jump_reject);
        if (Number.isFinite(diagSmoothingJumpReject)) {
            out.smoothingJumpReject = diagSmoothingJumpReject > 0.5;
        }
        const diagRefXRateLimitActive = Number(t?.diag_ref_x_rate_limit_active);
        if (Number.isFinite(diagRefXRateLimitActive)) {
            out.refXRateLimitActive = diagRefXRateLimitActive > 0.5;
        }
        const diagRawRefHeading = Number(t?.diag_raw_ref_heading);
        if (Number.isFinite(diagRawRefHeading)) {
            out.rawRefHeading = diagRawRefHeading;
        }
        const diagSmoothedRefHeading = Number(t?.diag_smoothed_ref_heading);
        if (Number.isFinite(diagSmoothedRefHeading)) {
            out.smoothedRefHeading = diagSmoothedRefHeading;
        }
        const diagHeadingSuppressionAbs = Number(t?.diag_heading_suppression_abs);
        if (Number.isFinite(diagHeadingSuppressionAbs)) {
            out.headingSuppressionAbs = diagHeadingSuppressionAbs;
        }
        const diagRawRefX = Number(t?.diag_raw_ref_x);
        if (Number.isFinite(diagRawRefX)) {
            out.rawRefX = diagRawRefX;
        }
        const diagSmoothedRefX = Number(t?.diag_smoothed_ref_x);
        if (Number.isFinite(diagSmoothedRefX)) {
            out.smoothedRefX = diagSmoothedRefX;
        }
        const diagRefXSuppressionAbs = Number(t?.diag_ref_x_suppression_abs);
        if (Number.isFinite(diagRefXSuppressionAbs)) {
            out.refXSuppressionAbs = diagRefXSuppressionAbs;
        }
        const diagSmoothingAlpha = Number(t?.diag_smoothing_alpha);
        if (Number.isFinite(diagSmoothingAlpha)) {
            out.smoothingAlpha = diagSmoothingAlpha;
        }
        const diagSmoothingAlphaX = Number(t?.diag_smoothing_alpha_x);
        if (Number.isFinite(diagSmoothingAlphaX)) {
            out.smoothingAlphaX = diagSmoothingAlphaX;
        }
        const diagMlHeadingBase = Number(t?.diag_multi_lookahead_heading_base);
        if (Number.isFinite(diagMlHeadingBase)) {
            out.mlHeadingBase = diagMlHeadingBase;
        }
        const diagMlHeadingFar = Number(t?.diag_multi_lookahead_heading_far);
        if (Number.isFinite(diagMlHeadingFar)) {
            out.mlHeadingFar = diagMlHeadingFar;
        }
        const diagMlHeadingBlended = Number(t?.diag_multi_lookahead_heading_blended);
        if (Number.isFinite(diagMlHeadingBlended)) {
            out.mlHeadingBlended = diagMlHeadingBlended;
        }
        const diagMlBlendAlpha = Number(t?.diag_multi_lookahead_blend_alpha);
        if (Number.isFinite(diagMlBlendAlpha)) {
            out.mlBlendAlpha = diagMlBlendAlpha;
        }
        const diagDynamicHorizonM = Number(t?.diag_dynamic_effective_horizon_m);
        if (Number.isFinite(diagDynamicHorizonM)) {
            out.dynamicHorizonM = diagDynamicHorizonM;
        }
        const diagDynamicHorizonBaseM = Number(t?.diag_dynamic_effective_horizon_base_m);
        if (Number.isFinite(diagDynamicHorizonBaseM)) {
            out.dynamicHorizonBaseM = diagDynamicHorizonBaseM;
        }
        const diagDynamicHorizonMinM = Number(t?.diag_dynamic_effective_horizon_min_m);
        if (Number.isFinite(diagDynamicHorizonMinM)) {
            out.dynamicHorizonMinM = diagDynamicHorizonMinM;
        }
        const diagDynamicHorizonMaxM = Number(t?.diag_dynamic_effective_horizon_max_m);
        if (Number.isFinite(diagDynamicHorizonMaxM)) {
            out.dynamicHorizonMaxM = diagDynamicHorizonMaxM;
        }
        const diagDynamicSpeedScale = Number(t?.diag_dynamic_effective_horizon_speed_scale);
        if (Number.isFinite(diagDynamicSpeedScale)) {
            out.dynamicHorizonSpeedScale = diagDynamicSpeedScale;
        }
        const diagDynamicCurvatureScale = Number(t?.diag_dynamic_effective_horizon_curvature_scale);
        if (Number.isFinite(diagDynamicCurvatureScale)) {
            out.dynamicHorizonCurvatureScale = diagDynamicCurvatureScale;
        }
        const diagDynamicConfidenceScale = Number(t?.diag_dynamic_effective_horizon_confidence_scale);
        if (Number.isFinite(diagDynamicConfidenceScale)) {
            out.dynamicHorizonConfidenceScale = diagDynamicConfidenceScale;
        }
        const diagDynamicFinalScale = Number(t?.diag_dynamic_effective_horizon_final_scale);
        if (Number.isFinite(diagDynamicFinalScale)) {
            out.dynamicHorizonFinalScale = diagDynamicFinalScale;
        }
        const diagDynamicSpeedMps = Number(t?.diag_dynamic_effective_horizon_speed_mps);
        if (Number.isFinite(diagDynamicSpeedMps)) {
            out.dynamicHorizonSpeedMps = diagDynamicSpeedMps;
        }
        const diagDynamicCurvatureAbs = Number(t?.diag_dynamic_effective_horizon_curvature_abs);
        if (Number.isFinite(diagDynamicCurvatureAbs)) {
            out.dynamicHorizonCurvatureAbs = diagDynamicCurvatureAbs;
        }
        const diagDynamicConfidenceUsed = Number(t?.diag_dynamic_effective_horizon_confidence_used);
        if (Number.isFinite(diagDynamicConfidenceUsed)) {
            out.dynamicHorizonConfidenceUsed = diagDynamicConfidenceUsed;
        }
        const diagDynamicLimiterCode = Number(t?.diag_dynamic_effective_horizon_limiter_code);
        if (Number.isFinite(diagDynamicLimiterCode)) {
            out.dynamicHorizonLimiterCode = diagDynamicLimiterCode;
        }
        const diagDynamicApplied = Number(t?.diag_dynamic_effective_horizon_applied);
        if (Number.isFinite(diagDynamicApplied)) {
            out.dynamicHorizonApplied = diagDynamicApplied > 0.5;
        }
        const diagSpeedHorizonGuardrailActive = Number(t?.diag_speed_horizon_guardrail_active);
        if (Number.isFinite(diagSpeedHorizonGuardrailActive)) {
            out.speedHorizonGuardrailActive = diagSpeedHorizonGuardrailActive > 0.5;
        }
        const diagSpeedHorizonGuardrailMarginM = Number(t?.diag_speed_horizon_guardrail_margin_m);
        if (Number.isFinite(diagSpeedHorizonGuardrailMarginM)) {
            out.speedHorizonGuardrailMarginM = diagSpeedHorizonGuardrailMarginM;
        }
        const diagSpeedHorizonGuardrailHorizonM = Number(t?.diag_speed_horizon_guardrail_horizon_m);
        if (Number.isFinite(diagSpeedHorizonGuardrailHorizonM)) {
            out.speedHorizonGuardrailHorizonM = diagSpeedHorizonGuardrailHorizonM;
        }
        const diagSpeedHorizonGuardrailTimeHeadwayS = Number(t?.diag_speed_horizon_guardrail_time_headway_s);
        if (Number.isFinite(diagSpeedHorizonGuardrailTimeHeadwayS)) {
            out.speedHorizonGuardrailTimeHeadwayS = diagSpeedHorizonGuardrailTimeHeadwayS;
        }
        const diagSpeedHorizonGuardrailMarginBufferM = Number(t?.diag_speed_horizon_guardrail_margin_buffer_m);
        if (Number.isFinite(diagSpeedHorizonGuardrailMarginBufferM)) {
            out.speedHorizonGuardrailMarginBufferM = diagSpeedHorizonGuardrailMarginBufferM;
        }
        const diagSpeedHorizonGuardrailAllowedSpeedMps = Number(t?.diag_speed_horizon_guardrail_allowed_speed_mps);
        if (Number.isFinite(diagSpeedHorizonGuardrailAllowedSpeedMps)) {
            out.speedHorizonGuardrailAllowedSpeedMps = diagSpeedHorizonGuardrailAllowedSpeedMps;
        }
        const diagSpeedHorizonGuardrailTargetSpeedBeforeMps = Number(
            t?.diag_speed_horizon_guardrail_target_speed_before_mps
        );
        if (Number.isFinite(diagSpeedHorizonGuardrailTargetSpeedBeforeMps)) {
            out.speedHorizonGuardrailTargetSpeedBeforeMps = diagSpeedHorizonGuardrailTargetSpeedBeforeMps;
        }
        const diagSpeedHorizonGuardrailTargetSpeedAfterMps = Number(
            t?.diag_speed_horizon_guardrail_target_speed_after_mps
        );
        if (Number.isFinite(diagSpeedHorizonGuardrailTargetSpeedAfterMps)) {
            out.speedHorizonGuardrailTargetSpeedAfterMps = diagSpeedHorizonGuardrailTargetSpeedAfterMps;
        }
        const diagFarBandContributionLimitedActive = Number(t?.diag_far_band_contribution_limited_active);
        if (Number.isFinite(diagFarBandContributionLimitedActive)) {
            out.farBandContributionLimitedActive = diagFarBandContributionLimitedActive > 0.5;
        }
        const diagFarBandContributionLimitStartM = Number(t?.diag_far_band_contribution_limit_start_m);
        if (Number.isFinite(diagFarBandContributionLimitStartM)) {
            out.farBandContributionLimitStartM = diagFarBandContributionLimitStartM;
        }
        const diagFarBandContributionLimitGain = Number(t?.diag_far_band_contribution_limit_gain);
        if (Number.isFinite(diagFarBandContributionLimitGain)) {
            out.farBandContributionLimitGain = diagFarBandContributionLimitGain;
        }
        const diagFarBandContributionScaleMean1220 = Number(
            t?.diag_far_band_contribution_scale_mean_12_20m
        );
        if (Number.isFinite(diagFarBandContributionScaleMean1220)) {
            out.farBandContributionScaleMean12to20m = diagFarBandContributionScaleMean1220;
        }
        const diagFarBandContributionLimitedFrac1220 = Number(
            t?.diag_far_band_contribution_limited_frac_12_20m
        );
        if (Number.isFinite(diagFarBandContributionLimitedFrac1220)) {
            out.farBandContributionLimitedFrac12to20m = diagFarBandContributionLimitedFrac1220;
        }
        const xClipCount = Number(t?.diag_x_clip_count);
        if (Number.isFinite(xClipCount)) {
            out.xClipCount = xClipCount;
            out.heavyXClipping = xClipCount >= 8.0;
        }
        const preclipXAbsMax = Number(t?.diag_preclip_x_abs_max);
        if (Number.isFinite(preclipXAbsMax)) {
            out.preclipXAbsMax = preclipXAbsMax;
        }
        const preclipXAbsP95 = Number(t?.diag_preclip_x_abs_p95);
        if (Number.isFinite(preclipXAbsP95)) {
            out.preclipXAbsP95 = preclipXAbsP95;
        }
        const preclipAbsMean0to8m = Number(t?.diag_preclip_abs_mean_0_8m);
        if (Number.isFinite(preclipAbsMean0to8m)) {
            out.preclipAbsMean0to8m = preclipAbsMean0to8m;
        }
        const preclipAbsMean8to12m = Number(t?.diag_preclip_abs_mean_8_12m);
        if (Number.isFinite(preclipAbsMean8to12m)) {
            out.preclipAbsMean8to12m = preclipAbsMean8to12m;
        }
        const preclipAbsMean12to20m = Number(t?.diag_preclip_abs_mean_12_20m);
        if (Number.isFinite(preclipAbsMean12to20m)) {
            out.preclipAbsMean12to20m = preclipAbsMean12to20m;
        }
        const preclipAbsMean12to20mLaneSourceX = Number(t?.diag_preclip_abs_mean_12_20m_lane_source_x);
        if (Number.isFinite(preclipAbsMean12to20mLaneSourceX)) {
            out.preclipAbsMean12to20mLaneSourceX = preclipAbsMean12to20mLaneSourceX;
        }
        const preclipAbsMean12to20mDistanceScaleDeltaX = Number(t?.diag_preclip_abs_mean_12_20m_distance_scale_delta_x);
        if (Number.isFinite(preclipAbsMean12to20mDistanceScaleDeltaX)) {
            out.preclipAbsMean12to20mDistanceScaleDeltaX = preclipAbsMean12to20mDistanceScaleDeltaX;
        }
        const preclipAbsMean12to20mCameraOffsetDeltaX = Number(t?.diag_preclip_abs_mean_12_20m_camera_offset_delta_x);
        if (Number.isFinite(preclipAbsMean12to20mCameraOffsetDeltaX)) {
            out.preclipAbsMean12to20mCameraOffsetDeltaX = preclipAbsMean12to20mCameraOffsetDeltaX;
        }
        const preclipMean12to20mLaneSourceX = Number(t?.diag_preclip_mean_12_20m_lane_source_x);
        if (Number.isFinite(preclipMean12to20mLaneSourceX)) {
            out.preclipMean12to20mLaneSourceX = preclipMean12to20mLaneSourceX;
        }
        const preclipMean12to20mDistanceScaleDeltaX = Number(t?.diag_preclip_mean_12_20m_distance_scale_delta_x);
        if (Number.isFinite(preclipMean12to20mDistanceScaleDeltaX)) {
            out.preclipMean12to20mDistanceScaleDeltaX = preclipMean12to20mDistanceScaleDeltaX;
        }
        const preclipMean12to20mCameraOffsetDeltaX = Number(t?.diag_preclip_mean_12_20m_camera_offset_delta_x);
        if (Number.isFinite(preclipMean12to20mCameraOffsetDeltaX)) {
            out.preclipMean12to20mCameraOffsetDeltaX = preclipMean12to20mCameraOffsetDeltaX;
        }
        const postclipAbsMean12to20m = Number(t?.diag_postclip_abs_mean_12_20m);
        if (Number.isFinite(postclipAbsMean12to20m)) {
            out.postclipAbsMean12to20m = postclipAbsMean12to20m;
        }
        const postclipNearClipFrac12to20m = Number(t?.diag_postclip_near_clip_frac_12_20m);
        if (Number.isFinite(postclipNearClipFrac12to20m)) {
            out.postclipNearClipFrac12to20m = postclipNearClipFrac12to20m;
        }
        const frontFrameIdDelta = Number(v?.stream_front_frame_id_delta);
        if (Number.isFinite(frontFrameIdDelta)) {
            out.frontFrameIdDelta = frontFrameIdDelta;
        }
        const frontUnityDtMs = Number(v?.stream_front_unity_dt_ms);
        if (Number.isFinite(frontUnityDtMs)) {
            out.frontUnityDtMs = frontUnityDtMs;
        }
        const sync = this.currentFrameData?.sync || {};
        const syncOverallStatus = String(sync?.overall_alignment_status || '');
        const syncTrajStatus = String(sync?.trajectory_alignment_status || '');
        const syncControlStatus = String(sync?.control_alignment_status || '');
        out.syncOverallStatus = syncOverallStatus || null;
        out.syncTrajStatus = syncTrajStatus || null;
        out.syncTrajReason = String(sync?.trajectory_alignment_reason || '') || null;
        out.syncControlStatus = syncControlStatus || null;
        out.syncControlReason = String(sync?.control_alignment_reason || '') || null;
        out.syncWindowMs = Number(sync?.alignment_window_ms);
        out.syncDtCamTrajMs = Number(sync?.dt_cam_traj_ms);
        out.syncDtCamControlMs = Number(sync?.dt_cam_control_ms);
        out.syncDtCamVehicleMs = Number(sync?.dt_cam_vehicle_ms);
        const syncPolicy = String(this.currentRecordingMeta?.metadata?.stream_sync_policy || '').toLowerCase();
        const frameDeltaRiskThreshold = (syncPolicy === 'latest') ? 3.0 : 2.0;
        const unityDtRiskThresholdMs = 20.0;
        out.cadencePolicy = syncPolicy || 'unknown';
        out.cadenceFrameDeltaRiskThreshold = frameDeltaRiskThreshold;
        out.cadenceUnityDtRiskThresholdMs = unityDtRiskThresholdMs;
        const hasFrameDeltaRisk = Number.isFinite(frontFrameIdDelta) && frontFrameIdDelta >= frameDeltaRiskThreshold;
        const hasUnityDtRisk = Number.isFinite(frontUnityDtMs) && Math.abs(frontUnityDtMs) >= unityDtRiskThresholdMs;
        out.cadenceFrameDeltaRisk = hasFrameDeltaRisk;
        out.cadenceUnityDtRisk = hasUnityDtRisk;
        const hasSyncAlignRisk = (
            syncTrajStatus.toLowerCase() === 'misaligned' ||
            syncTrajStatus.toLowerCase() === 'missing' ||
            syncControlStatus.toLowerCase() === 'misaligned' ||
            syncControlStatus.toLowerCase() === 'missing'
        );
        out.contractMisalignedRisk = hasSyncAlignRisk;
        out.cadenceRisk = hasFrameDeltaRisk || hasUnityDtRisk;
        out.overlaySnapRisk = hasSyncAlignRisk;

        out.frontTsReused = Number(v?.stream_front_timestamp_reused);
        out.frontTsNonMonotonic = Number(v?.stream_front_timestamp_non_monotonic);
        out.frontIdReused = Number(v?.stream_front_frame_id_reused);
        out.frontNegativeDelta = Number(v?.stream_front_negative_frame_delta);
        out.frontClockJump = Number(v?.stream_front_clock_jump);
        out.topTsReused = Number(v?.stream_topdown_timestamp_reused);
        out.topTsNonMonotonic = Number(v?.stream_topdown_timestamp_non_monotonic);
        out.topIdReused = Number(v?.stream_topdown_frame_id_reused);
        out.topNegativeDelta = Number(v?.stream_topdown_negative_frame_delta);
        out.topClockJump = Number(v?.stream_topdown_clock_jump);

        const controlCurv = Number(c?.path_curvature_input);
        const oracleMonotonic = this.toForwardMonotonicPath(Array.isArray(oraclePath) ? oraclePath : []);
        const oracleShape10 = this.samplePathShapeAtForwardDistance(oracleMonotonic, 10.0);
        if (Number.isFinite(controlCurv) && oracleShape10 && Number.isFinite(Number(oracleShape10.curvature))) {
            const oracleCurv10 = Number(oracleShape10.curvature);
            if (Math.abs(oracleCurv10) >= 1e-4) {
                out.controlCurvVsOracleRatio10m = Math.abs(controlCurv) / Math.abs(oracleCurv10);
            }
        }

        const ratio10 = Number(turnMismatch?.curvatureRatio10m);
        if (Number.isFinite(ratio10)) {
            out.underTurnFlag10m = ratio10 < 0.6;
        }

        const plannerMonotonic = this.toForwardMonotonicPath(Array.isArray(plannerPath) ? plannerPath : []);
        const oracleMonotonicForBands = this.toForwardMonotonicPath(Array.isArray(oraclePath) ? oraclePath : []);
        const clipLimitM = Number(this.summaryConfig?.trajectory?.x_clip_limit_m);
        const activeClipLimitM = Number.isFinite(clipLimitM) ? clipLimitM : 15.0;
        const sampleBand = (yStart, yEnd, step = 1.0) => {
            const errs = [];
            const absXs = [];
            const nearClip = [];
            for (let y = yStart; y <= yEnd + 1e-6; y += step) {
                const px = this.sampleLateralAtForwardDistance(plannerMonotonic, y);
                const ox = this.sampleLateralAtForwardDistance(oracleMonotonicForBands, y);
                if (Number.isFinite(px)) {
                    const absX = Math.abs(px);
                    absXs.push(absX);
                    nearClip.push(absX >= (activeClipLimitM - 0.05) ? 1.0 : 0.0);
                }
                if (Number.isFinite(px) && Number.isFinite(ox)) {
                    errs.push(Math.abs(px - ox));
                }
            }
            return {
                meanErr: errs.length > 0 ? (errs.reduce((a, b) => a + b, 0) / errs.length) : null,
                absXMax: absXs.length > 0 ? Math.max(...absXs) : null,
                nearClipFrac: nearClip.length > 0 ? (nearClip.reduce((a, b) => a + b, 0) / nearClip.length) : null,
            };
        };
        if (plannerMonotonic.length >= 2 && oracleMonotonicForBands.length >= 2) {
            const b0_8 = sampleBand(0.0, 8.0);
            const b8_12 = sampleBand(8.0, 12.0);
            const b12_20 = sampleBand(12.0, 20.0);
            out.bandErr0to8m = b0_8.meanErr;
            out.bandErr8to12m = b8_12.meanErr;
            out.bandErr12to20m = b12_20.meanErr;
            out.bandPlannerAbsXMax12to20m = b12_20.absXMax;
            out.bandNearClipFrac12to20m = b12_20.nearClipFrac;

            const e0 = Number(out.bandErr0to8m);
            const e1 = Number(out.bandErr8to12m);
            const e2 = Number(out.bandErr12to20m);
            const nearClipFrac = Number(out.bandNearClipFrac12to20m);
            const absXMaxFar = Number(out.bandPlannerAbsXMax12to20m);
            if (Number.isFinite(e0) && Number.isFinite(e1) && Number.isFinite(e2)) {
                const maxErr = Math.max(e0, e1, e2);
                if (maxErr === e2) out.dominantFailureBand = '12-20m';
                else if (maxErr === e1) out.dominantFailureBand = '8-12m';
                else out.dominantFailureBand = '0-8m';
            }

            if (Number.isFinite(e2) && e2 > 4.0) {
                if (Number.isFinite(nearClipFrac) && nearClipFrac > 0.25) {
                    out.triageHint = 'farfield_postclip_distortion_likely';
                } else if (Number.isFinite(absXMaxFar) && absXMaxFar > activeClipLimitM + 0.5) {
                    out.triageHint = 'farfield_preclip_outlier_generation_likely';
                } else {
                    out.triageHint = 'farfield_generation_or_reference_mismatch';
                }
            } else if (Number.isFinite(e0) && e0 > 1.0) {
                out.triageHint = 'nearfield_source_issue_or_reference_bias';
            } else {
                out.triageHint = 'no_strong_band_failure_detected';
            }
        }
        return out;
    }

    getRightLaneFiducialDiagnostics() {
        const out = {
            source: 'unavailable',
            err5m: null,
            err10m: null,
            err15m: null,
            meanErr: null,
            maxErr: null,
            pairs: [],
        };
        const v = this.currentFrameData?.vehicle || {};
        const vehicleWorldPoints = Array.isArray(v.right_lane_fiducials_world_points)
            ? v.right_lane_fiducials_world_points
            : [];
        const vehicleTruePoints = Array.isArray(v.right_lane_fiducials_vehicle_true_points)
            ? v.right_lane_fiducials_vehicle_true_points
            : [];
        const vehicleMonotonicPoints = Array.isArray(v.right_lane_fiducials_vehicle_monotonic_points)
            ? v.right_lane_fiducials_vehicle_monotonic_points
            : [];
        const vehicleLegacyPoints = Array.isArray(v.right_lane_fiducials_vehicle_points)
            ? v.right_lane_fiducials_vehicle_points
            : [];
        const vehiclePoints = vehicleTruePoints.length > 0
            ? vehicleTruePoints
            : (vehicleLegacyPoints.length > 0 ? vehicleLegacyPoints : vehicleMonotonicPoints);
        const screenPoints = Array.isArray(v.right_lane_fiducials_screen_points)
            ? v.right_lane_fiducials_screen_points
            : [];
        const spacing = Number(v.right_lane_fiducials_spacing_meters);
        if (vehiclePoints.length < 2 || screenPoints.length < 2 || !Number.isFinite(spacing) || spacing <= 0) {
            return out;
        }

        let sum = 0;
        let count = 0;
        let maxErr = null;
        for (let i = 0; i < Math.min(vehiclePoints.length, screenPoints.length); i++) {
            const vp = vehiclePoints[i];
            const sp = screenPoints[i];
            let proj = null;
            if (vehicleWorldPoints.length > i) {
                const worldProjected = this.projectWorldPointsToImage([vehicleWorldPoints[i]]);
                proj = (worldProjected && worldProjected.length > 0) ? worldProjected[0] : null;
            } else {
                const projected = this.projectTrajectoryToImage([vp]);
                proj = (projected && projected.length > 0) ? projected[0] : null;
            }
            const validTruth = Boolean(sp && (sp.valid ?? true) && Number.isFinite(Number(sp.x)) && Number.isFinite(Number(sp.y)) && Number(sp.x) >= 0 && Number(sp.y) >= 0);
            const validProj = Boolean(proj && Number.isFinite(Number(proj.x)) && Number.isFinite(Number(proj.y)));
            const distance = i * spacing;
            let errPx = null;
            if (validTruth && validProj) {
                errPx = Math.hypot(Number(proj.x) - Number(sp.x), Number(proj.y) - Number(sp.y));
                sum += errPx;
                count += 1;
                maxErr = (maxErr === null) ? errPx : Math.max(maxErr, errPx);
            }
            out.pairs.push({ distance, vehicle: vp, truth: sp, projected: proj, errPx });
        }
        const vehicleSource = vehicleWorldPoints.length > 0
            ? 'world_xyz'
            : (vehicleTruePoints.length > 0
                ? 'vehicle_true_xy'
                : (vehicleLegacyPoints.length > 0 ? 'vehicle_xy_legacy' : 'vehicle_monotonic_xy'));
        out.source = `unity_world_to_screen + ${vehicleSource} (${count}/${out.pairs.length} valid)`;
        out.meanErr = count > 0 ? (sum / count) : null;
        out.maxErr = maxErr;

        const readAt = (targetM) => {
            const idx = Math.round(targetM / spacing);
            if (idx < 0 || idx >= out.pairs.length) return null;
            return out.pairs[idx].errPx;
        };
        out.err5m = readAt(5);
        out.err10m = readAt(10);
        out.err15m = readAt(15);
        return out;
    }

    drawRightLaneFiducialsOverlay(fidDiag) {
        if (!fidDiag || !Array.isArray(fidDiag.pairs) || fidDiag.pairs.length === 0) return;
        const ctx = this.overlayRenderer.ctx;
        ctx.save();
        for (const p of fidDiag.pairs) {
            const tx = Number(p?.truth?.x);
            const ty = Number(p?.truth?.y);
            const tValid = Boolean(p?.truth?.valid) && Number.isFinite(tx) && Number.isFinite(ty) && tx >= 0 && ty >= 0;
            const px = Number(p?.projected?.x);
            const py = Number(p?.projected?.y);
            const pValid = Number.isFinite(px) && Number.isFinite(py);

            if (tValid) {
                ctx.strokeStyle = '#00ffff';
                ctx.lineWidth = 2;
                ctx.beginPath();
                ctx.moveTo(tx - 6, ty);
                ctx.lineTo(tx + 6, ty);
                ctx.moveTo(tx, ty - 6);
                ctx.lineTo(tx, ty + 6);
                ctx.stroke();
            }
            if (pValid) {
                ctx.strokeStyle = '#ffffff';
                ctx.lineWidth = 2;
                ctx.beginPath();
                ctx.arc(px, py, 4, 0, Math.PI * 2);
                ctx.stroke();
            }
            if (tValid && pValid) {
                ctx.strokeStyle = 'rgba(255,0,0,0.5)';
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.moveTo(tx, ty);
                ctx.lineTo(px, py);
                ctx.stroke();
            }
        }
        ctx.restore();
    }

    updateTopdownOverlay() {
        const canvas = document.getElementById('topdown-canvas');
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        if (this.currentTopdownImage) {
            ctx.drawImage(this.currentTopdownImage, 0, 0);
        }
        if (!this.currentFrameData) return;
        const showTrajectory = document.getElementById('toggle-trajectory')?.checked;
        const showOracle = document.getElementById('toggle-oracle-trajectory')?.checked;
        const showDistanceScale = document.getElementById('toggle-distance-scale')?.checked;
        if (!showTrajectory && !showOracle && !showDistanceScale) return;
        const rawTrajectory = showTrajectory
            ? (this.currentFrameData.trajectory?.trajectory_points || [])
            : [];
        const trajectory = this.getDisplayTrajectoryPoints(rawTrajectory);
        const trajDiag = this.currentFrameData?.trajectory || {};
        const dynamicHorizonApplied = Number(trajDiag?.diag_dynamic_effective_horizon_applied) > 0.5;
        const dynamicHorizonMeters = Number(trajDiag?.diag_dynamic_effective_horizon_m);
        // Fallback: use PP lookahead from control when trajectory diag not available (e.g. old recordings)
        const ppLookaheadM = Number(this.currentFrameData?.control?.pp_lookahead_distance);
        const horizonM = (dynamicHorizonApplied && Number.isFinite(dynamicHorizonMeters))
            ? dynamicHorizonMeters
            : (Number.isFinite(ppLookaheadM) ? ppLookaheadM : null);
        const trajectoryTopdownDisplaySource = horizonM != null && horizonM > 0
            ? this.trimPathToForwardHorizon(trajectory, horizonM)
            : this.toForwardMonotonicPath(trajectory);
        const oracleTrajectory = this.currentFrameData.trajectory?.oracle_points || [];
        if (!trajectoryTopdownDisplaySource.length && !oracleTrajectory.length && !showDistanceScale) return;

        // #region agent log
        if (this._agentTopdownLastLoggedFrame !== this.currentFrameIndex) {
            fetch('http://127.0.0.1:7244/ingest/4b1a3fa9-dffd-42fc-a8f8-c8a4d88904be',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({runId:'pre-fix-topdown-v1',hypothesisId:'H1',location:'visualizer.js:updateTopdownOverlay:entry',message:'Topdown trajectory render entry',data:{frameIndex:this.currentFrameIndex,trajectoryCount:Array.isArray(trajectory)?trajectory.length:0,rawTrajectoryCount:Array.isArray(rawTrajectory)?rawTrajectory.length:0,topdownAvailable:this.topdownAvailable,recording:this.currentRecording||null},timestamp:Date.now()})}).catch(()=>{});
        }
        // #endregion

        let nonFiniteCount = 0;
        let negativeYCount = 0;
        let monotonicBreaks = 0;
        let prevY = null;
        const samplePoints = [];
        for (let i = 0; i < trajectoryTopdownDisplaySource.length; i++) {
            const p = trajectoryTopdownDisplaySource[i];
            const x = Number(p?.x);
            const y = Number(p?.y);
            if (!Number.isFinite(x) || !Number.isFinite(y)) {
                nonFiniteCount += 1;
                continue;
            }
            if (y < 0) {
                negativeYCount += 1;
            }
            if (prevY !== null && y + 1e-6 < prevY) {
                monotonicBreaks += 1;
            }
            prevY = y;
            if (samplePoints.length < 8) {
                samplePoints.push({ i, x, y });
            }
        }

        // #region agent log
        if (this._agentTopdownLastLoggedFrame !== this.currentFrameIndex) {
            fetch('http://127.0.0.1:7244/ingest/4b1a3fa9-dffd-42fc-a8f8-c8a4d88904be',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({runId:'pre-fix-topdown-v1',hypothesisId:'H2',location:'visualizer.js:updateTopdownOverlay:raw-shape',message:'Raw trajectory shape metrics',data:{frameIndex:this.currentFrameIndex,nonFiniteCount,negativeYCount,monotonicBreaks,samplePoints,trimmedByDynamicHorizon:dynamicHorizonApplied && Number.isFinite(dynamicHorizonMeters),dynamicHorizonMeters:Number.isFinite(dynamicHorizonMeters)?dynamicHorizonMeters:null,rawCount:Array.isArray(trajectory)?trajectory.length:0,keptCount:Array.isArray(trajectoryTopdownDisplaySource)?trajectoryTopdownDisplaySource.length:0},timestamp:Date.now()})}).catch(()=>{});
        }
        // #endregion

        // Normalize top-down render path to the forward monotonic segment.
        // Recorded trajectory can contain a prefixed far lookahead point before near points.
        const validForwardPoints = trajectoryTopdownDisplaySource.filter((p) =>
            Number.isFinite(Number(p?.x)) &&
            Number.isFinite(Number(p?.y)) &&
            Number(p.y) >= 0
        );
        const hasPlannerPath = validForwardPoints.length > 0;
        if (!hasPlannerPath && !oracleTrajectory.length && !showDistanceScale) return;
        let minYIdx = 0;
        let minY = Number.POSITIVE_INFINITY;
        for (let i = 0; i < validForwardPoints.length; i++) {
            const y = Number(validForwardPoints[i].y);
            if (y < minY) {
                minY = y;
                minYIdx = i;
            }
        }
        const renderPoints = [];
        let renderBreaks = 0;
        let lastYForRender = null;
        for (let i = minYIdx; i < validForwardPoints.length; i++) {
            const pt = validForwardPoints[i];
            const y = Number(pt.y);
            if (lastYForRender !== null && y + 1e-6 < lastYForRender) {
                renderBreaks += 1;
                continue;
            }
            renderPoints.push(pt);
            lastYForRender = y;
        }

        const displayRenderPoints = this.getTopdownDisplayRenderPoints(renderPoints);

        // #region agent log
        if (this._agentTopdownLastLoggedFrame !== this.currentFrameIndex) {
            fetch('http://127.0.0.1:7244/ingest/4b1a3fa9-dffd-42fc-a8f8-c8a4d88904be',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({runId:'post-fix-topdown-v2',hypothesisId:'H5',location:'visualizer.js:updateTopdownOverlay:normalized-shape',message:'Normalized trajectory path metrics',data:{frameIndex:this.currentFrameIndex,rawCount:rawTrajectory.length,displayCount:trajectory.length,validForwardCount:validForwardPoints.length,minYIdx,minY,normalizedCount:renderPoints.length,renderBreaks},timestamp:Date.now()})}).catch(()=>{});
        }
        // #endregion

        const toggleEl = document.getElementById('toggle-topdown-calibrated-projection');
        const useCalibratedTopdownProjection = Boolean(
            (toggleEl && toggleEl.checked) || (!this.topdownProjectionToggleTouched && this.topdownCalibratedProjectionReady)
        );
        const topdownOrthoSize = Number(this.currentFrameData?.vehicle?.topdown_camera_orthographic_size);
        const calibratedOrthoValid = Number.isFinite(topdownOrthoSize) && topdownOrthoSize > 0.01;
        const activeOrthoHalfSize = (
            useCalibratedTopdownProjection && calibratedOrthoValid
                ? topdownOrthoSize
                : this.topdownOrthoHalfSize
        );
        const pixelsPerMeter = canvas.height / (activeOrthoHalfSize * 2.0);
        const cx = canvas.width / 2.0;
        const cy = canvas.height / 2.0;

        // #region agent log
        if (this._agentTopdownLastLoggedFrame !== this.currentFrameIndex) {
            const camTs = Number(this.currentFrameData?.camera?.timestamp);
            const trajTs = Number(this.currentFrameData?.trajectory?.timestamp);
            const tsDeltaMs = (Number.isFinite(camTs) && Number.isFinite(trajTs))
                ? (trajTs - camTs) * 1000.0
                : null;
            fetch('http://127.0.0.1:7244/ingest/4b1a3fa9-dffd-42fc-a8f8-c8a4d88904be',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({runId:'post-fix-topdown-v3',hypothesisId:'H8',location:'visualizer.js:updateTopdownOverlay:timestamp-alignment',message:'Camera/trajectory timestamp alignment',data:{frameIndex:this.currentFrameIndex,cameraTs:Number.isFinite(camTs)?camTs:null,trajectoryTs:Number.isFinite(trajTs)?trajTs:null,tsDeltaMs},timestamp:Date.now()})}).catch(()=>{});
        }
        // #endregion

        ctx.save();
        ctx.strokeStyle = '#ff00ff';
        ctx.lineWidth = 2;
        ctx.beginPath();
        let first = true;
        let prevPx = null;
        let prevPy = null;
        let drawnCount = 0;
        let skippedNegativeY = 0;
        let skippedNonFinite = 0;
        let discontinuityBreaks = 0;
        let pxMin = Number.POSITIVE_INFINITY;
        let pxMax = Number.NEGATIVE_INFINITY;
        let pyMin = Number.POSITIVE_INFINITY;
        let pyMax = Number.NEGATIVE_INFINITY;
        for (const point of displayRenderPoints) {
            if (!Number.isFinite(point?.x) || !Number.isFinite(point?.y)) {
                skippedNonFinite += 1;
                continue;
            }
            if (point.y < 0) {
                skippedNegativeY += 1;
                continue;
            }
            const px = cx + (point.x * pixelsPerMeter);
            const py = cy - (point.y * pixelsPerMeter);
            pxMin = Math.min(pxMin, px);
            pxMax = Math.max(pxMax, px);
            pyMin = Math.min(pyMin, py);
            pyMax = Math.max(pyMax, py);
            if (first || prevPx === null || prevPy === null) {
                ctx.moveTo(px, py);
                first = false;
            } else {
                ctx.lineTo(px, py);
            }
            drawnCount += 1;
            prevPx = px;
            prevPy = py;
        }
        ctx.stroke();

        if (showOracle && oracleTrajectory.length > 0) {
            ctx.strokeStyle = '#66ff66';
            ctx.lineWidth = 2;
            ctx.beginPath();
            let oracleFirst = true;
            for (const point of oracleTrajectory) {
                const ox = Number(point?.x);
                const oy = Number(point?.y);
                if (!Number.isFinite(ox) || !Number.isFinite(oy) || oy < 0) {
                    continue;
                }
                const px = cx + (ox * pixelsPerMeter);
                const py = cy - (oy * pixelsPerMeter);
                if (oracleFirst) {
                    ctx.moveTo(px, py);
                    oracleFirst = false;
                } else {
                    ctx.lineTo(px, py);
                }
            }
            if (!oracleFirst) {
                ctx.stroke();
            }
        }

        if (showDistanceScale) {
            const scaleSegments = this.getDistanceScaleSegments(5, 30);
            if (scaleSegments.length > 0) {
                ctx.strokeStyle = '#ffffff';
                for (const seg of scaleSegments) {
                    const ax = Number(seg?.a?.x);
                    const ay = Number(seg?.a?.y);
                    const bx = Number(seg?.b?.x);
                    const by = Number(seg?.b?.y);
                    if (!Number.isFinite(ax) || !Number.isFinite(ay) || !Number.isFinite(bx) || !Number.isFinite(by)) {
                        continue;
                    }
                    let x0 = cx + (ax * pixelsPerMeter);
                    let y0 = cy - (ay * pixelsPerMeter);
                    let x1 = cx + (bx * pixelsPerMeter);
                    let y1 = cy - (by * pixelsPerMeter);
                    const topdownTickScale = 1.7;
                    const mx = (x0 + x1) * 0.5;
                    const my = (y0 + y1) * 0.5;
                    x0 = mx + (x0 - mx) * topdownTickScale;
                    y0 = my + (y0 - my) * topdownTickScale;
                    x1 = mx + (x1 - mx) * topdownTickScale;
                    y1 = my + (y1 - my) * topdownTickScale;
                    ctx.lineWidth = seg.s === 0 ? 4 : 3;
                    ctx.beginPath();
                    ctx.moveTo(x0, y0);
                    ctx.lineTo(x1, y1);
                    ctx.stroke();
                }
            }
        }

        ctx.fillStyle = '#ff3333';
        ctx.beginPath();
        ctx.arc(cx, cy, 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();

        // #region agent log
        if (this._agentTopdownLastLoggedFrame !== this.currentFrameIndex) {
            let signFlips = 0;
            let prevDxSign = null;
            let maxAbsDxDy = 0;
            for (let i = 1; i < displayRenderPoints.length; i++) {
                const dx = Number(displayRenderPoints[i].x) - Number(displayRenderPoints[i - 1].x);
                const dy = Number(displayRenderPoints[i].y) - Number(displayRenderPoints[i - 1].y);
                if (Math.abs(dy) < 1e-6) continue;
                const s = Math.sign(dx / dy);
                if (prevDxSign !== null && s !== 0 && s !== prevDxSign) {
                    signFlips += 1;
                }
                if (s !== 0) prevDxSign = s;
                maxAbsDxDy = Math.max(maxAbsDxDy, Math.abs(dx / dy));
            }
            fetch('http://127.0.0.1:7244/ingest/4b1a3fa9-dffd-42fc-a8f8-c8a4d88904be',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({runId:'post-fix-topdown-v3',hypothesisId:'H6',location:'visualizer.js:updateTopdownOverlay:drawn',message:'Topdown normalized path geometry',data:{frameIndex:this.currentFrameIndex,drawnCount,skippedNegativeY,skippedNonFinite,discontinuityBreaks,bounds:{pxMin:Number.isFinite(pxMin)?pxMin:null,pxMax:Number.isFinite(pxMax)?pxMax:null,pyMin:Number.isFinite(pyMin)?pyMin:null,pyMax:Number.isFinite(pyMax)?pyMax:null},pixelsPerMeter,cx,cy,signFlips,maxAbsDxDy,firstPoint:displayRenderPoints[0]||null,lastPoint:displayRenderPoints[displayRenderPoints.length-1]||null,oracleCount:Array.isArray(oracleTrajectory)?oracleTrajectory.length:0,displaySmoothing:Boolean(document.getElementById('toggle-topdown-pose-smooth')?.checked)},timestamp:Date.now()})}).catch(()=>{});
            this._agentTopdownLastLoggedFrame = this.currentFrameIndex;
        }
        // #endregion

        this.projectionDiagnostics.topdown_turn_sign = this.computeTurnSign(displayRenderPoints, 'x', 'y');
        this.projectionDiagnostics.topdown_calibrated = useCalibratedTopdownProjection ? 'on' : 'off';
        this.projectionDiagnostics.topdown_smooth = Boolean(document.getElementById('toggle-topdown-pose-smooth')?.checked) ? 'on' : 'off';
        this.projectionDiagnostics.planner_only = Boolean(document.getElementById('toggle-planner-only-trajectory')?.checked) ? 'on' : 'off';
        this.projectionDiagnostics.topdown_traj_display_trimmed_dynamic_horizon = (
            dynamicHorizonApplied && Number.isFinite(dynamicHorizonMeters)
        );
        this.projectionDiagnostics.topdown_traj_display_trimmed_dynamic_horizon_m = (
            Number.isFinite(dynamicHorizonMeters) ? Number(dynamicHorizonMeters) : null
        );
        this.projectionDiagnostics.topdown_traj_display_trimmed_points_raw = Number(trajectory.length);
        this.projectionDiagnostics.topdown_traj_display_trimmed_points_kept = Number(trajectoryTopdownDisplaySource.length);

    }

    getTopdownDisplayRenderPoints(renderPoints) {
        const smoothEnabled = Boolean(document.getElementById('toggle-topdown-pose-smooth')?.checked);
        if (!smoothEnabled || !Array.isArray(renderPoints) || renderPoints.length === 0) {
            this.topdownSmoothedTrajectory = null;
            this.topdownSmoothedFrameIndex = null;
            return renderPoints;
        }

        const isSequential = (
            this.topdownSmoothedFrameIndex !== null &&
            this.currentFrameIndex === this.topdownSmoothedFrameIndex + 1
        );
        const sameLength = (
            Array.isArray(this.topdownSmoothedTrajectory) &&
            this.topdownSmoothedTrajectory.length === renderPoints.length
        );

        if (!isSequential || !sameLength) {
            this.topdownSmoothedTrajectory = renderPoints.map((p) => ({ ...p }));
            this.topdownSmoothedFrameIndex = this.currentFrameIndex;
            return this.topdownSmoothedTrajectory;
        }

        const alpha = this.topdownSmoothingAlpha;
        for (let i = 0; i < renderPoints.length; i++) {
            const prev = this.topdownSmoothedTrajectory[i];
            const cur = renderPoints[i];
            prev.x = (1 - alpha) * prev.x + alpha * cur.x;
            prev.y = (1 - alpha) * prev.y + alpha * cur.y;
        }
        this.topdownSmoothedFrameIndex = this.currentFrameIndex;
        return this.topdownSmoothedTrajectory;
    }

    updatePerceptionData() {
        if (!this.currentFrameData || !this.currentFrameData.perception) return;
        
        const p = this.currentFrameData.perception;
        
        // Update both individual tab and all-data tab
        const updateField = (id, value) => {
            const elem = document.getElementById(id);
            const allElem = document.getElementById('all-' + id);
            if (elem) elem.textContent = value;
            if (allElem) allElem.textContent = value;
        };
        updateField('perception-method', p.detection_method || '-');
        updateField('perception-confidence', p.confidence !== undefined ? p.confidence.toFixed(3) : '-');
        updateField('perception-num-lanes', p.num_lanes_detected || '-');

        const method = (p.detection_method || '').toLowerCase();
        const isCv = method === 'cv';
        const isSeg = method === 'segmentation';
        const hasModelFitPoints = Boolean(
            (Array.isArray(p.fit_points_left) && p.fit_points_left.length > 0) ||
            (Array.isArray(p.fit_points_right) && p.fit_points_right.length > 0)
        );

        // Disable fit points toggle when not using CV detection
        const fitToggle = document.getElementById('toggle-fit-points');
        if (fitToggle) {
            const fitLabel = fitToggle.closest('label');
            fitToggle.disabled = !isCv;
            if (!isCv) {
                fitToggle.checked = false;
            }
            if (fitLabel) {
                fitLabel.style.opacity = isCv ? '1.0' : '0.4';
            }
        }

        const segMaskToggle = document.getElementById('toggle-seg-mask');
        if (segMaskToggle) {
            const segLabel = segMaskToggle.closest('label');
            segMaskToggle.disabled = !isSeg;
            if (!isSeg) {
                segMaskToggle.checked = false;
            }
            if (segLabel) {
                segLabel.style.opacity = isSeg ? '1.0' : '0.4';
            }
        }
        const segPointsToggle = document.getElementById('toggle-seg-fit-points');
        if (segPointsToggle) {
            const segLabel = segPointsToggle.closest('label');
            segPointsToggle.disabled = !(isSeg || hasModelFitPoints);
            if (!(isSeg || hasModelFitPoints)) {
                segPointsToggle.checked = false;
            }
            if (segLabel) {
                segLabel.style.opacity = (isSeg || hasModelFitPoints) ? '1.0' : '0.4';
            }
        }
        const left_lane_line_x = p.left_lane_line_x !== undefined ? p.left_lane_line_x : (p.left_lane_x !== undefined ? p.left_lane_x : undefined);  // Backward compatibility
        const right_lane_line_x = p.right_lane_line_x !== undefined ? p.right_lane_line_x : (p.right_lane_x !== undefined ? p.right_lane_x : undefined);  // Backward compatibility
        
        updateField('perception-left-x', left_lane_line_x !== undefined ? `${left_lane_line_x.toFixed(3)}m` : '-');
        updateField('perception-right-x', right_lane_line_x !== undefined ? `${right_lane_line_x.toFixed(3)}m` : '-');
        
        if (left_lane_line_x !== undefined && right_lane_line_x !== undefined) {
            // FIXED: Calculate width using simple distance scaling
            // The recorded left_lane_line_x and right_lane_line_x are at 8.0m
            // Width scales linearly with distance (for same camera FOV)
            // If lines align at tunableDistance, use that for width calculation
            const recordedDistance = this.currentFrameData.vehicle && this.currentFrameData.vehicle.ground_truth_lookahead_distance
                ? this.currentFrameData.vehicle.ground_truth_lookahead_distance
                : 8.0;
            const tunableDistance = this.groundTruthDistance; // Distance from slider (where lines align)
            
            // Calculate width at recorded distance (raw perception width)
            const widthAtRecorded = right_lane_line_x - left_lane_line_x;
            updateField('perception-width', `${widthAtRecorded.toFixed(3)}m`);
        } else {
            updateField('perception-width', '-');
        }
        
        // NEW: Display stale data diagnostic fields
        const usingStale = p.using_stale_data !== undefined ? p.using_stale_data : false;
        
        // NEW: Show actual detected values when using stale data
        const actual_left = p.actual_detected_left_lane_x !== undefined && p.actual_detected_left_lane_x !== null ? p.actual_detected_left_lane_x : null;
        const actual_right = p.actual_detected_right_lane_x !== undefined && p.actual_detected_right_lane_x !== null ? p.actual_detected_right_lane_x : null;
        
        const showActual = usingStale && (actual_left !== null || actual_right !== null);
        
        // Show/hide actual detected rows
        const actualLeftRowIds = ['perception-actual-left-row', 'all-perception-actual-left-row'];
        const actualRightRowIds = ['perception-actual-right-row', 'all-perception-actual-right-row'];
        
        actualLeftRowIds.forEach(id => {
            const elem = document.getElementById(id);
            if (elem) {
                elem.style.display = (showActual && actual_left !== null) ? 'table-row' : 'none';
            }
        });
        
        actualRightRowIds.forEach(id => {
            const elem = document.getElementById(id);
            if (elem) {
                elem.style.display = (showActual && actual_right !== null) ? 'table-row' : 'none';
            }
        });
        
        // Update actual detected values
        if (showActual) {
            if (actual_left !== null) {
                updateField('perception-actual-left-x', `${actual_left.toFixed(3)}m`);
                updateField('all-perception-actual-left-x', `${actual_left.toFixed(3)}m`);
            }
            if (actual_right !== null) {
                updateField('perception-actual-right-x', `${actual_right.toFixed(3)}m`);
                updateField('all-perception-actual-right-x', `${actual_right.toFixed(3)}m`);
            }
        }
        updateField('perception-using-stale', usingStale ? 'YES ⚠️' : 'NO');
        updateField('all-perception-using-stale', usingStale ? 'YES ⚠️' : 'NO');
        
        const staleReason = p.stale_data_reason || '-';
        updateField('perception-stale-reason', staleReason);
        updateField('all-perception-stale-reason', staleReason);
        
        const rejectReason = p.reject_reason || '-';
        updateField('perception-reject-reason', rejectReason);
        updateField('all-perception-reject-reason', rejectReason);
        
        // NEW: Dynamic visibility based on stale_reason
        const isInstability = staleReason === 'perception_instability';
        const isJumpDetection = staleReason === 'jump_detection';
        
        // Show/hide instability diagnostic rows (width_change, center_shift)
        const instabilityRowIds = ['perception-instability-row', 'perception-instability-row-2', 
                                   'all-perception-instability-row', 'all-perception-instability-row-2'];
        instabilityRowIds.forEach(id => {
            const elem = document.getElementById(id);
            if (elem) {
                elem.style.display = isInstability ? 'table-row' : 'none';
            }
        });
        
        // Show/hide jump detection rows (left_jump, right_jump, jump_threshold)
        const jumpRowIds = ['perception-jump-row', 'perception-jump-row-2', 'perception-jump-row-3',
                            'all-perception-jump-row', 'all-perception-jump-row-2', 'all-perception-jump-row-3'];
        jumpRowIds.forEach(id => {
            const elem = document.getElementById(id);
            if (elem) {
                elem.style.display = isJumpDetection ? 'table-row' : 'none';
            }
        });
        
        // Calculate and display width_change and center_shift (only if instability)
        // NEW: Use stored values if available (from new diagnostic fields)
        if (isInstability) {
            // Prefer stored values (actual detected values and calculated changes from AV stack)
            const stored_width_change = p.instability_width_change !== undefined && p.instability_width_change !== null ? p.instability_width_change : null;
            const stored_center_shift = p.instability_center_shift !== undefined && p.instability_center_shift !== null ? p.instability_center_shift : null;
            
            if (stored_width_change !== null && stored_center_shift !== null) {
                // Use stored values (from AV stack) - these are the actual changes that triggered instability
                updateField('perception-width-change', `${stored_width_change.toFixed(3)}m`);
                updateField('all-perception-width-change', `${stored_width_change.toFixed(3)}m`);
                updateField('perception-center-shift', `${stored_center_shift.toFixed(3)}m`);
                updateField('all-perception-center-shift', `${stored_center_shift.toFixed(3)}m`);
            } else {
                // Fallback: Calculate from previous frame (for old recordings without diagnostic fields)
                if (this.previousPerceptionData && 
                    this.previousPerceptionData.left_lane_line_x !== null && 
                    this.previousPerceptionData.right_lane_line_x !== null &&
                    left_lane_line_x !== undefined && 
                    right_lane_line_x !== undefined) {
                    
                    const prev_width = this.previousPerceptionData.right_lane_line_x - this.previousPerceptionData.left_lane_line_x;
                    const prev_center = (this.previousPerceptionData.left_lane_line_x + this.previousPerceptionData.right_lane_line_x) / 2.0;
                    const current_width = right_lane_line_x - left_lane_line_x;
                    const current_center = (left_lane_line_x + right_lane_line_x) / 2.0;
                    const width_change = Math.abs(current_width - prev_width);
                    const center_shift = Math.abs(current_center - prev_center);
                    
                    const displayText = width_change < 0.001 ? '0.000m (fallback)' : `${width_change.toFixed(3)}m`;
                    const displayTextCenter = center_shift < 0.001 ? '0.000m (fallback)' : `${center_shift.toFixed(3)}m`;
                    
                    updateField('perception-width-change', displayText);
                    updateField('all-perception-width-change', displayText);
                    updateField('perception-center-shift', displayTextCenter);
                    updateField('all-perception-center-shift', displayTextCenter);
                } else {
                    updateField('perception-width-change', '-');
                    updateField('all-perception-width-change', '-');
                    updateField('perception-center-shift', '-');
                    updateField('all-perception-center-shift', '-');
                }
            }
            
            // Apply red color for instability
            const widthChangeElem = document.getElementById('perception-width-change');
            const allWidthChangeElem = document.getElementById('all-perception-width-change');
            const centerShiftElem = document.getElementById('perception-center-shift');
            const allCenterShiftElem = document.getElementById('all-perception-center-shift');
            
            if (widthChangeElem) widthChangeElem.style.color = '#ff6b6b';
            if (allWidthChangeElem) allWidthChangeElem.style.color = '#ff6b6b';
            if (centerShiftElem) centerShiftElem.style.color = '#ff6b6b';
            if (allCenterShiftElem) allCenterShiftElem.style.color = '#ff6b6b';
        } else {
            updateField('perception-width-change', '-');
            updateField('all-perception-width-change', '-');
            updateField('perception-center-shift', '-');
            updateField('all-perception-center-shift', '-');
        }
        
        // Jump detection fields (only if jump_detection)
        if (isJumpDetection) {
            const leftJump = p.left_jump_magnitude !== undefined ? p.left_jump_magnitude : null;
            updateField('perception-left-jump', leftJump !== null ? `${leftJump.toFixed(3)}m` : '-');
            updateField('all-perception-left-jump', leftJump !== null ? `${leftJump.toFixed(3)}m` : '-');
            
            const rightJump = p.right_jump_magnitude !== undefined ? p.right_jump_magnitude : null;
            updateField('perception-right-jump', rightJump !== null ? `${rightJump.toFixed(3)}m` : '-');
            updateField('all-perception-right-jump', rightJump !== null ? `${rightJump.toFixed(3)}m` : '-');
            
            const jumpThreshold = p.jump_threshold !== undefined ? p.jump_threshold : null;
            updateField('perception-jump-threshold', jumpThreshold !== null ? `${jumpThreshold.toFixed(2)}m` : '-');
            updateField('all-perception-jump-threshold', jumpThreshold !== null ? `${jumpThreshold.toFixed(2)}m` : '-');
        } else {
            updateField('perception-left-jump', '-');
            updateField('all-perception-left-jump', '-');
            updateField('perception-right-jump', '-');
            updateField('all-perception-right-jump', '-');
            updateField('perception-jump-threshold', '-');
            updateField('all-perception-jump-threshold', '-');
        }
        
        // NEW: Display perception health metrics
        const consecutiveBad = p.consecutive_bad_detection_frames !== undefined ? p.consecutive_bad_detection_frames : 0;
        const healthScore = p.perception_health_score !== undefined ? p.perception_health_score : 1.0;
        const healthStatus = p.perception_health_status || 'healthy';
        const badEvents = p.perception_bad_events || '-';
        const badEventsRecent = p.perception_bad_events_recent || '-';
        const clampEvents = p.perception_clamp_events || '-';
        const timestampFrozen = p.perception_timestamp_frozen ? 'YES ⚠️' : 'NO';
        
        // Color code health status
        let healthColor = '#4caf50'; // green
        if (healthStatus === 'degraded') healthColor = '#ff9800'; // orange
        else if (healthStatus === 'poor') healthColor = '#ff5722'; // deep orange
        else if (healthStatus === 'critical') healthColor = '#f44336'; // red
        
        updateField('perception-consecutive-bad', consecutiveBad.toString());
        updateField('all-perception-consecutive-bad', consecutiveBad.toString());
        
        updateField('perception-health-score', `${(healthScore * 100).toFixed(1)}%`);
        updateField('all-perception-health-score', `${(healthScore * 100).toFixed(1)}%`);
        
        const statusElem = document.getElementById('perception-health-status');
        const allStatusElem = document.getElementById('all-perception-health-status');
        if (statusElem) {
            statusElem.textContent = healthStatus;
            statusElem.style.color = healthColor;
        }
        if (allStatusElem) {
            allStatusElem.textContent = healthStatus;
            allStatusElem.style.color = healthColor;
        }
        updateField('perception-health-bad-events', badEvents);
        updateField('all-perception-health-bad-events', badEvents);
        updateField('perception-health-bad-events-recent', badEventsRecent);
        updateField('all-perception-health-bad-events-recent', badEventsRecent);
        updateField('perception-clamp-events', clampEvents);
        updateField('all-perception-clamp-events', clampEvents);
        updateField('perception-timestamp-frozen', timestampFrozen);
        updateField('all-perception-timestamp-frozen', timestampFrozen);
    }

    updateChainData() {
        if (!this.currentFrameData) return;
        const p = this.currentFrameData.perception || {};
        const t = this.currentFrameData.trajectory || {};
        const c = this.currentFrameData.control || {};
        const rp = t.reference_point || {};
        const meta = this.currentRecordingMeta || {};

        const set = (id, val) => {
            const el = document.getElementById(id);
            if (el) el.textContent = val;
        };
        const setColor = (id, color) => {
            const el = document.getElementById(id);
            if (el) el.style.color = color;
        };

        // --- Perception block ---
        set('chain-perc-method', p.detection_method || '-');
        set('chain-perc-confidence', p.confidence !== undefined ? p.confidence.toFixed(3) : '-');
        set('chain-perc-lanes', p.num_lanes_detected !== undefined ? p.num_lanes_detected : '-');

        const leftX = p.left_lane_line_x !== undefined ? p.left_lane_line_x : p.left_lane_x;
        const rightX = p.right_lane_line_x !== undefined ? p.right_lane_line_x : p.right_lane_x;
        const percCenter = (leftX !== undefined && rightX !== undefined)
            ? `${((leftX + rightX) / 2).toFixed(3)}m`
            : '-';
        set('chain-perc-center', percCenter);

        const usingStale = Boolean(p.using_stale_data);
        const staleReason = (p.stale_data_reason || '').replace(/\0/g, '').trim();
        const isBenignStale = usingStale && BENIGN_STALE_REASONS.has(staleReason);
        set('chain-perc-stale', usingStale ? (isBenignStale ? 'YES' : 'YES ⚠') : 'no');
        setColor('chain-perc-stale', isBenignStale ? '#888' : (usingStale ? '#ffa500' : '#4caf50'));
        set('chain-perc-stale-reason', staleReason || (usingStale ? '-' : 'none'));

        const percBlock = document.getElementById('chain-perception-block');
        if (percBlock) percBlock.style.borderColor = (usingStale && !isBenignStale) ? '#ffa500' : '#4caf50';

        // --- Trajectory block ---
        set('chain-traj-method', t.reference_point_method || rp.method || '-');
        set('chain-traj-ref-x', rp.x !== undefined ? `${rp.x.toFixed(3)}m` : '-');
        set('chain-traj-ref-speed', rp.velocity !== undefined ? `${rp.velocity.toFixed(2)} m/s` : '-');

        const trajPercCenter = t.perception_center_x !== undefined ? t.perception_center_x
            : rp.perception_center_x;
        set('chain-traj-perc-center', trajPercCenter !== undefined ? `${trajPercCenter.toFixed(3)}m` : '-');
        if (trajPercCenter !== undefined && rp.x !== undefined) {
            const diff = rp.x - trajPercCenter;
            set('chain-traj-vs-perc', `${diff.toFixed(3)}m ${diff > 0 ? '(right)' : '(left)'}`);
        } else {
            set('chain-traj-vs-perc', '-');
        }

        const rateClamped = (t.diag_ref_x_rate_limit_active || 0) > 0.5;
        set('chain-traj-rate-clamped', rateClamped ? 'YES ⚠' : 'no');
        setColor('chain-traj-rate-clamped', rateClamped ? '#ffa500' : '#4caf50');
        const trajBlock = document.getElementById('chain-trajectory-block');
        if (trajBlock) trajBlock.style.borderColor = rateClamped ? '#ffa500' : '#2196f3';

        // --- Control block ---
        set('chain-ctrl-mode', c.control_mode || '-');
        set('chain-ctrl-steering', c.steering !== undefined ? c.steering.toFixed(4) : '-');
        set('chain-ctrl-throttle', c.throttle !== undefined ? c.throttle.toFixed(4) : '-');
        set('chain-ctrl-brake', c.brake !== undefined ? c.brake.toFixed(4) : '-');
        set(
            'chain-ctrl-lateral-err',
            c.lateral_error_scored !== undefined
                ? `${c.lateral_error_scored.toFixed(3)}m (${c.lateral_error_frame || 'scored'})`
                : (c.lateral_error !== undefined ? `${c.lateral_error.toFixed(3)}m (ref_x)` : '-')
        );
        const ppStaleHold = c.pp_stale_hold_active > 0.5;
        set('chain-ctrl-pp-stale-hold', ppStaleHold ? (isBenignStale ? 'YES' : 'YES ⚠') : 'no');
        setColor('chain-ctrl-pp-stale-hold', (ppStaleHold && !isBenignStale) ? '#ffa500' : (ppStaleHold ? '#888' : ''));

        // --- Stale-propagation banner (suppressed for benign/designed stale reasons) ---
        const staleBanner = document.getElementById('chain-stale-banner');
        if (staleBanner) {
            if (usingStale && !isBenignStale) {
                staleBanner.style.display = '';
                staleBanner.textContent = `⚠ Stale perception propagating downstream — reason: ${staleReason || 'unknown'}`;
            } else {
                staleBanner.style.display = 'none';
            }
        }

        // --- Replay-mode locked-layer banner ---
        const replayBanner = document.getElementById('chain-replay-banner');
        if (replayBanner) {
            const recType = meta.recording_type || '';
            const isReplay = recType.includes('locked') || recType.includes('replay');
            if (isReplay) {
                const lockParts = [];
                if (meta.perception_lock_source_recording) lockParts.push(`perception locked from: ${meta.perception_lock_source_recording}`);
                if (meta.lock_source_recording) lockParts.push(`trajectory locked from: ${meta.lock_source_recording}`);
                if (meta.control_lock_source_recording) lockParts.push(`control locked from: ${meta.control_lock_source_recording}`);
                replayBanner.style.display = '';
                replayBanner.textContent = `Replay mode — ${lockParts.join('; ') || recType}`;
            } else {
                replayBanner.style.display = 'none';
            }
        }
    }

    updateTrajectoryData() {
        if (!this.currentFrameData || !this.currentFrameData.trajectory) return;
        
        const t = this.currentFrameData.trajectory;
        const rp = t.reference_point;
        
        const updateField = (id, value) => {
            const elem = document.getElementById(id);
            const allElem = document.getElementById('all-' + id);
            if (elem) elem.textContent = value;
            if (allElem) allElem.textContent = value;
        };
        
        if (rp) {
            updateField('trajectory-x', rp.x !== undefined ? `${rp.x.toFixed(3)}m` : '-');
            updateField('trajectory-y', rp.y !== undefined ? `${rp.y.toFixed(3)}m` : '-');
            updateField('trajectory-heading', rp.heading !== undefined ? `${(rp.heading * 180 / Math.PI).toFixed(2)}°` : '-');
            updateField('trajectory-velocity', rp.velocity !== undefined ? `${rp.velocity.toFixed(2)}m/s` : '-');
            
            if (t.reference_point_raw) {
                const rpr = t.reference_point_raw;
                updateField('trajectory-raw-x', rpr.x !== undefined ? `${rpr.x.toFixed(3)}m` : '-');
                updateField('trajectory-raw-y', rpr.y !== undefined ? `${rpr.y.toFixed(3)}m` : '-');
                updateField('trajectory-raw-heading', rpr.heading !== undefined ? `${(rpr.heading * 180 / Math.PI).toFixed(2)}°` : '-');
            }
            
            // NEW: Display debug information
            const method = t.reference_point_method || t.reference_point?.method || 'unknown';
            updateField('trajectory-method', method);
            
            const perceptionCenterX = t.perception_center_x !== undefined ? t.perception_center_x : 
                                     (t.reference_point?.perception_center_x !== undefined ? t.reference_point.perception_center_x : null);
            if (perceptionCenterX !== null && perceptionCenterX !== undefined) {
                updateField('trajectory-perception-center', `${perceptionCenterX.toFixed(3)}m`);
                
                // Calculate difference between trajectory and perception
                if (rp && rp.x !== undefined) {
                    const diff = rp.x - perceptionCenterX;
                    const diffStr = `${diff.toFixed(3)}m ${diff > 0 ? '(traj right)' : '(traj left)'}`;
                    updateField('trajectory-vs-perception', diffStr);
                } else {
                    updateField('trajectory-vs-perception', '-');
                }
            } else {
                updateField('trajectory-perception-center', '-');
                updateField('trajectory-vs-perception', '-');
            }
        }
    }

    updateProjectionData() {
        const updateField = (id, value) => {
            const elem = document.getElementById(id);
            if (elem) elem.textContent = value;
        };
        const d = this.projectionDiagnostics || {};
        updateField(
            'projection-main-first-visible-y',
            Number.isFinite(Number(d.main_first_visible_src_y_m))
                ? `${Number(d.main_first_visible_src_y_m).toFixed(2)} m`
                : '-'
        );
        updateField('projection-main-mirror-sanity', d.main_mirror_sanity || '-');
        updateField('projection-main-nearfield-blend', d.main_nearfield_blend || '-');
        updateField(
            'projection-main-nearfield-y-offset',
            Number.isFinite(Number(d.main_nearfield_y_offset_m))
                ? `${Number(d.main_nearfield_y_offset_m).toFixed(2)} m`
                : '-'
        );
        updateField(
            'projection-main-nearfield-blend-distance',
            Number.isFinite(Number(d.main_nearfield_blend_distance_m))
                ? `${Number(d.main_nearfield_blend_distance_m).toFixed(1)} m`
                : '-'
        );
        updateField('projection-source-turn-sign', d.source_turn_sign || '-');
        updateField('projection-main-turn-sign', d.main_turn_sign || '-');
        const fmtErr = (v) => {
            if (!Number.isFinite(Number(v))) return '-';
            const n = Number(v);
            const side = n > 0 ? 'right' : (n < 0 ? 'left' : 'center');
            return `${Math.abs(n).toFixed(3)} m (${side})`;
        };
        updateField('projection-lateral-error-5m', fmtErr(d.lateral_error_5m));
        updateField('projection-lateral-error-10m', fmtErr(d.lateral_error_10m));
        updateField('projection-lateral-error-15m', fmtErr(d.lateral_error_15m));
        updateField('projection-lateral-error-source', d.lateral_error_source || '-');
        const fmtDeg = (v) => {
            if (!Number.isFinite(Number(v))) return '-';
            const n = Number(v);
            const side = n > 0 ? 'right' : (n < 0 ? 'left' : 'aligned');
            return `${Math.abs(n).toFixed(2)} deg (${side})`;
        };
        const fmtRatio = (v) => {
            if (!Number.isFinite(Number(v))) return '-';
            return `${Number(v).toFixed(2)}x`;
        };
        updateField('projection-heading-delta-5m', fmtDeg(d.heading_delta_5m_deg));
        updateField('projection-heading-delta-10m', fmtDeg(d.heading_delta_10m_deg));
        updateField('projection-heading-delta-15m', fmtDeg(d.heading_delta_15m_deg));
        updateField('projection-curvature-ratio-5m', fmtRatio(d.curvature_ratio_5m));
        updateField('projection-curvature-ratio-10m', fmtRatio(d.curvature_ratio_10m));
        updateField('projection-curvature-ratio-15m', fmtRatio(d.curvature_ratio_15m));
        updateField('projection-turn-mismatch-source', d.turn_mismatch_source || '-');
        const fmtBool = (v) => {
            if (v === true) return 'on';
            if (v === false) return 'off';
            return '-';
        };
        const setTrajectoryWaterfallRowHighlight = (id, isActive, isFirst) => {
            const elem = document.getElementById(id);
            if (!elem) return;
            const row = elem.closest('tr');
            if (!row) return;
            row.classList.remove('waterfall-limiter-active', 'waterfall-first-limiter');
            if (isActive) {
                row.classList.add(isFirst ? 'waterfall-first-limiter' : 'waterfall-limiter-active');
            }
        };
        const fmtFlag = (v) => {
            if (v === true || Number(v) > 0.5) return 'on';
            if (v === false || (Number.isFinite(Number(v)) && Number(v) <= 0.5)) return 'off';
            return '-';
        };
        const fmtDynamicLimiterCode = (v) => {
            if (!Number.isFinite(Number(v))) return '-';
            const code = Number(v);
            const rounded = Math.round(code);
            const labelMap = {
                0: 'none',
                1: 'speed',
                2: 'curvature',
                3: 'confidence',
            };
            const label = labelMap[rounded] || 'unknown';
            if (Math.abs(code - rounded) > 1e-6) {
                return `${label} (${code.toFixed(2)})`;
            }
            return `${label} (${rounded})`;
        };
        const fmtGate = (state, expr) => {
            if (state === true) return `ON (${expr})`;
            if (state === false) return `OFF (${expr})`;
            return '-';
        };
        const headingZeroCenterA = Number(d.traj_heading_zero_gate_center_a);
        const headingZeroAOn = Number(d.traj_heading_zero_gate_center_a_on_threshold);
        const headingZeroAOff = Number(d.traj_heading_zero_gate_center_a_off_threshold);
        const headingZeroRawHeading = Number(d.traj_raw_ref_heading);
        const headingZeroHOn = Number(d.traj_heading_zero_gate_heading_on_threshold_rad);
        const headingZeroHOff = Number(d.traj_heading_zero_gate_heading_off_threshold_rad);
        const headingZeroExpr = (
            Number.isFinite(headingZeroCenterA) &&
            Number.isFinite(headingZeroRawHeading) &&
            Number.isFinite(headingZeroAOn) &&
            Number.isFinite(headingZeroAOff) &&
            Number.isFinite(headingZeroHOn) &&
            Number.isFinite(headingZeroHOff)
                ? (
                    d.traj_heading_zero_gate
                        ? `(|a|=${Math.abs(headingZeroCenterA).toFixed(4)}<=${headingZeroAOff.toFixed(4)} && |h|=${Math.abs(headingZeroRawHeading).toFixed(4)}<=${headingZeroHOff.toFixed(4)}) [hys-keep]`
                        : `(|a|=${Math.abs(headingZeroCenterA).toFixed(4)}<${headingZeroAOn.toFixed(4)} && |h|=${Math.abs(headingZeroRawHeading).toFixed(4)}<${headingZeroHOn.toFixed(4)}) [hys-on]`
                )
                : 'diag_heading_zero_gate_active > 0.5'
        );
        updateField('projection-traj-heading-zero-gate', fmtGate(d.traj_heading_zero_gate, headingZeroExpr));
        updateField(
            'projection-traj-heading-zero-gate-inputs',
            Number.isFinite(headingZeroCenterA) &&
            Number.isFinite(headingZeroRawHeading) &&
            Number.isFinite(headingZeroAOn) &&
            Number.isFinite(headingZeroAOff) &&
            Number.isFinite(headingZeroHOn) &&
            Number.isFinite(headingZeroHOff)
                ? `|a|=${Math.abs(headingZeroCenterA).toFixed(4)} (on<${headingZeroAOn.toFixed(4)}, off>${headingZeroAOff.toFixed(4)}), |h|=${Math.abs(headingZeroRawHeading).toFixed(4)}rad (on<${headingZeroHOn.toFixed(4)}, off>${headingZeroHOff.toFixed(4)})`
                : '-'
        );
        const smallHeadingRaw = Number(d.traj_raw_ref_heading);
        const smallHeadingThreshold = Number(d.traj_small_heading_gate_threshold_rad);
        const smallHeadingExpr = (
            Number.isFinite(smallHeadingRaw) && Number.isFinite(smallHeadingThreshold)
                ? `|${smallHeadingRaw.toFixed(4)} rad| ${d.traj_small_heading_gate ? '<' : '>='} ${smallHeadingThreshold.toFixed(4)}`
                : '|raw_ref_heading| < 0.01745 rad'
        );
        updateField('projection-traj-small-heading-gate', fmtGate(d.traj_small_heading_gate, smallHeadingExpr));
        updateField(
            'projection-traj-small-heading-gate-inputs',
            Number.isFinite(smallHeadingRaw) && Number.isFinite(smallHeadingThreshold)
                ? `|heading|=${Math.abs(smallHeadingRaw).toFixed(4)} rad / th=${smallHeadingThreshold.toFixed(4)}`
                : '-'
        );
        const mlMethod = String(d.traj_multilookahead_method || '').trim();
        const mlExpr = mlMethod ? `method == "${mlMethod}"` : 'diag_multi_lookahead_active > 0.5';
        updateField('projection-traj-multilookahead-active', fmtGate(d.traj_multilookahead_active, mlExpr));
        updateField(
            'projection-traj-smoothing-jump-reject',
            fmtGate(d.traj_smoothing_jump_reject, 'diag_smoothing_jump_reject > 0.5')
        );
        updateField(
            'projection-traj-ref-x-rate-limit-active',
            fmtGate(d.traj_ref_x_rate_limit_active, 'diag_ref_x_rate_limit_active > 0.5')
        );
        updateField(
            'projection-traj-raw-ref-heading',
            Number.isFinite(Number(d.traj_raw_ref_heading))
                ? `${Number(d.traj_raw_ref_heading).toFixed(3)} rad`
                : '-'
        );
        updateField(
            'projection-traj-smoothed-ref-heading',
            Number.isFinite(Number(d.traj_smoothed_ref_heading))
                ? `${Number(d.traj_smoothed_ref_heading).toFixed(3)} rad`
                : '-'
        );
        updateField(
            'projection-traj-heading-suppression-abs',
            Number.isFinite(Number(d.traj_heading_suppression_abs))
                ? `${Number(d.traj_heading_suppression_abs).toFixed(3)} rad`
                : '-'
        );
        updateField(
            'projection-traj-raw-ref-x',
            Number.isFinite(Number(d.traj_raw_ref_x))
                ? `${Number(d.traj_raw_ref_x).toFixed(3)} m`
                : '-'
        );
        updateField(
            'projection-traj-smoothed-ref-x',
            Number.isFinite(Number(d.traj_smoothed_ref_x))
                ? `${Number(d.traj_smoothed_ref_x).toFixed(3)} m`
                : '-'
        );
        updateField(
            'projection-traj-ref-x-suppression-abs',
            Number.isFinite(Number(d.traj_ref_x_suppression_abs))
                ? `${Number(d.traj_ref_x_suppression_abs).toFixed(3)} m`
                : '-'
        );
        if (Number.isFinite(Number(d.traj_smoothing_alpha)) && Number.isFinite(Number(d.traj_smoothing_alpha_x))) {
            updateField(
                'projection-traj-smoothing-alpha-pair',
                `${Number(d.traj_smoothing_alpha).toFixed(2)} / ${Number(d.traj_smoothing_alpha_x).toFixed(2)}`
            );
        } else {
            updateField('projection-traj-smoothing-alpha-pair', '-');
        }
        if (
            Number.isFinite(Number(d.traj_ml_heading_base)) &&
            Number.isFinite(Number(d.traj_ml_heading_far)) &&
            Number.isFinite(Number(d.traj_ml_heading_blended))
        ) {
            updateField(
                'projection-traj-ml-heading-breakdown',
                `${Number(d.traj_ml_heading_base).toFixed(3)} / ${Number(d.traj_ml_heading_far).toFixed(3)} / ${Number(d.traj_ml_heading_blended).toFixed(3)} rad`
            );
        } else {
            updateField('projection-traj-ml-heading-breakdown', '-');
        }
        updateField(
            'projection-traj-ml-blend-alpha',
            Number.isFinite(Number(d.traj_ml_blend_alpha))
                ? Number(d.traj_ml_blend_alpha).toFixed(2)
                : '-'
        );
        updateField(
            'projection-traj-dynamic-horizon-m',
            Number.isFinite(Number(d.traj_dynamic_horizon_m))
                ? `${Number(d.traj_dynamic_horizon_m).toFixed(2)} m`
                : '-'
        );
        if (
            Number.isFinite(Number(d.traj_dynamic_horizon_base_m)) &&
            Number.isFinite(Number(d.traj_dynamic_horizon_min_m)) &&
            Number.isFinite(Number(d.traj_dynamic_horizon_max_m))
        ) {
            updateField(
                'projection-traj-dynamic-horizon-bounds-m',
                `${Number(d.traj_dynamic_horizon_base_m).toFixed(2)} / ${Number(d.traj_dynamic_horizon_min_m).toFixed(2)} / ${Number(d.traj_dynamic_horizon_max_m).toFixed(2)}`
            );
        } else {
            updateField('projection-traj-dynamic-horizon-bounds-m', '-');
        }
        if (
            Number.isFinite(Number(d.traj_dynamic_horizon_speed_scale)) &&
            Number.isFinite(Number(d.traj_dynamic_horizon_curvature_scale)) &&
            Number.isFinite(Number(d.traj_dynamic_horizon_confidence_scale)) &&
            Number.isFinite(Number(d.traj_dynamic_horizon_final_scale))
        ) {
            updateField(
                'projection-traj-dynamic-horizon-scales',
                `${Number(d.traj_dynamic_horizon_speed_scale).toFixed(2)} / ${Number(d.traj_dynamic_horizon_curvature_scale).toFixed(2)} / ${Number(d.traj_dynamic_horizon_confidence_scale).toFixed(2)} / ${Number(d.traj_dynamic_horizon_final_scale).toFixed(2)}`
            );
        } else {
            updateField('projection-traj-dynamic-horizon-scales', '-');
        }
        if (
            Number.isFinite(Number(d.traj_dynamic_horizon_speed_mps)) &&
            Number.isFinite(Number(d.traj_dynamic_horizon_curvature_abs)) &&
            Number.isFinite(Number(d.traj_dynamic_horizon_confidence_used))
        ) {
            updateField(
                'projection-traj-dynamic-horizon-inputs',
                `${Number(d.traj_dynamic_horizon_speed_mps).toFixed(2)} m/s / ${Number(d.traj_dynamic_horizon_curvature_abs).toFixed(4)} / ${Number(d.traj_dynamic_horizon_confidence_used).toFixed(2)}`
            );
        } else {
            updateField('projection-traj-dynamic-horizon-inputs', '-');
        }
        updateField(
            'projection-traj-dynamic-horizon-limiter-code',
            fmtDynamicLimiterCode(d.traj_dynamic_horizon_limiter_code)
        );
        updateField(
            'projection-traj-dynamic-horizon-applied',
            fmtGate(d.traj_dynamic_horizon_applied, 'diag_dynamic_effective_horizon_applied > 0.5')
        );
        updateField(
            'projection-traj-speed-horizon-guardrail-active',
            fmtGate(
                d.traj_speed_horizon_guardrail_active,
                'diag_speed_horizon_guardrail_active > 0.5'
            )
        );
        updateField(
            'projection-traj-speed-horizon-guardrail-margin-m',
            Number.isFinite(Number(d.traj_speed_horizon_guardrail_margin_m))
                ? `${Number(d.traj_speed_horizon_guardrail_margin_m).toFixed(2)} m`
                : '-'
        );
        if (
            Number.isFinite(Number(d.traj_speed_horizon_guardrail_allowed_speed_mps)) &&
            Number.isFinite(Number(d.traj_speed_horizon_guardrail_target_speed_before_mps)) &&
            Number.isFinite(Number(d.traj_speed_horizon_guardrail_target_speed_after_mps))
        ) {
            updateField(
                'projection-traj-speed-horizon-guardrail-speeds',
                `${Number(d.traj_speed_horizon_guardrail_allowed_speed_mps).toFixed(2)} / ${Number(d.traj_speed_horizon_guardrail_target_speed_before_mps).toFixed(2)} / ${Number(d.traj_speed_horizon_guardrail_target_speed_after_mps).toFixed(2)}`
            );
        } else {
            updateField('projection-traj-speed-horizon-guardrail-speeds', '-');
        }
        if (
            Number.isFinite(Number(d.traj_speed_horizon_guardrail_time_headway_s)) &&
            Number.isFinite(Number(d.traj_speed_horizon_guardrail_margin_buffer_m))
        ) {
            updateField(
                'projection-traj-speed-horizon-guardrail-params',
                `${Number(d.traj_speed_horizon_guardrail_time_headway_s).toFixed(2)} s / ${Number(d.traj_speed_horizon_guardrail_margin_buffer_m).toFixed(2)} m`
            );
        } else {
            updateField('projection-traj-speed-horizon-guardrail-params', '-');
        }
        updateField(
            'projection-traj-far-band-cap-active',
            fmtGate(
                d.traj_far_band_contribution_limited_active,
                'diag_far_band_contribution_limited_active > 0.5'
            )
        );
        if (
            Number.isFinite(Number(d.traj_far_band_contribution_limit_start_m)) &&
            Number.isFinite(Number(d.traj_far_band_contribution_limit_gain))
        ) {
            updateField(
                'projection-traj-far-band-cap-params',
                `${Number(d.traj_far_band_contribution_limit_start_m).toFixed(1)} m / ${Number(d.traj_far_band_contribution_limit_gain).toFixed(2)}`
            );
        } else {
            updateField('projection-traj-far-band-cap-params', '-');
        }
        updateField(
            'projection-traj-far-band-cap-scale-mean',
            Number.isFinite(Number(d.traj_far_band_contribution_scale_mean_12_20m))
                ? Number(d.traj_far_band_contribution_scale_mean_12_20m).toFixed(2)
                : '-'
        );
        updateField(
            'projection-traj-far-band-cap-limited-frac',
            Number.isFinite(Number(d.traj_far_band_contribution_limited_frac_12_20m))
                ? Number(d.traj_far_band_contribution_limited_frac_12_20m).toFixed(2)
                : '-'
        );
        updateField(
            'projection-traj-x-clip-count',
            Number.isFinite(Number(d.traj_x_clip_count)) ? Number(d.traj_x_clip_count).toFixed(0) : '-'
        );
        const xClipCount = Number(d.traj_x_clip_count);
        updateField(
            'projection-traj-heavy-x-clipping',
            fmtGate(
                d.traj_heavy_x_clipping,
                Number.isFinite(xClipCount) ? `${xClipCount.toFixed(1)} >= 8.0` : 'x_clip_count >= 8.0'
            )
        );
        updateField(
            'projection-traj-preclip-abs-max',
            Number.isFinite(Number(d.traj_preclip_abs_max))
                ? `${Number(d.traj_preclip_abs_max).toFixed(2)} m`
                : '-'
        );
        updateField(
            'projection-traj-preclip-abs-p95',
            Number.isFinite(Number(d.traj_preclip_abs_p95))
                ? `${Number(d.traj_preclip_abs_p95).toFixed(2)} m`
                : '-'
        );
        updateField(
            'projection-traj-preclip-mean-0-8m',
            Number.isFinite(Number(d.traj_preclip_mean_0_8m))
                ? `${Number(d.traj_preclip_mean_0_8m).toFixed(2)} m`
                : '-'
        );
        updateField(
            'projection-traj-preclip-mean-8-12m',
            Number.isFinite(Number(d.traj_preclip_mean_8_12m))
                ? `${Number(d.traj_preclip_mean_8_12m).toFixed(2)} m`
                : '-'
        );
        updateField(
            'projection-traj-preclip-mean-12-20m',
            Number.isFinite(Number(d.traj_preclip_mean_12_20m))
                ? `${Number(d.traj_preclip_mean_12_20m).toFixed(2)} m`
                : '-'
        );
        updateField(
            'projection-traj-preclip-lane-source-abs-mean-12-20m',
            Number.isFinite(Number(d.traj_preclip_lane_source_abs_mean_12_20m))
                ? `${Number(d.traj_preclip_lane_source_abs_mean_12_20m).toFixed(2)} m`
                : '-'
        );
        updateField(
            'projection-traj-preclip-distance-scale-abs-mean-12-20m',
            Number.isFinite(Number(d.traj_preclip_distance_scale_abs_mean_12_20m))
                ? `${Number(d.traj_preclip_distance_scale_abs_mean_12_20m).toFixed(2)} m`
                : '-'
        );
        updateField(
            'projection-traj-preclip-camera-offset-abs-mean-12-20m',
            Number.isFinite(Number(d.traj_preclip_camera_offset_abs_mean_12_20m))
                ? `${Number(d.traj_preclip_camera_offset_abs_mean_12_20m).toFixed(2)} m`
                : '-'
        );
        updateField(
            'projection-traj-preclip-distance-scale-mean-12-20m',
            Number.isFinite(Number(d.traj_preclip_distance_scale_mean_12_20m))
                ? `${Number(d.traj_preclip_distance_scale_mean_12_20m).toFixed(2)} m`
                : '-'
        );
        updateField(
            'projection-traj-preclip-lane-source-mean-12-20m',
            Number.isFinite(Number(d.traj_preclip_lane_source_mean_12_20m))
                ? `${Number(d.traj_preclip_lane_source_mean_12_20m).toFixed(2)} m`
                : '-'
        );
        updateField(
            'projection-traj-preclip-camera-offset-mean-12-20m',
            Number.isFinite(Number(d.traj_preclip_camera_offset_mean_12_20m))
                ? `${Number(d.traj_preclip_camera_offset_mean_12_20m).toFixed(2)} m`
                : '-'
        );
        updateField(
            'projection-traj-postclip-mean-12-20m',
            Number.isFinite(Number(d.traj_postclip_mean_12_20m))
                ? `${Number(d.traj_postclip_mean_12_20m).toFixed(2)} m`
                : '-'
        );
        updateField(
            'projection-traj-postclip-nearclip-frac-12-20m',
            Number.isFinite(Number(d.traj_postclip_nearclip_frac_12_20m))
                ? `${(Number(d.traj_postclip_nearclip_frac_12_20m) * 100.0).toFixed(0)}%`
                : '-'
        );
        updateField(
            'projection-traj-front-frame-delta',
            Number.isFinite(Number(d.traj_front_frame_delta))
                ? Number(d.traj_front_frame_delta).toFixed(0)
                : '-'
        );
        updateField(
            'projection-traj-front-unity-dt-ms',
            Number.isFinite(Number(d.traj_front_unity_dt_ms))
                ? Number(d.traj_front_unity_dt_ms).toFixed(2)
                : '-'
        );
        updateField(
            'projection-traj-overlay-snap-risk',
            fmtGate(d.traj_overlay_snap_risk, 'sync traj/control status is misaligned or missing')
        );
        updateField(
            'projection-traj-contract-misaligned-risk',
            fmtGate(d.traj_contract_misaligned_risk, 'sync traj/control status is misaligned or missing')
        );
        const frameDeltaRiskExpr = Number.isFinite(Number(d.traj_front_frame_delta)) && Number.isFinite(Number(d.traj_cadence_frame_delta_threshold))
            ? `frameΔ=${Number(d.traj_front_frame_delta).toFixed(1)} >= ${Number(d.traj_cadence_frame_delta_threshold).toFixed(1)}`
            : 'frameΔ exceeds threshold';
        const unityDtRiskExpr = Number.isFinite(Number(d.traj_front_unity_dt_ms)) && Number.isFinite(Number(d.traj_cadence_unity_dt_threshold_ms))
            ? `|unityΔt|=${Math.abs(Number(d.traj_front_unity_dt_ms)).toFixed(1)}ms >= ${Number(d.traj_cadence_unity_dt_threshold_ms).toFixed(1)}ms`
            : '|unityΔt| exceeds threshold';
        const cadenceExpr = `${frameDeltaRiskExpr} OR ${unityDtRiskExpr}`;
        updateField('projection-traj-cadence-risk', fmtGate(d.traj_cadence_risk, cadenceExpr));
        const cadencePolicy = String(d.traj_cadence_policy || 'unknown').toLowerCase();
        const cadencePolicyLabel = cadencePolicy || 'unknown';
        const cadenceFrameDeltaThreshold = Number(d.traj_cadence_frame_delta_threshold);
        const cadenceUnityDtThresholdMs = Number(d.traj_cadence_unity_dt_threshold_ms);
        if (Number.isFinite(cadenceFrameDeltaThreshold) && Number.isFinite(cadenceUnityDtThresholdMs)) {
            updateField(
                'projection-traj-cadence-policy',
                `${cadencePolicyLabel} (frameΔ>=${cadenceFrameDeltaThreshold.toFixed(0)}, |dt|>=${cadenceUnityDtThresholdMs.toFixed(0)}ms)`
            );
        } else {
            updateField('projection-traj-cadence-policy', '-');
        }
        updateField(
            'projection-traj-control-curv-ratio-10m',
            Number.isFinite(Number(d.traj_control_curv_ratio_10m))
                ? `${Number(d.traj_control_curv_ratio_10m).toFixed(2)}x`
                : '-'
        );
        const ratio10 = Number(d.traj_control_curv_ratio_10m);
        updateField(
            'projection-traj-underturn-10m-flag',
            fmtGate(
                d.traj_underturn_10m_flag,
                Number.isFinite(ratio10) ? `ratio10=${ratio10.toFixed(2)} < 0.60` : 'curvature_ratio_10m < 0.60'
            )
        );
        updateField(
            'projection-traj-band-err-0-8m',
            Number.isFinite(Number(d.traj_band_err_0_8m))
                ? `${Number(d.traj_band_err_0_8m).toFixed(2)} m`
                : '-'
        );
        updateField(
            'projection-traj-band-err-8-12m',
            Number.isFinite(Number(d.traj_band_err_8_12m))
                ? `${Number(d.traj_band_err_8_12m).toFixed(2)} m`
                : '-'
        );
        updateField(
            'projection-traj-band-err-12-20m',
            Number.isFinite(Number(d.traj_band_err_12_20m))
                ? `${Number(d.traj_band_err_12_20m).toFixed(2)} m`
                : '-'
        );
        updateField(
            'projection-traj-band-absx-max-12-20m',
            Number.isFinite(Number(d.traj_band_absx_max_12_20m))
                ? `${Number(d.traj_band_absx_max_12_20m).toFixed(2)} m`
                : '-'
        );
        updateField(
            'projection-traj-band-nearclip-frac-12-20m',
            Number.isFinite(Number(d.traj_band_nearclip_frac_12_20m))
                ? `${(Number(d.traj_band_nearclip_frac_12_20m) * 100.0).toFixed(0)}%`
                : '-'
        );
        updateField('projection-traj-dominant-failure-band', d.traj_dominant_failure_band || '-');
        updateField('projection-traj-triage-hint', d.traj_triage_hint || '-');
        updateField('projection-traj-waterfall-source', d.traj_waterfall_source || '-');

        // Highlight trajectory limiter path: first active stage in red, other active stages in amber.
        const firstTrajectoryLimiter = d.traj_heading_zero_gate
            ? 'heading_zero'
            : d.traj_small_heading_gate
                ? 'small_heading'
                : d.traj_smoothing_jump_reject
                    ? 'smoothing_jump'
                    : d.traj_ref_x_rate_limit_active
                        ? 'refx_rate'
                        : (Number(d.traj_x_clip_count) > 0.5 || d.traj_heavy_x_clipping)
                            ? 'x_clip'
                            : d.traj_dynamic_horizon_applied
                                ? 'dynamic_horizon'
                                : null;
        const trajStageRows = {
            heading_zero: ['projection-traj-heading-zero-gate'],
            small_heading: ['projection-traj-small-heading-gate'],
            smoothing_jump: ['projection-traj-smoothing-jump-reject'],
            refx_rate: ['projection-traj-ref-x-rate-limit-active'],
            x_clip: [
                'projection-traj-x-clip-count',
                'projection-traj-heavy-x-clipping',
                'projection-traj-postclip-nearclip-frac-12-20m',
            ],
            dynamic_horizon: [
                'projection-traj-dynamic-horizon-m',
                'projection-traj-dynamic-horizon-scales',
                'projection-traj-dynamic-horizon-limiter-code',
                'projection-traj-dynamic-horizon-applied',
            ],
        };
        const trajStageActive = {
            heading_zero: !!d.traj_heading_zero_gate,
            small_heading: !!d.traj_small_heading_gate,
            smoothing_jump: !!d.traj_smoothing_jump_reject,
            refx_rate: !!d.traj_ref_x_rate_limit_active,
            x_clip: Number(d.traj_x_clip_count) > 0.5 || !!d.traj_heavy_x_clipping,
            dynamic_horizon: !!d.traj_dynamic_horizon_applied,
        };
        for (const stageName of Object.keys(trajStageRows)) {
            for (const rowId of trajStageRows[stageName]) {
                setTrajectoryWaterfallRowHighlight(
                    rowId,
                    trajStageActive[stageName],
                    firstTrajectoryLimiter === stageName
                );
            }
        }
        updateField('projection-sync-overall-status', d.sync_overall_status || '-');
        updateField('projection-sync-traj-status', d.sync_traj_status || '-');
        updateField('projection-sync-control-status', d.sync_control_status || '-');
        updateField(
            'projection-sync-window-ms',
            Number.isFinite(Number(d.sync_window_ms)) ? Number(d.sync_window_ms).toFixed(1) : '-'
        );
        updateField(
            'projection-sync-cam-traj-dt-ms',
            Number.isFinite(Number(d.sync_dt_cam_traj_ms)) ? Number(d.sync_dt_cam_traj_ms).toFixed(2) : '-'
        );
        updateField(
            'projection-sync-cam-control-dt-ms',
            Number.isFinite(Number(d.sync_dt_cam_control_ms)) ? Number(d.sync_dt_cam_control_ms).toFixed(2) : '-'
        );
        updateField(
            'projection-sync-cam-vehicle-dt-ms',
            Number.isFinite(Number(d.sync_dt_cam_vehicle_ms)) ? Number(d.sync_dt_cam_vehicle_ms).toFixed(2) : '-'
        );
        updateField('projection-sync-traj-reason', d.sync_traj_reason || '-');
        updateField('projection-sync-control-reason', d.sync_control_reason || '-');
        updateField('projection-clock-front-ts-reused', fmtFlag(d.clock_front_ts_reused));
        updateField('projection-clock-front-ts-nonmono', fmtFlag(d.clock_front_ts_nonmonotonic));
        updateField('projection-clock-front-id-reused', fmtFlag(d.clock_front_id_reused));
        updateField('projection-clock-front-negative-delta', fmtFlag(d.clock_front_negative_delta));
        updateField('projection-clock-front-jump', fmtFlag(d.clock_front_jump));
        updateField('projection-clock-top-ts-reused', fmtFlag(d.clock_top_ts_reused));
        updateField('projection-clock-top-ts-nonmono', fmtFlag(d.clock_top_ts_nonmonotonic));
        updateField('projection-clock-top-id-reused', fmtFlag(d.clock_top_id_reused));
        updateField('projection-clock-top-negative-delta', fmtFlag(d.clock_top_negative_delta));
        updateField('projection-clock-top-jump', fmtFlag(d.clock_top_jump));
        const fmtPx = (v) => Number.isFinite(Number(v)) ? `${Number(v).toFixed(1)} px` : '-';
        updateField('projection-right-fiducial-err-5m', fmtPx(d.right_fiducial_err_5m));
        updateField('projection-right-fiducial-err-10m', fmtPx(d.right_fiducial_err_10m));
        updateField('projection-right-fiducial-err-15m', fmtPx(d.right_fiducial_err_15m));
        updateField('projection-right-fiducial-err-mean', fmtPx(d.right_fiducial_err_mean));
        updateField('projection-right-fiducial-err-max', fmtPx(d.right_fiducial_err_max));
        updateField('projection-right-fiducial-source', d.right_fiducial_source || '-');
        updateField('projection-topdown-turn-sign', d.topdown_turn_sign || '-');
        updateField('projection-topdown-calibrated', d.topdown_calibrated ?? '-');
        updateField('projection-topdown-smooth', d.topdown_smooth ?? '-');
        updateField('projection-planner-only', d.planner_only ?? '-');
    }

    computeLongitudinalMetrics(currentFrame, prevFrame, prevPrevFrame) {
        const currVehicle = currentFrame ? currentFrame.vehicle : null;
        const prevVehicle = prevFrame ? prevFrame.vehicle : null;
        const prevPrevVehicle = prevPrevFrame ? prevPrevFrame.vehicle : null;
        if (!currVehicle || currVehicle.speed === undefined || currVehicle.speed === null) {
            return { accel: null, jerk: null };
        }

        const currTime = currVehicle.timestamp ?? currentFrame?.camera?.timestamp ?? null;
        const prevTime = prevVehicle?.timestamp ?? prevFrame?.camera?.timestamp ?? null;
        const prevPrevTime = prevPrevVehicle?.timestamp ?? prevPrevFrame?.camera?.timestamp ?? null;

        let accel = null;
        let jerk = null;
        if (prevVehicle && prevVehicle.speed !== undefined && prevVehicle.speed !== null && currTime !== null && prevTime !== null) {
            const dt = currTime - prevTime;
            if (dt > 1e-6) {
                accel = (currVehicle.speed - prevVehicle.speed) / dt;
            }
        }
        if (
            accel !== null
            && prevPrevVehicle
            && prevPrevVehicle.speed !== undefined
            && prevPrevVehicle.speed !== null
            && prevTime !== null
            && prevPrevTime !== null
        ) {
            const dtPrev = prevTime - prevPrevTime;
            const dtCurr = currTime !== null && prevTime !== null ? (currTime - prevTime) : null;
            if (dtPrev > 1e-6 && dtCurr !== null && dtCurr > 1e-6) {
                const prevAccel = (prevVehicle.speed - prevPrevVehicle.speed) / dtPrev;
                jerk = (accel - prevAccel) / dtCurr;
            }
        }

        return { accel, jerk };
    }

    updateControlData() {
        if (!this.currentFrameData || !this.currentFrameData.control) return;
        
        const c = this.currentFrameData.control;
        const t = this.currentFrameData.trajectory || null;
        const ref = t ? t.reference_point : null;
        
        const updateField = (id, value) => {
            const elem = document.getElementById(id);
            const allElem = document.getElementById('all-' + id);
            if (elem) elem.textContent = value;
            if (allElem) allElem.textContent = value;
        };
        const setControlRowVisible = (id, visible) => {
            [id, `all-${id}`].forEach((fieldId) => {
                const elem = document.getElementById(fieldId);
                if (!elem) return;
                const row = elem.closest('tr');
                if (row) row.style.display = visible ? '' : 'none';
            });
        };
        
        updateField('control-steering', c.steering !== undefined ? c.steering.toFixed(4) : '-');
        updateField('control-throttle', c.throttle !== undefined ? c.throttle.toFixed(4) : '-');
        updateField('control-brake', c.brake !== undefined ? c.brake.toFixed(4) : '-');
        const longitudinal = this.currentLongitudinalMetrics || { accel: null, jerk: null };
        updateField(
            'control-accel',
            longitudinal.accel !== null && longitudinal.accel !== undefined
                ? `${longitudinal.accel.toFixed(2)} m/s²`
                : '-'
        );
        updateField(
            'control-jerk',
            longitudinal.jerk !== null && longitudinal.jerk !== undefined
                ? `${longitudinal.jerk.toFixed(2)} m/s³`
                : '-'
        );
        updateField('control-ref-x', ref && ref.x !== undefined ? `${ref.x.toFixed(3)}m` : '-');
        updateField('control-ref-y', ref && ref.y !== undefined ? `${ref.y.toFixed(3)}m` : '-');
        updateField(
            'control-ref-heading',
            ref && ref.heading !== undefined ? `${(ref.heading * 180 / Math.PI).toFixed(2)}°` : '-'
        );
        updateField(
            'control-ref-speed',
            ref && ref.velocity !== undefined ? `${ref.velocity.toFixed(2)} m/s` : '-'
        );
        updateField('control-lateral-error', c.lateral_error !== undefined ? `${c.lateral_error.toFixed(3)}m` : '-');
        updateField(
            'control-lateral-error-scored',
            c.lateral_error_scored !== undefined
                ? `${c.lateral_error_scored.toFixed(3)}m (${c.lateral_error_frame || 'scored'})`
                : '-'
        );
        updateField('control-heading-error', c.heading_error !== undefined ? `${(c.heading_error * 180 / Math.PI).toFixed(2)}°` : '-');
        updateField('control-total-error', c.total_error !== undefined ? c.total_error.toFixed(4) : '-');
        updateField('control-total-error-scaled', c.total_error_scaled !== undefined ? c.total_error_scaled.toFixed(4) : '-');
        updateField('control-feedforward-steering', c.feedforward_steering !== undefined ? c.feedforward_steering.toFixed(4) : '-');
        updateField('control-feedback-steering', c.feedback_steering !== undefined ? c.feedback_steering.toFixed(4) : '-');
        updateField(
            'control-straight-sign-flip-override',
            c.straight_sign_flip_override_active !== undefined
                ? (c.straight_sign_flip_override_active ? 'YES' : 'NO')
                : '-'
        );
        updateField('control-pid-integral', c.pid_integral !== undefined ? c.pid_integral.toFixed(4) : '-');
        updateField('control-pid-derivative', c.pid_derivative !== undefined ? c.pid_derivative.toFixed(4) : '-');
        updateField('control-pid-error', c.pid_error !== undefined ? c.pid_error.toFixed(4) : '-');
        // Pure Pursuit diagnostics
        const ppContainer = document.getElementById('control-pp-section');
        if (ppContainer) {
            const isPP = c.control_mode === 'pure_pursuit';
            ppContainer.style.display = isPP ? '' : 'none';
            if (isPP) {
                updateField('control-pp-alpha', c.pp_alpha !== undefined ? `${(c.pp_alpha * 180 / Math.PI).toFixed(2)}°` : '-');
                updateField('control-pp-lookahead', c.pp_lookahead_distance !== undefined ? `${c.pp_lookahead_distance.toFixed(2)}m` : '-');
                updateField('control-pp-geometric', c.pp_geometric_steering !== undefined ? c.pp_geometric_steering.toFixed(4) : '-');
                updateField('control-pp-feedback', c.pp_feedback_steering !== undefined ? c.pp_feedback_steering.toFixed(4) : '-');
                updateField('control-pp-jump-clamped', c.pp_ref_jump_clamped > 0.5 ? 'YES' : 'NO');
                updateField('control-pp-stale-hold', c.pp_stale_hold_active > 0.5 ? 'YES' : 'NO');
                const bypassActive = c.pp_pipeline_bypass_active > 0.5;
                updateField('control-pp-pipeline-bypass', bypassActive ? 'YES' : 'NO');
            }
        }
        updateField(
            'control-target-speed-raw',
            c.target_speed_raw !== undefined ? `${c.target_speed_raw.toFixed(2)} m/s` : '-'
        );
        updateField(
            'control-target-speed-post-limits',
            c.target_speed_post_limits !== undefined ? `${c.target_speed_post_limits.toFixed(2)} m/s` : '-'
        );
        updateField(
            'control-target-speed-planned',
            c.target_speed_planned !== undefined ? `${c.target_speed_planned.toFixed(2)} m/s` : '-'
        );
        updateField(
            'control-target-speed-final',
            c.target_speed_final !== undefined ? `${c.target_speed_final.toFixed(2)} m/s` : '-'
        );
        updateField(
            'control-target-speed-slew-active',
            c.target_speed_slew_active !== undefined ? (c.target_speed_slew_active ? 'YES' : 'NO') : '-'
        );
        updateField(
            'control-target-speed-ramp-active',
            c.target_speed_ramp_active !== undefined ? (c.target_speed_ramp_active ? 'YES' : 'NO') : '-'
        );
        const comfortSpd = c.speed_governor_comfort_speed;
        const previewSpd = c.speed_governor_preview_speed;
        const horizonSpd = c.speed_governor_horizon_speed;
        updateField(
            'control-speed-governor-comfort',
            comfortSpd !== undefined && comfortSpd > 0 ? `${comfortSpd.toFixed(2)} m/s` : '∞ (straight)'
        );
        updateField(
            'control-speed-governor-preview',
            previewSpd !== undefined && previewSpd > 0 ? `${previewSpd.toFixed(2)} m/s` : '-'
        );
        updateField(
            'control-speed-governor-horizon',
            horizonSpd !== undefined && horizonSpd > 0 ? `${horizonSpd.toFixed(2)} m/s` : '-'
        );
        updateField(
            'control-launch-throttle-cap',
            c.launch_throttle_cap !== undefined ? c.launch_throttle_cap.toFixed(3) : '-'
        );
        updateField(
            'control-launch-throttle-cap-active',
            c.launch_throttle_cap_active !== undefined ? (c.launch_throttle_cap_active ? 'YES' : 'NO') : '-'
        );
        updateField(
            'control-longitudinal-accel-cap-active',
            c.longitudinal_accel_capped !== undefined ? (c.longitudinal_accel_capped ? 'YES' : 'NO') : '-'
        );
        updateField(
            'control-longitudinal-jerk-cap-active',
            c.longitudinal_jerk_capped !== undefined ? (c.longitudinal_jerk_capped ? 'YES' : 'NO') : '-'
        );
        updateField(
            'control-is-control-straight-proxy',
            c.is_control_straight_proxy !== undefined
                ? (c.is_control_straight_proxy ? 'YES' : 'NO')
                : '-'
        );
        updateField('control-is-straight', c.is_straight !== undefined ? (c.is_straight ? 'YES' : 'NO') : '-');
        updateField(
            'control-is-road-straight',
            c.road_curvature_valid
                ? (c.is_road_straight ? 'YES' : 'NO')
                : '-'
        );
        updateField(
            'control-road-curvature-valid',
            c.road_curvature_valid !== undefined && c.road_curvature_valid !== null
                ? (c.road_curvature_valid ? 'YES' : 'NO')
                : '-'
        );
        updateField(
            'control-road-curvature-abs',
            c.road_curvature_valid && c.road_curvature_abs !== undefined && c.road_curvature_abs !== null
                ? Number(c.road_curvature_abs).toFixed(4)
                : '-'
        );
        const schedFmtCfg = (v) => (v !== undefined && v !== null ? (v ? 'cfg=ON' : 'cfg=OFF') : 'cfg=?');
        const schedFmtOnOff = (v) => (v !== undefined && v !== null ? (v ? 'ON' : 'OFF') : 'missing');
        const schedFmtYesNo = (v) => (v !== undefined && v !== null ? (v ? 'YES' : 'NO') : 'missing');
        const schedFmtInt = (v) => (
            v !== undefined && v !== null && Number.isFinite(Number(v)) ? Number(v).toFixed(0) : '-'
        );
        const schedFmtFloat = (v, digits = 3) => (
            v !== undefined && v !== null && Number.isFinite(Number(v)) ? Number(v).toFixed(digits) : '-'
        );
        const roadStraightLabel = c.road_curvature_valid
                ? (c.is_road_straight ? 'YES' : 'NO')
                : 'missing';
        const roadValidLabel = c.road_curvature_valid !== undefined && c.road_curvature_valid !== null
            ? (c.road_curvature_valid ? 'YES' : 'NO')
            : 'missing';
        const proxyStraightLabel = c.is_control_straight_proxy !== undefined && c.is_control_straight_proxy !== null
            ? (c.is_control_straight_proxy ? 'YES' : 'NO')
            : 'missing';
        const curveUpcomingLabel = c.curve_upcoming !== undefined && c.curve_upcoming !== null
            ? (c.curve_upcoming ? 'YES' : 'NO')
            : 'missing';
        const curveAtCarLabel = c.curve_at_car !== undefined && c.curve_at_car !== null
            ? (c.curve_at_car ? 'YES' : 'NO')
            : 'missing';
        const curveAtCarRemLabel = schedFmtFloat(c.curve_at_car_distance_remaining_m, 2);
        const curveSchedulerModeLabel = c.curve_scheduler_mode ? String(c.curve_scheduler_mode) : 'missing';
        const curveIntentStateLabel = c.curve_intent_state
            ? String(c.curve_intent_state)
            : (c.curve_phase_state ? String(c.curve_phase_state) : 'missing');
        const curveIntentValue = (
            c.curve_intent !== undefined && c.curve_intent !== null
                ? c.curve_intent
                : c.curve_phase
        );
        const curveLocalStateLabel = c.curve_local_state
            ? String(c.curve_local_state)
            : 'missing';
        const curvePreviewFarLabel = c.curve_preview_far_upcoming !== undefined && c.curve_preview_far_upcoming !== null
            ? (c.curve_preview_far_upcoming ? 'YES' : 'NO')
            : 'missing';
        const localWhyActiveLabel = c.curve_local_phase_source
            ? String(c.curve_local_phase_source)
            : 'missing';
        const dynActiveLabel = c.dynamic_curve_authority_active !== undefined && c.dynamic_curve_authority_active !== null
            ? (c.dynamic_curve_authority_active ? 'YES' : 'NO')
            : 'missing';
        const roadSourceLabel = c.road_curvature_source ? String(c.road_curvature_source) : '-';
        const holdRemLabel = schedFmtInt(c.road_straight_invalid_hold_frames_remaining);
        const vehicleFrame = this.currentFrameData?.vehicle || {};
        const laneCenterRaw = Number.isFinite(Number(vehicleFrame.road_frame_lane_center_error))
            ? Number(vehicleFrame.road_frame_lane_center_error)
            : (Number.isFinite(Number(c.lateral_error)) ? Number(c.lateral_error) : null);
        const rightLaneDev = (
            Number.isFinite(laneCenterRaw) && Number.isFinite(this.rightLaneCenterBaseline)
        )
            ? (laneCenterRaw - this.rightLaneCenterBaseline)
            : null;
        const rightLaneDevAbs = Number.isFinite(rightLaneDev) ? Math.abs(rightLaneDev) : null;
        const rightLaneState = Number.isFinite(rightLaneDevAbs)
            ? (rightLaneDevAbs > this.rightLaneCenterAlertThresholdM ? 'OFFCENTER⚠' : 'centered')
            : 'missing';
        updateField(
            'control-steering-curve-entry-schedule-primary',
            `${schedFmtCfg(c.curve_entry_schedule_enabled_cfg)} / ${schedFmtOnOff(c.curve_entry_schedule_active)} / ${schedFmtYesNo(c.curve_entry_schedule_triggered)} / ${schedFmtYesNo(c.curve_entry_schedule_handoff_triggered)} / ${schedFmtInt(c.curve_entry_schedule_frames_remaining)}`
        );
        updateField(
            'control-steering-curve-entry-schedule-context',
            `proxy=${proxyStraightLabel}, upcoming=${curveUpcomingLabel}, atCar=${curveAtCarLabel}, remM=${curveAtCarRemLabel}, remT=${schedFmtFloat(c.time_to_next_curve_start_s, 2)}, sched=${curveSchedulerModeLabel}, intent=${schedFmtFloat(curveIntentValue, 2)}(${curveIntentStateLabel}), local=${schedFmtFloat(c.curve_local_phase, 2)}(${curveLocalStateLabel}), why=${localWhyActiveLabel}, far=${curvePreviewFarLabel}@${schedFmtFloat(c.curve_preview_far_phase, 2)}, lReady=${schedFmtYesNo(c.curve_local_distance_ready)}, lArm=${schedFmtYesNo(c.curve_local_arm_ready)}, lCommit=${schedFmtYesNo(c.curve_local_commit_ready)}, lTimeReady=${schedFmtYesNo(c.curve_local_time_ready)}, lNow=${schedFmtYesNo(c.curve_local_in_curve_now)}, lRearm=${schedFmtYesNo(c.curve_local_reentry_ready)}, lH=${schedFmtFloat(c.curve_local_distance_horizon_m, 2)}, lTH=${schedFmtFloat(c.curve_local_time_horizon_s, 2)}, lSev=${schedFmtFloat(c.curve_local_entry_severity, 2)}, lOn=${schedFmtFloat(c.curve_local_entry_on_effective, 2)}, lDrv=${c.curve_local_entry_driver ? String(c.curve_local_entry_driver) : '-'}, lCommitDrv=${c.curve_local_commit_driver ? String(c.curve_local_commit_driver) : '-'}, lDistEff=${schedFmtFloat(c.curve_local_phase_distance_start_effective_m, 2)}, lTimeEff=${schedFmtFloat(c.curve_local_phase_time_start_effective_s, 2)}, lArmRaw=${schedFmtFloat(c.curve_local_arm_phase_raw, 2)}, lDef=${schedFmtFloat(c.curve_local_arm_phase_deficit, 2)}, lEff=${schedFmtFloat(c.curve_local_arm_effect_score, 2)}[h=${schedFmtFloat(c.curve_local_arm_effect_heading_term, 2)},l=${schedFmtFloat(c.curve_local_arm_effect_lateral_shift_term, 2)},t=${schedFmtFloat(c.curve_local_arm_effect_time_support_term, 2)}], blk=${c.curve_activation_blocker_mode ? String(c.curve_activation_blocker_mode) : '-'}, lSusRaw=${schedFmtFloat(c.curve_local_sustain_phase_raw, 2)}, lPathSus=${schedFmtYesNo(c.curve_local_path_sustain_active)}, lGate=${schedFmtFloat(c.reference_lookahead_local_gate_weight, 2)}, lookOwner=${c.reference_lookahead_owner_mode ? String(c.reference_lookahead_owner_mode) : '-'}, lookSrc=${c.reference_lookahead_entry_weight_source ? String(c.reference_lookahead_entry_weight_source) : '-'}, lookFb=${schedFmtYesNo(c.reference_lookahead_fallback_active)}, lookNom=${schedFmtFloat(c.reference_lookahead_owner_nominal_target, 2)}, lookBand=${schedFmtFloat(c.reference_lookahead_owner_commit_band_target, 2)}, lookEP=${schedFmtFloat(c.reference_lookahead_owner_entry_progress, 2)}, lookCDP=${schedFmtFloat(c.reference_lookahead_owner_commit_distance_progress, 2)}, lookCPP=${schedFmtFloat(c.reference_lookahead_owner_commit_phase_progress, 2)}, lookCP=${schedFmtFloat(c.reference_lookahead_owner_commit_progress, 2)}, lookCDist=${schedFmtFloat(c.reference_lookahead_owner_commit_distance_start_effective_m, 2)}, lookClamp=${schedFmtYesNo(c.reference_lookahead_owner_commit_band_clamp_active)}@${schedFmtFloat(c.reference_lookahead_owner_commit_band_clamp_delta_m, 2)}, arcMode=${c.local_curve_reference_mode ? String(c.local_curve_reference_mode) : '-'}, arcOn=${schedFmtYesNo(c.local_curve_reference_active)}, arcShadow=${schedFmtYesNo(c.local_curve_reference_shadow_only)}, arcValid=${schedFmtYesNo(c.local_curve_reference_valid)}, arcSrc=${c.local_curve_reference_source ? String(c.local_curve_reference_source) : '-'}, arcFb=${schedFmtYesNo(c.local_curve_reference_fallback_active)}:${c.local_curve_reference_fallback_reason ? String(c.local_curve_reference_fallback_reason) : '-'}, arcBlend=${schedFmtFloat(c.local_curve_reference_blend_weight, 2)}, arcProg=${schedFmtFloat(c.local_curve_reference_progress_weight, 2)}, arcK=${schedFmtFloat(c.local_curve_reference_arc_curvature_abs, 4)}, arcDist=${schedFmtFloat(c.local_curve_reference_target_distance_m, 2)}, arcDelta=${schedFmtFloat(c.local_curve_reference_vs_planner_delta_m, 2)}, arcXY=${schedFmtFloat(c.local_curve_reference_target_x, 2)}/${schedFmtFloat(c.local_curve_reference_target_y, 2)}, iRaw=${schedFmtFloat(c.curve_intent_raw ?? c.curve_phase_raw, 2)}, iPrev=${schedFmtFloat(c.curve_intent_term_preview ?? c.curve_phase_term_preview, 2)}, iPath=${schedFmtFloat(c.curve_intent_term_path ?? c.curve_phase_term_path, 2)}, iRise=${schedFmtFloat(c.curve_intent_term_rise ?? c.curve_phase_term_rise, 2)}, iTime=${schedFmtFloat(c.curve_phase_term_time, 2)}, iConf=${schedFmtFloat(c.curve_intent_confidence, 2)}, iWatch=${schedFmtYesNo(c.curve_intent_watchdog_triggered)}, iGuard=${schedFmtYesNo(c.curve_intent_speed_guardrail_active)}, iCap=${schedFmtFloat(c.curve_intent_speed_guardrail_cap_mps, 2)}, lookT=${schedFmtFloat(c.reference_lookahead_target, 2)}, lookPreG=${schedFmtFloat(c.reference_lookahead_target_pre_entry_guard, 2)}, lookA=${schedFmtFloat(c.reference_lookahead_active, 2)}, lookGuard=${schedFmtYesNo(c.reference_lookahead_entry_shorten_guard_active)}, lookGuardD=${schedFmtFloat(c.reference_lookahead_entry_shorten_guard_delta_m, 2)}, ppPre=${schedFmtFloat(c.pp_curve_local_lookahead_pre_floor, 2)}, ppPost=${schedFmtFloat(c.pp_curve_local_lookahead_post_floor, 2)}, ppFloor=${schedFmtFloat(c.pp_curve_local_floor_m, 2)}, ppFloorOn=${schedFmtYesNo(c.pp_curve_local_floor_active)}, prog=${schedFmtFloat(c.current_curve_progress_ratio, 3)}, road=${roadStraightLabel}, valid=${roadValidLabel}, source=${roadSourceLabel}, kRoad=${schedFmtFloat(c.road_curvature_abs, 4)}, holdRem=${holdRemLabel}`
        );
        updateField(
            'control-steering-curve-entry-schedule-params',
            `f=${schedFmtInt(c.curve_entry_schedule_frames_cfg)}, r=${schedFmtFloat(c.curve_entry_schedule_min_rate_cfg, 3)}, j=${schedFmtFloat(c.curve_entry_schedule_min_jerk_cfg, 3)}, hold=${schedFmtInt(c.curve_entry_schedule_min_hold_frames_cfg)}, progMin=${schedFmtFloat(c.curve_entry_schedule_min_curve_progress_ratio_cfg, 2)}, fbDyn=${schedFmtCfg(c.curve_entry_schedule_fallback_only_when_dynamic_cfg)}, fbN=${schedFmtInt(c.curve_entry_schedule_fallback_deficit_frames_cfg)}, fbDef=${schedFmtFloat(c.curve_entry_schedule_fallback_rate_deficit_min_cfg, 3)}`
        );
        updateField(
            'control-steering-dynamic-governor-primary',
            `${schedFmtCfg(c.dynamic_curve_authority_enabled_cfg)} / ${schedFmtCfg(c.dynamic_curve_entry_governor_enabled_cfg)} / ${schedFmtCfg(c.dynamic_curve_single_owner_mode_cfg)} / ${dynActiveLabel} / ${schedFmtYesNo(c.dynamic_curve_entry_governor_active)} / ${schedFmtFloat(c.dynamic_curve_entry_governor_scale, 2)}`
        );
        updateField(
            'control-steering-dynamic-governor-context',
            `def=${schedFmtFloat(c.dynamic_curve_rate_deficit, 3)}, boostR=${schedFmtFloat(c.dynamic_curve_rate_boost, 3)}, boostJ=${schedFmtFloat(c.dynamic_curve_jerk_boost_factor, 2)}, boostCapR=${schedFmtFloat(c.dynamic_curve_rate_boost_cap_effective, 3)}, boostCapJ=${schedFmtFloat(c.dynamic_curve_jerk_boost_cap_effective, 2)}, clipBoost=${schedFmtFloat(c.dynamic_curve_hard_clip_boost, 3)}/${schedFmtFloat(c.dynamic_curve_hard_clip_boost_cap_effective, 3)}, clipLim=${schedFmtFloat(c.dynamic_curve_hard_clip_limit_effective, 3)}, gLat=${schedFmtFloat(c.dynamic_curve_lateral_accel_est_g, 3)}, gJRaw=${schedFmtFloat(c.dynamic_curve_lateral_jerk_est_gps, 3)}, gJSm=${schedFmtFloat(c.dynamic_curve_lateral_jerk_est_smoothed_gps, 3)}, sScale=${schedFmtFloat(c.dynamic_curve_speed_scale, 2)}, cScale=${schedFmtFloat(c.dynamic_curve_comfort_scale, 2)}, aGate=${schedFmtFloat(c.dynamic_curve_comfort_accel_gate, 2)}, jPen=${schedFmtFloat(c.dynamic_curve_comfort_jerk_penalty, 2)}, feasA=${schedFmtYesNo(c.turn_feasibility_active)}, feasInf=${schedFmtYesNo(c.turn_feasibility_infeasible)}, feasReqG=${schedFmtFloat(c.turn_feasibility_required_lat_accel_g, 3)}, feasLimG=${schedFmtFloat(c.turn_feasibility_selected_limit_g, 3)}, feasMarginG=${schedFmtFloat(c.turn_feasibility_margin_g, 3)}, feasVLim=${schedFmtFloat(c.turn_feasibility_speed_limit_mps, 2)}, feasVDelta=${schedFmtFloat(c.turn_feasibility_speed_delta_mps, 2)}, unwind=${schedFmtYesNo(c.curve_unwind_active)}, uwRem=${schedFmtInt(c.curve_unwind_frames_remaining)}, uwProg=${schedFmtFloat(c.curve_unwind_progress, 2)}, uwRate=${schedFmtFloat(c.curve_unwind_rate_scale, 2)}, uwJerk=${schedFmtFloat(c.curve_unwind_jerk_scale, 2)}, uwIDec=${schedFmtFloat(c.curve_unwind_integral_decay_applied, 2)}, rightDev=${schedFmtFloat(rightLaneDev, 3)}(${rightLaneState}), streak=${schedFmtInt(c.dynamic_curve_authority_deficit_streak)}, kProxy=${schedFmtFloat(c.steering_rate_limit_curve_metric_abs, 4)}, upEnter=${schedFmtFloat(c.curve_upcoming_enter_threshold_cfg, 4)}, upExit=${schedFmtFloat(c.curve_upcoming_exit_threshold_cfg, 4)}, enter=${schedFmtFloat(c.road_curve_enter_threshold_cfg, 4)}, exit=${schedFmtFloat(c.road_curve_exit_threshold_cfg, 4)}`
        );
        updateField(
            'control-steering-dynamic-governor-params',
            `govEx=${schedFmtCfg(c.dynamic_curve_entry_governor_exclusive_mode_cfg)}, govAnt=${schedFmtCfg(c.dynamic_curve_entry_governor_anticipatory_enabled_cfg)}, govUpW=${schedFmtFloat(c.dynamic_curve_entry_governor_upcoming_phase_weight_cfg, 2)}, precurve=${schedFmtCfg(c.dynamic_curve_authority_precurve_enabled_cfg)}, precurveScale=${schedFmtFloat(c.dynamic_curve_authority_precurve_scale_cfg, 2)}, singleOwner=${schedFmtCfg(c.dynamic_curve_single_owner_mode_cfg)}, soMinR=${schedFmtFloat(c.dynamic_curve_single_owner_min_rate_cfg, 3)}, soMinJ=${schedFmtFloat(c.dynamic_curve_single_owner_min_jerk_cfg, 3)}, govGain=${schedFmtFloat(c.dynamic_curve_entry_governor_gain_cfg, 2)}, govMax=${schedFmtFloat(c.dynamic_curve_entry_governor_max_scale_cfg, 2)}, govStale=${schedFmtFloat(c.dynamic_curve_entry_governor_stale_floor_scale_cfg, 2)}, dDB=${schedFmtFloat(c.dynamic_curve_rate_deficit_deadband_cfg, 3)}, dGain=${schedFmtFloat(c.dynamic_curve_rate_boost_gain_cfg, 2)}, dMax=${schedFmtFloat(c.dynamic_curve_rate_boost_max_cfg, 2)}, dClipGain=${schedFmtFloat(c.dynamic_curve_hard_clip_boost_gain_cfg, 2)}, dClipMax=${schedFmtFloat(c.dynamic_curve_hard_clip_boost_max_cfg, 2)}, feasEn=${schedFmtCfg(c.turn_feasibility_governor_enabled_cfg)}, feasPeak=${schedFmtCfg(c.turn_feasibility_use_peak_bound_cfg)}, feasKMin=${schedFmtFloat(c.turn_feasibility_curvature_min_cfg, 4)}, feasGB=${schedFmtFloat(c.turn_feasibility_guardband_g_cfg, 3)}, uwEn=${schedFmtCfg(c.curve_unwind_policy_enabled_cfg)}, uwF=${schedFmtInt(c.curve_unwind_frames_cfg)}, uwR0=${schedFmtFloat(c.curve_unwind_rate_scale_start_cfg, 2)}, uwR1=${schedFmtFloat(c.curve_unwind_rate_scale_end_cfg, 2)}, uwJ0=${schedFmtFloat(c.curve_unwind_jerk_scale_start_cfg, 2)}, uwJ1=${schedFmtFloat(c.curve_unwind_jerk_scale_end_cfg, 2)}, uwID=${schedFmtFloat(c.curve_unwind_integral_decay_cfg, 2)}, rightDevAlert=${schedFmtFloat(this.rightLaneCenterAlertThresholdM, 2)}, rightRef=${schedFmtFloat(this.rightLaneCenterBaseline, 3)}@${this.rightLaneCenterSource}, gComfort=${schedFmtFloat(c.dynamic_curve_comfort_lat_accel_comfort_max_g_cfg, 2)}, gPeak=${schedFmtFloat(c.dynamic_curve_comfort_lat_accel_peak_max_g_cfg, 2)}, gJComfort=${schedFmtFloat(c.dynamic_curve_comfort_lat_jerk_comfort_max_gps_cfg, 2)}, jAlpha=${schedFmtFloat(c.dynamic_curve_lat_jerk_smoothing_alpha_cfg, 2)}, jStart=${schedFmtFloat(c.dynamic_curve_lat_jerk_soft_start_ratio_cfg, 2)}, jFloor=${schedFmtFloat(c.dynamic_curve_lat_jerk_soft_floor_scale_cfg, 2)}, vLo=${schedFmtFloat(c.dynamic_curve_speed_low_mps_cfg, 1)}, vHi=${schedFmtFloat(c.dynamic_curve_speed_high_mps_cfg, 1)}, sMax=${schedFmtFloat(c.dynamic_curve_speed_boost_max_scale_cfg, 2)}`
        );
        const frameDistance = this.distanceFromStartSeries && this.currentFrameIndex < this.distanceFromStartSeries.length
            ? Number(this.distanceFromStartSeries[this.currentFrameIndex])
            : null;
        const refLookahead = ref && Number.isFinite(Number(ref.y)) ? Number(ref.y) : null;
        const expectedAtCar = this.getExpectedCurveState(frameDistance);
        const expectedAtRef = this.getExpectedCurveState(
            Number.isFinite(frameDistance) && Number.isFinite(refLookahead)
                ? (frameDistance + refLookahead)
                : null
        );
        const fmtExpected = (state) => {
            if (!state) return 'n/a';
            if (state.inCurve) {
                return `C${state.curveIndex} ${state.start.toFixed(1)}-${state.end.toFixed(1)}m`;
            }
            if (state.nextCurveStart !== null && state.nextCurveDelta !== null) {
                return `straight -> C${state.nextCurveIndex} in ${state.nextCurveDelta.toFixed(1)}m`;
            }
            return 'straight';
        };
        updateField(
            'control-expected-curve-window',
            `${this.expectedTrackKey}: car=${fmtExpected(expectedAtCar)} | ref=${fmtExpected(expectedAtRef)}`
        );
        updateField('control-straight-oscillation-rate', c.straight_oscillation_rate !== undefined ? c.straight_oscillation_rate.toFixed(3) : '-');
        updateField('control-tuned-deadband', c.tuned_deadband !== undefined ? c.tuned_deadband.toFixed(3) : '-');
        updateField('control-tuned-smoothing-alpha', c.tuned_error_smoothing_alpha !== undefined ? c.tuned_error_smoothing_alpha.toFixed(3) : '-');
        
        // NEW: Display stale perception diagnostic fields
        const usingStalePerception = c.using_stale_perception !== undefined ? c.using_stale_perception : false;
        updateField('control-using-stale', usingStalePerception ? 'YES ⚠️' : 'NO');
        updateField('all-control-using-stale', usingStalePerception ? 'YES ⚠️' : 'NO');
        
        const stalePerceptionReason = c.stale_perception_reason || '-';
        updateField('control-stale-reason', stalePerceptionReason);
        updateField('all-control-stale-reason', stalePerceptionReason);

        // Steering limiter waterfall diagnostics
        // PP pipeline bypass note
        const ppBypassNote = document.getElementById('waterfall-pp-bypass-note');
        if (ppBypassNote) {
            ppBypassNote.style.display = (c.pp_pipeline_bypass_active > 0.5) ? '' : 'none';
        }
        const fmtSteer = (v) => (v !== undefined && v !== null ? Number(v).toFixed(4) : '-');
        const fmtDelta = (v) => (v !== undefined && v !== null ? Number(v).toFixed(4) : '-');
        const fmtActualLimitState = (ruleExists, actuallyClipped) => {
            if (actuallyClipped) return 'YES ⚠️ (clipped)';
            if (ruleExists) return 'YES (rule active, no clip)';
            return 'NO';
        };
        const setWaterfallRowHighlight = (id, isActive, isFirst) => {
            const elem = document.getElementById(id);
            if (!elem) return;
            const row = elem.closest('tr');
            if (!row) return;
            row.classList.remove('waterfall-limiter-active', 'waterfall-first-limiter');
            if (isActive) {
                row.classList.add(isFirst ? 'waterfall-first-limiter' : 'waterfall-limiter-active');
            }
        };
        const limiterEps = 1e-4;
        const rateDelta = Number(c.steering_rate_limited_delta);
        const jerkDelta = Number(c.steering_jerk_limited_delta);
        const hardClipDelta = Number(c.steering_hard_clip_delta);
        const smoothingDelta = Number(c.steering_smoothing_delta);
        const rateRuleExists = Number.isFinite(Number(c.steering_rate_limit_effective))
            && Number(c.steering_rate_limit_effective) > 0.0;
        const jerkRuleExists = Number.isFinite(Number(c.steering_jerk_limit_effective))
            && Number(c.steering_jerk_limit_effective) > 0.0;
        const hardRuleExists = true; // hard clip boundary exists whenever max steering is finite.
        const smoothingRuleExists = true; // smoothing stage exists even when it has zero effect.
        const rateActuallyLimited = Number.isFinite(rateDelta) && Math.abs(rateDelta) > limiterEps;
        const jerkActuallyLimited = Number.isFinite(jerkDelta) && Math.abs(jerkDelta) > limiterEps;
        const hardActuallyLimited = Number.isFinite(hardClipDelta) && Math.abs(hardClipDelta) > limiterEps;
        const smoothingActuallyLimited = Number.isFinite(smoothingDelta) && Math.abs(smoothingDelta) > limiterEps;
        updateField('control-steering-pre-rate', fmtSteer(c.steering_pre_rate_limit));
        updateField('control-steering-post-rate', fmtSteer(c.steering_post_rate_limit));
        updateField('control-steering-post-jerk', fmtSteer(c.steering_post_jerk_limit));
        updateField('control-steering-post-sign-flip', fmtSteer(c.steering_post_sign_flip));
        updateField('control-steering-post-hard-clip', fmtSteer(c.steering_post_hard_clip));
        updateField('control-steering-post-smoothing', fmtSteer(c.steering_post_smoothing));
        updateField('control-steering-rate-limited', fmtActualLimitState(rateRuleExists, rateActuallyLimited));
        updateField('control-steering-jerk-limited', fmtActualLimitState(jerkRuleExists, jerkActuallyLimited));
        updateField('control-steering-hard-clipped', fmtActualLimitState(hardRuleExists, hardActuallyLimited));
        updateField('control-steering-smoothing-active', fmtActualLimitState(smoothingRuleExists, smoothingActuallyLimited));
        updateField('control-steering-rate-delta', fmtDelta(c.steering_rate_limited_delta));
        updateField('control-steering-jerk-delta', fmtDelta(c.steering_jerk_limited_delta));
        updateField('control-steering-hard-clip-delta', fmtDelta(c.steering_hard_clip_delta));
        updateField('control-steering-smoothing-delta', fmtDelta(c.steering_smoothing_delta));
        if (
            c.steering_rate_limit_base_from_error !== undefined &&
            c.steering_rate_limit_curve_scale !== undefined &&
            c.steering_rate_limit_after_curve !== undefined &&
            c.steering_rate_limit_after_floor !== undefined &&
            c.steering_rate_limit_effective !== undefined
        ) {
            updateField(
                'control-steering-rate-schedule',
                `${Number(c.steering_rate_limit_base_from_error).toFixed(4)} / ${Number(c.steering_rate_limit_curve_scale).toFixed(3)} / ${Number(c.steering_rate_limit_after_curve).toFixed(4)} / ${Number(c.steering_rate_limit_after_floor).toFixed(4)} / ${Number(c.steering_rate_limit_effective).toFixed(4)}`
            );
        } else {
            updateField('control-steering-rate-schedule', '-');
        }
        if (
            c.steering_rate_limit_requested_delta !== undefined &&
            c.steering_rate_limit_margin !== undefined &&
            c.steering_rate_limit_unlock_delta_needed !== undefined
        ) {
            updateField(
                'control-steering-rate-thresholds',
                `${Number(c.steering_rate_limit_requested_delta).toFixed(4)} / ${Number(c.steering_rate_limit_margin).toFixed(4)} / ${Number(c.steering_rate_limit_unlock_delta_needed).toFixed(4)}`
            );
        } else {
            updateField('control-steering-rate-thresholds', '-');
        }
        const fmtCfg = (v) => (v !== undefined && v !== null ? (v ? 'cfg=ON' : 'cfg=OFF') : 'cfg=?');
        const fmtOnOff = (v) => (v !== undefined && v !== null ? (v ? 'ON' : 'OFF') : 'missing');
        const fmtYesNo = (v) => (v !== undefined && v !== null ? (v ? 'YES' : 'NO') : 'missing');
        const fmtIntOrDash = (v) => (
            v !== undefined && v !== null && Number.isFinite(Number(v))
                ? Number(v).toFixed(0)
                : '-'
        );
        const fmtFloatOrDash = (v, digits = 3) => (
            v !== undefined && v !== null && Number.isFinite(Number(v))
                ? Number(v).toFixed(digits)
                : '-'
        );

        updateField(
            'control-steering-curve-entry-assist',
            `${fmtCfg(c.curve_entry_assist_enabled_cfg)} / ${fmtOnOff(c.curve_entry_assist_active)} / ${fmtYesNo(c.curve_entry_assist_triggered)} / ${fmtIntOrDash(c.curve_entry_assist_rearm_frames_remaining)} / ${fmtFloatOrDash(c.curve_entry_assist_rate_boost_cfg)}x,${fmtFloatOrDash(c.curve_entry_assist_jerk_boost_cfg)}x`
        );
        updateField(
            'control-steering-curve-commit-mode',
            `${fmtCfg(c.curve_commit_mode_enabled_cfg)} / ${fmtOnOff(c.curve_commit_mode_active)} / ${fmtYesNo(c.curve_commit_mode_triggered)} / ${fmtYesNo(c.curve_commit_mode_handoff_triggered)} / ${fmtIntOrDash(c.curve_commit_mode_frames_remaining)} / f=${fmtIntOrDash(c.curve_commit_mode_max_frames_cfg)},r=${fmtFloatOrDash(c.curve_commit_mode_min_rate_cfg, 3)},j=${fmtFloatOrDash(c.curve_commit_mode_min_jerk_cfg, 3)},x=${fmtIntOrDash(c.curve_commit_mode_exit_consecutive_frames_cfg)}`
        );
        const toBool = (v) => v === true || v === 1;
        const scheduleVisible = toBool(c.curve_entry_schedule_enabled_cfg);
        const dynGovernorVisible = toBool(c.dynamic_curve_authority_enabled_cfg)
            || toBool(c.dynamic_curve_entry_governor_enabled_cfg)
            || toBool(c.dynamic_curve_single_owner_mode_cfg);
        const assistVisible = toBool(c.curve_entry_assist_enabled_cfg);
        const commitVisible = toBool(c.curve_commit_mode_enabled_cfg);
        setControlRowVisible('control-steering-curve-entry-assist', assistVisible);
        setControlRowVisible('control-steering-curve-entry-schedule-primary', scheduleVisible);
        setControlRowVisible('control-steering-curve-entry-schedule-context', scheduleVisible);
        setControlRowVisible('control-steering-curve-entry-schedule-params', scheduleVisible);
        setControlRowVisible('control-steering-dynamic-governor-primary', dynGovernorVisible);
        setControlRowVisible('control-steering-dynamic-governor-context', dynGovernorVisible);
        setControlRowVisible('control-steering-dynamic-governor-params', dynGovernorVisible);
        setControlRowVisible('control-steering-curve-commit-mode', commitVisible);
        
        if (
            c.steering_rate_limit_curve_metric_abs !== undefined &&
            c.steering_rate_limit_curve_min !== undefined &&
            c.steering_rate_limit_curve_max !== undefined &&
            c.steering_rate_limit_scale_min !== undefined
        ) {
            updateField(
                'control-steering-rate-curve-inputs',
                `${Number(c.steering_rate_limit_curve_metric_abs).toFixed(4)} / ${Number(c.steering_rate_limit_curve_min).toFixed(4)} / ${Number(c.steering_rate_limit_curve_max).toFixed(4)} / ${Number(c.steering_rate_limit_scale_min).toFixed(3)}`
            );
        } else {
            updateField('control-steering-rate-curve-inputs', '-');
        }
        updateField(
            'control-steering-rate-curve-source',
            c.steering_rate_limit_curve_metric_source
                ? String(c.steering_rate_limit_curve_metric_source)
                : '-'
        );
        const regimeCode = Number(c.steering_rate_limit_curve_regime_code);
        if (Number.isFinite(regimeCode)) {
            const regimeMap = {
                0: 'below_min_curvature (curveScale=1.0)',
                1: 'interpolated_between_min_max',
                2: 'at_scale_floor (curveScale=scaleMin)',
            };
            updateField(
                'control-steering-rate-curve-regime',
                `${regimeMap[Math.round(regimeCode)] || 'unknown'} (${regimeCode.toFixed(0)})`
            );
        } else {
            updateField('control-steering-rate-curve-regime', '-');
        }
        if (
            c.steering_rate_limit_base_from_error !== undefined &&
            c.steering_rate_limit_after_curve !== undefined &&
            c.steering_rate_limit_curve_scale !== undefined
        ) {
            const base = Number(c.steering_rate_limit_base_from_error);
            const afterCurve = Number(c.steering_rate_limit_after_curve);
            const scale = Number(c.steering_rate_limit_curve_scale);
            let cause = 'none (curveScale=1.0)';
            if (Number.isFinite(scale) && scale < 0.999) {
                cause = 'curveScale applied';
            }
            if (Number.isFinite(base) && Number.isFinite(afterCurve) && Math.abs(base - afterCurve) <= 1e-6) {
                cause = 'no reduction from curve scaling';
            }
            updateField('control-steering-rate-aftercurve-cause', cause);
        } else {
            updateField('control-steering-rate-aftercurve-cause', '-');
        }
        if (
            c.steering_jerk_limit_effective !== undefined &&
            c.steering_jerk_curve_scale !== undefined
        ) {
            updateField(
                'control-steering-jerk-schedule',
                `${Number(c.steering_jerk_limit_effective).toFixed(4)} / ${Number(c.steering_jerk_curve_scale).toFixed(3)}`
            );
        } else {
            updateField('control-steering-jerk-schedule', '-');
        }
        if (
            c.steering_jerk_limit_requested_rate_delta !== undefined &&
            c.steering_jerk_limit_allowed_rate_delta !== undefined
        ) {
            updateField(
                'control-steering-jerk-thresholds',
                `${Number(c.steering_jerk_limit_requested_rate_delta).toFixed(4)} / ${Number(c.steering_jerk_limit_allowed_rate_delta).toFixed(4)}`
            );
        } else {
            updateField('control-steering-jerk-thresholds', '-');
        }
        if (
            c.steering_jerk_limit_margin !== undefined &&
            c.steering_jerk_limit_unlock_rate_delta_needed !== undefined
        ) {
            updateField(
                'control-steering-jerk-unlock',
                `${Number(c.steering_jerk_limit_margin).toFixed(4)} / ${Number(c.steering_jerk_limit_unlock_rate_delta_needed).toFixed(4)}`
            );
        } else {
            updateField('control-steering-jerk-unlock', '-');
        }

        const firstLimiter = rateActuallyLimited
            ? 'rate'
            : jerkActuallyLimited
                ? 'jerk'
                : hardActuallyLimited
                    ? 'hard'
                    : smoothingActuallyLimited
                        ? 'smooth'
                        : null;

        const stageRows = {
            rate: [
                'control-steering-rate-limited',
                'control-steering-rate-delta',
                'control-steering-post-rate',
                'control-steering-rate-thresholds',
                'control-steering-rate-schedule',
            ],
            jerk: [
                'control-steering-jerk-limited',
                'control-steering-jerk-delta',
                'control-steering-post-jerk',
                'control-steering-jerk-thresholds',
                'control-steering-jerk-schedule',
            ],
            hard: [
                'control-steering-hard-clipped',
                'control-steering-hard-clip-delta',
                'control-steering-post-hard-clip',
            ],
            smooth: [
                'control-steering-smoothing-active',
                'control-steering-smoothing-delta',
                'control-steering-post-smoothing',
            ],
        };

        const stageActive = {
            rate: rateActuallyLimited,
            jerk: jerkActuallyLimited,
            hard: hardActuallyLimited,
            smooth: smoothingActuallyLimited,
        };

        for (const stage of Object.keys(stageRows)) {
            for (const rowId of stageRows[stage]) {
                setWaterfallRowHighlight(rowId, stageActive[stage], firstLimiter === stage);
            }
        }
    }

    updateVehicleData() {
        if (!this.currentFrameData || !this.currentFrameData.vehicle) return;
        
        const v = this.currentFrameData.vehicle;
        const mpsToMph = (mps) => mps * 2.236936;
        
        const updateField = (id, value) => {
            const elem = document.getElementById(id);
            const allElem = document.getElementById('all-' + id);
            if (elem) elem.textContent = value;
            if (allElem) allElem.textContent = value;
        };
        
        // NEW: Display camera calibration data
        const camera8mY = v.camera_8m_screen_y;
        if (camera8mY !== undefined && camera8mY !== null) {
            // Handle both -1.0 (invalid) and 0.0 (Unity not calculating) - both mean "not available"
            // CRITICAL: If value is 0.0 or -1.0, check if we have a cached valid value
            let displayValue;
            let isValid = false;
            
            if (camera8mY > 0) {
                // Valid value from Unity
                displayValue = `${camera8mY.toFixed(1)}px`;
                isValid = true;
                // Cache it for future frames
                this.lastValidY8m = camera8mY;
            } else if (this.lastValidY8m !== undefined && this.lastValidY8m > 0) {
                // Invalid value (0.0 or -1.0) but we have a cached valid value
                displayValue = `${this.lastValidY8m.toFixed(1)}px (cached)`;
                isValid = true;
            } else {
                // No valid value and no cache
                displayValue = (camera8mY === -1.0) ? '-1.0 (not calculated)' : '0.0 (Unity not calculating)';
                isValid = false;
            }
            
            updateField('vehicle-camera-8m-y', displayValue);
            
            const camera8mStatusElem = document.getElementById('vehicle-camera-8m-status');
            if (camera8mStatusElem) {
                if (isValid) {
                    camera8mStatusElem.textContent = '✅ Valid (from Unity or cached)';
                    camera8mStatusElem.style.color = '#00ff00';
                } else {
                    camera8mStatusElem.textContent = '❌ Not available (camera not found or old recording)';
                    camera8mStatusElem.style.color = '#ff0000';
                }
            }
        } else {
            // No data in frame, but check cache
            if (this.lastValidY8m !== undefined && this.lastValidY8m > 0) {
                updateField('vehicle-camera-8m-y', `${this.lastValidY8m.toFixed(1)}px (cached)`);
                const camera8mStatusElem = document.getElementById('vehicle-camera-8m-status');
                if (camera8mStatusElem) {
                    camera8mStatusElem.textContent = '✅ Valid (cached)';
                    camera8mStatusElem.style.color = '#00ff00';
                }
            } else {
                updateField('vehicle-camera-8m-y', '- (no data)');
            }
        }
        
        // NEW: Display camera FOV values from Unity
        const cameraFieldOfView = v.camera_field_of_view;
        const cameraHorizontalFOV = v.camera_horizontal_fov;
        if (cameraFieldOfView !== undefined && cameraFieldOfView !== null && cameraFieldOfView > 0) {
            updateField('vehicle-camera-fov-vertical', `${cameraFieldOfView.toFixed(2)}°`);
        } else {
            updateField('vehicle-camera-fov-vertical', '- (not available)');
        }
        if (cameraHorizontalFOV !== undefined && cameraHorizontalFOV !== null && cameraHorizontalFOV > 0) {
            updateField('vehicle-camera-fov-horizontal', `${cameraHorizontalFOV.toFixed(2)}°`);
        } else {
            updateField('vehicle-camera-fov-horizontal', '- (not available)');
        }

        const configFov = this.summaryConfig?.camera_fov;
        if (configFov !== undefined && configFov !== null && configFov > 0) {
            updateField('vehicle-camera-fov-config', `${configFov.toFixed(2)}°`);
        } else {
            updateField('vehicle-camera-fov-config', '-');
        }
        const configCameraHeight = this.summaryConfig?.camera_height;
        if (configCameraHeight !== undefined && configCameraHeight !== null && configCameraHeight > 0) {
            updateField('vehicle-camera-height-config', `${configCameraHeight.toFixed(2)}m`);
        } else {
            updateField('vehicle-camera-height-config', '-');
        }
        
        // NEW: Display camera position and forward direction from Unity
        const cameraPosX = v.camera_pos_x;
        const cameraPosY = v.camera_pos_y;
        const cameraPosZ = v.camera_pos_z;
        const cameraForwardX = v.camera_forward_x;
        const cameraForwardY = v.camera_forward_y;
        const cameraForwardZ = v.camera_forward_z;
        
        if (cameraPosX !== undefined && cameraPosX !== null && (cameraPosX !== 0.0 || cameraPosY !== 0.0 || cameraPosZ !== 0.0)) {
            updateField('vehicle-camera-pos-x', `${cameraPosX.toFixed(3)}m`);
            updateField('vehicle-camera-pos-y', `${cameraPosY.toFixed(3)}m`);
            updateField('vehicle-camera-pos-z', `${cameraPosZ.toFixed(3)}m`);
        } else {
            updateField('vehicle-camera-pos-x', '- (not available)');
            updateField('vehicle-camera-pos-y', '- (not available)');
            updateField('vehicle-camera-pos-z', '- (not available)');
        }
        
        if (cameraForwardX !== undefined && cameraForwardX !== null && (cameraForwardX !== 0.0 || cameraForwardY !== 0.0 || cameraForwardZ !== 0.0)) {
            updateField('vehicle-camera-forward-x', `${cameraForwardX.toFixed(3)}`);
            updateField('vehicle-camera-forward-y', `${cameraForwardY.toFixed(3)}`);
            updateField('vehicle-camera-forward-z', `${cameraForwardZ.toFixed(3)}`);
        } else {
            updateField('vehicle-camera-forward-x', '- (not available)');
            updateField('vehicle-camera-forward-y', '- (not available)');
            updateField('vehicle-camera-forward-z', '- (not available)');
        }

        // NEW: Camera frame metadata (camera is the reference timeline)
        const cameraInfo = this.currentFrameData.camera || {};
        const topdownInfo = this.currentFrameData.camera_topdown || {};
        const trajectoryInfo = this.currentFrameData.trajectory || {};
        const cameraTimestamp = cameraInfo.timestamp;
        const topdownTimestamp = topdownInfo.timestamp;
        const cameraFrameId = cameraInfo.frame_id;
        const topdownFrameId = topdownInfo.frame_id;
        const trajectoryTimestamp = trajectoryInfo.timestamp;
        updateField(
            'vehicle-camera-timestamp',
            cameraTimestamp !== undefined && cameraTimestamp !== null ? cameraTimestamp.toFixed(3) : '-'
        );
        updateField(
            'vehicle-topdown-timestamp',
            topdownTimestamp !== undefined && topdownTimestamp !== null ? topdownTimestamp.toFixed(3) : '-'
        );
        updateField('vehicle-camera-frame-id', cameraFrameId !== undefined && cameraFrameId !== null ? cameraFrameId : '-');
        updateField('vehicle-topdown-frame-id', topdownFrameId !== undefined && topdownFrameId !== null ? topdownFrameId : '-');
        
        // Flag when camera timestamp is reused across sequential frames
        let cameraTimestampReusedDisplay = '-';
        let cameraTimestampReused = false;
        if (cameraTimestamp !== undefined && cameraTimestamp !== null) {
            if (this.lastCameraTimestamp !== null && this.lastUnityFrameIndex === this.currentFrameIndex - 1) {
                cameraTimestampReused = cameraTimestamp === this.lastCameraTimestamp;
                cameraTimestampReusedDisplay = cameraTimestampReused ? 'Yes' : 'No';
            } else {
                cameraTimestampReusedDisplay = 'No';
            }
            this.lastCameraTimestamp = cameraTimestamp;
        }
        updateField('vehicle-camera-timestamp-reused', cameraTimestampReusedDisplay);
        const camReuseElem = document.getElementById('vehicle-camera-timestamp-reused');
        const camReuseAllElem = document.getElementById('all-vehicle-camera-timestamp-reused');
        if (camReuseElem) camReuseElem.style.color = cameraTimestampReused ? '#ff6b6b' : '';
        if (camReuseAllElem) camReuseAllElem.style.color = cameraTimestampReused ? '#ff6b6b' : '';

        // NEW: Unity timing diagnostics
        const unityTime = v.unity_time;
        const unityFrame = v.unity_frame_count;
        const unityDeltaTime = v.unity_delta_time;
        const unitySmoothDeltaTime = v.unity_smooth_delta_time;
        const unityUnscaledDeltaTime = v.unity_unscaled_delta_time;
        const unityTimeScale = v.unity_time_scale;

        updateField('vehicle-unity-time', unityTime !== undefined && unityTime !== null ? unityTime.toFixed(3) : '-');
        updateField('vehicle-unity-frame', unityFrame !== undefined && unityFrame !== null ? unityFrame : '-');
        updateField('vehicle-unity-delta-time', unityDeltaTime !== undefined && unityDeltaTime !== null ? unityDeltaTime.toFixed(4) : '-');
        updateField('vehicle-unity-smooth-delta-time', unitySmoothDeltaTime !== undefined && unitySmoothDeltaTime !== null ? unitySmoothDeltaTime.toFixed(4) : '-');
        updateField('vehicle-unity-unscaled-delta-time', unityUnscaledDeltaTime !== undefined && unityUnscaledDeltaTime !== null ? unityUnscaledDeltaTime.toFixed(4) : '-');
        updateField('vehicle-unity-time-scale', unityTimeScale !== undefined && unityTimeScale !== null ? unityTimeScale.toFixed(2) : '-');

        // Top-down sync diagnostics (frame-level)
        let topdownTrajDeltaMs = null;
        if (topdownTimestamp !== undefined && topdownTimestamp !== null &&
            trajectoryTimestamp !== undefined && trajectoryTimestamp !== null) {
            topdownTrajDeltaMs = (trajectoryTimestamp - topdownTimestamp) * 1000.0;
        }
        let topdownUnityDeltaMs = null;
        if (topdownTimestamp !== undefined && topdownTimestamp !== null &&
            unityTime !== undefined && unityTime !== null) {
            topdownUnityDeltaMs = (unityTime - topdownTimestamp) * 1000.0;
        }
        const fmtDelta = (vMs) => (vMs === null || !Number.isFinite(vMs)) ? '-' : `${vMs.toFixed(1)} ms`;
        updateField('vehicle-topdown-traj-delta', fmtDelta(topdownTrajDeltaMs));
        updateField('vehicle-topdown-unity-delta', fmtDelta(topdownUnityDeltaMs));

        let syncTrust = 'UNKNOWN';
        let syncTrustColor = '#888';
        if (topdownTrajDeltaMs !== null && Number.isFinite(topdownTrajDeltaMs)) {
            const absDt = Math.abs(topdownTrajDeltaMs);
            if (absDt <= 33.5) {
                syncTrust = 'GOOD';
                syncTrustColor = '#4caf50';
            } else if (absDt <= 66.5) {
                syncTrust = 'WARN';
                syncTrustColor = '#ffa500';
            } else {
                syncTrust = 'POOR';
                syncTrustColor = '#ff6b6b';
            }
        }
        updateField('vehicle-topdown-sync-trust', syncTrust);
        const trustElem = document.getElementById('vehicle-topdown-sync-trust');
        const trustAllElem = document.getElementById('all-vehicle-topdown-sync-trust');
        if (trustElem) trustElem.style.color = syncTrustColor;
        if (trustAllElem) trustAllElem.style.color = syncTrustColor;

        // Compute time gap only for sequential frames
        let unityTimeGapDisplay = '-';
        if (unityTime !== undefined && unityTime !== null) {
            if (this.lastUnityTime !== null && this.lastUnityFrameIndex === this.currentFrameIndex - 1) {
                const gap = unityTime - this.lastUnityTime;
                unityTimeGapDisplay = `${gap.toFixed(3)}s`;
            }
            this.lastUnityTime = unityTime;
            this.lastUnityFrameIndex = this.currentFrameIndex;
        }
        updateField('vehicle-unity-time-gap', unityTimeGapDisplay);

        // Flag when Unity frame/time is reused across sequential camera frames
        let unityFrameReusedDisplay = '-';
        let unityFrameReused = false;
        if (unityFrame !== undefined && unityFrame !== null) {
            if (this.lastUnityFrameCount !== null && this.lastUnityFrameIndex === this.currentFrameIndex - 1) {
                unityFrameReused = unityFrame === this.lastUnityFrameCount;
                unityFrameReusedDisplay = unityFrameReused ? 'Yes' : 'No';
            } else {
                unityFrameReusedDisplay = 'No';
            }
            this.lastUnityFrameCount = unityFrame;
        }
        updateField('vehicle-unity-frame-reused', unityFrameReusedDisplay);
        const reuseElem = document.getElementById('vehicle-unity-frame-reused');
        const reuseAllElem = document.getElementById('all-vehicle-unity-frame-reused');
        if (reuseElem) reuseElem.style.color = unityFrameReused ? '#ff6b6b' : '';
        if (reuseAllElem) reuseAllElem.style.color = unityFrameReused ? '#ff6b6b' : '';

        // Steering debug (Unity-side)
        const steeringInput = v.steering_input;
        const desiredSteerAngle = v.desired_steer_angle ?? v.steering_angle;
        const steeringAngleActual = v.steering_angle_actual;
        updateField(
            'vehicle-steering-input',
            steeringInput !== undefined && steeringInput !== null ? steeringInput.toFixed(3) : '-'
        );
        updateField(
            'vehicle-desired-steer-angle',
            desiredSteerAngle !== undefined && desiredSteerAngle !== null ? desiredSteerAngle.toFixed(3) : '-'
        );
        updateField(
            'vehicle-steering-angle-actual',
            steeringAngleActual !== undefined && steeringAngleActual !== null
                ? steeringAngleActual.toFixed(3)
                : '-'
        );
        
        // NEW: Display road center debug information
        const roadCenterAtCarX = v.road_center_at_car_x;
        const roadCenterAtCarY = v.road_center_at_car_y;
        const roadCenterAtCarZ = v.road_center_at_car_z;
        const roadCenterAtLookaheadX = v.road_center_at_lookahead_x;
        const roadCenterAtLookaheadY = v.road_center_at_lookahead_y;
        const roadCenterAtLookaheadZ = v.road_center_at_lookahead_z;
        const roadCenterReferenceT = v.road_center_reference_t;
        
        if (roadCenterAtCarX !== undefined && roadCenterAtCarX !== null) {
            updateField('vehicle-road-center-at-car-x', `${roadCenterAtCarX.toFixed(3)}m`);
            updateField('vehicle-road-center-at-car-y', `${roadCenterAtCarY.toFixed(3)}m`);
            updateField('vehicle-road-center-at-car-z', `${roadCenterAtCarZ.toFixed(3)}m`);
            updateField('vehicle-road-center-at-lookahead-x', `${roadCenterAtLookaheadX.toFixed(3)}m`);
            updateField('vehicle-road-center-at-lookahead-y', `${roadCenterAtLookaheadY.toFixed(3)}m`);
            updateField('vehicle-road-center-at-lookahead-z', `${roadCenterAtLookaheadZ.toFixed(3)}m`);
            updateField('vehicle-road-center-reference-t', `${roadCenterReferenceT.toFixed(4)}`);
            
            // Calculate offset (car position - road center)
            const carPos = v.position;
            if (carPos && carPos.length >= 3) {
                const offsetX = carPos[0] - roadCenterAtCarX;
                const offsetZ = carPos[2] - roadCenterAtCarZ;
                updateField('vehicle-road-center-offset-x', `${offsetX.toFixed(3)}m`);
                updateField('vehicle-road-center-offset-z', `${offsetZ.toFixed(3)}m`);
            } else {
                updateField('vehicle-road-center-offset-x', '- (no car position)');
                updateField('vehicle-road-center-offset-z', '- (no car position)');
            }
            
            // Also update "All Data" tab
            updateField('all-road-center-at-car-x', `${roadCenterAtCarX.toFixed(3)}m`);
            updateField('all-road-center-at-car-y', `${roadCenterAtCarY.toFixed(3)}m`);
            updateField('all-road-center-at-car-z', `${roadCenterAtCarZ.toFixed(3)}m`);
            updateField('all-road-center-at-lookahead-x', `${roadCenterAtLookaheadX.toFixed(3)}m`);
            updateField('all-road-center-at-lookahead-y', `${roadCenterAtLookaheadY.toFixed(3)}m`);
            updateField('all-road-center-at-lookahead-z', `${roadCenterAtLookaheadZ.toFixed(3)}m`);
            updateField('all-road-center-reference-t', `${roadCenterReferenceT.toFixed(4)}`);
            if (carPos && carPos.length >= 3) {
                const offsetX = carPos[0] - roadCenterAtCarX;
                const offsetZ = carPos[2] - roadCenterAtCarZ;
                updateField('all-road-center-offset-x', `${offsetX.toFixed(3)}m`);
                updateField('all-road-center-offset-z', `${offsetZ.toFixed(3)}m`);
            } else {
                updateField('all-road-center-offset-x', '- (no car position)');
                updateField('all-road-center-offset-z', '- (no car position)');
            }
        } else {
            updateField('vehicle-road-center-at-car-x', '- (not available)');
            updateField('vehicle-road-center-at-car-y', '- (not available)');
            updateField('vehicle-road-center-at-car-z', '- (not available)');
            updateField('vehicle-road-center-at-lookahead-x', '- (not available)');
            updateField('vehicle-road-center-at-lookahead-y', '- (not available)');
            updateField('vehicle-road-center-at-lookahead-z', '- (not available)');
            updateField('vehicle-road-center-reference-t', '- (not available)');
            updateField('vehicle-road-center-offset-x', '- (not available)');
            updateField('vehicle-road-center-offset-z', '- (not available)');
            updateField('all-road-center-at-car-x', '- (not available)');
            updateField('all-road-center-at-car-y', '- (not available)');
            updateField('all-road-center-at-car-z', '- (not available)');
            updateField('all-road-center-at-lookahead-x', '- (not available)');
            updateField('all-road-center-at-lookahead-y', '- (not available)');
            updateField('all-road-center-at-lookahead-z', '- (not available)');
            updateField('all-road-center-reference-t', '- (not available)');
            updateField('all-road-center-offset-x', '- (not available)');
            updateField('all-road-center-offset-z', '- (not available)');
        }
        
        if (v.position) {
            updateField('vehicle-x', `${v.position[0].toFixed(3)}m`);
            updateField('vehicle-y', `${v.position[1].toFixed(3)}m`);
            updateField('vehicle-z', `${v.position[2].toFixed(3)}m`);
        }
        if (v.speed !== undefined && v.speed !== null) {
            const speedMph = mpsToMph(v.speed);
            updateField('vehicle-speed', `${v.speed.toFixed(2)} m/s (${speedMph.toFixed(1)} mph)`);
        } else {
            updateField('vehicle-speed', '-');
        }
        const d = this.distanceFromStartSeries && this.currentFrameIndex < this.distanceFromStartSeries.length
            ? this.distanceFromStartSeries[this.currentFrameIndex]
            : null;
        updateField(
            'vehicle-distance-from-start',
            (d !== null && d !== undefined && Number.isFinite(d)) ? `${d.toFixed(2)} m` : '-'
        );
        const longitudinal = this.currentLongitudinalMetrics || { accel: null, jerk: null };
        updateField(
            'vehicle-accel',
            longitudinal.accel !== null && longitudinal.accel !== undefined
                ? `${longitudinal.accel.toFixed(2)} m/s²`
                : '-'
        );
        updateField(
            'vehicle-jerk',
            longitudinal.jerk !== null && longitudinal.jerk !== undefined
                ? `${longitudinal.jerk.toFixed(2)} m/s³`
                : '-'
        );
        if (v.speed_limit !== undefined && v.speed_limit !== null && v.speed_limit > 0) {
            const limitMph = mpsToMph(v.speed_limit);
            updateField('vehicle-speed-limit', `${v.speed_limit.toFixed(2)} m/s (${limitMph.toFixed(1)} mph)`);
        } else {
            updateField('vehicle-speed-limit', '-');
        }
        if (v.speed_limit_preview !== undefined && v.speed_limit_preview !== null && v.speed_limit_preview > 0) {
            const previewMph = mpsToMph(v.speed_limit_preview);
            updateField(
                'vehicle-speed-limit-preview',
                `${v.speed_limit_preview.toFixed(2)} m/s (${previewMph.toFixed(1)} mph)`
            );
        } else {
            updateField('vehicle-speed-limit-preview', '-');
        }
        if (v.speed_limit_preview_distance !== undefined && v.speed_limit_preview_distance !== null && v.speed_limit_preview_distance > 0) {
            updateField('vehicle-speed-limit-preview-distance', `${v.speed_limit_preview_distance.toFixed(1)} m`);
        } else {
            updateField('vehicle-speed-limit-preview-distance', '-');
        }
        
        // Calculate heading from quaternion
        if (v.rotation) {
            const q = v.rotation;
            const heading = Math.atan2(2*(q[3]*q[2] + q[0]*q[1]), 1 - 2*(q[1]*q[1] + q[2]*q[2]));
            updateField('vehicle-heading', `${(heading * 180 / Math.PI).toFixed(2)}°`);
        }
        updateField('vehicle-steering', v.steering_angle !== undefined ? `${(v.steering_angle * 180 / Math.PI).toFixed(2)}°` : '-');
    }

    updateGroundTruthData() {
        if (!this.currentFrameData || !this.currentFrameData.ground_truth) return;
        
        const gt = this.currentFrameData.ground_truth;
        const maxLateralAccel = 2.5;
        const minCurveSpeed = 2.0;
        const mpsToMph = (mps) => mps * 2.236936;
        
        const updateField = (id, value) => {
            const elem = document.getElementById(id);
            const allElem = document.getElementById('all-' + id);
            if (elem) elem.textContent = value;
            if (allElem) allElem.textContent = value;
        };
        
        const gt_left_lane_line_x = gt.left_lane_line_x !== undefined ? gt.left_lane_line_x : (gt.left_lane_x !== undefined ? gt.left_lane_x : undefined);  // Backward compatibility
        const gt_right_lane_line_x = gt.right_lane_line_x !== undefined ? gt.right_lane_line_x : (gt.right_lane_x !== undefined ? gt.right_lane_x : undefined);  // Backward compatibility
        
        updateField('gt-left-x', gt_left_lane_line_x !== undefined ? `${gt_left_lane_line_x.toFixed(3)}m` : '-');
        updateField('gt-right-x', gt_right_lane_line_x !== undefined ? `${gt_right_lane_line_x.toFixed(3)}m` : '-');
        updateField('gt-center-x', gt.lane_center_x !== undefined ? `${gt.lane_center_x.toFixed(3)}m` : '-');
        if (gt.path_curvature !== undefined && gt.path_curvature !== null) {
            updateField('gt-path-curvature', `${gt.path_curvature.toFixed(4)} 1/m`);
            if (Math.abs(gt.path_curvature) > 1e-6) {
                let curveSpeed = Math.sqrt(maxLateralAccel / Math.abs(gt.path_curvature));
                curveSpeed = Math.max(curveSpeed, minCurveSpeed);
                updateField(
                    'gt-curve-speed-limit',
                    `${curveSpeed.toFixed(2)} m/s (${mpsToMph(curveSpeed).toFixed(1)} mph)`
                );
            } else {
                updateField('gt-curve-speed-limit', '-');
            }
        } else {
            updateField('gt-path-curvature', '-');
            updateField('gt-curve-speed-limit', '-');
        }
        
        if (gt_left_lane_line_x !== undefined && gt_right_lane_line_x !== undefined) {
            const width = gt_right_lane_line_x - gt_left_lane_line_x;
            updateField('gt-width', `${width.toFixed(3)}m`);
            
            // Calculate errors if perception data available
            // NOTE: These are PERCEPTION errors (how much perception differs from ground truth)
            if (this.currentFrameData.perception) {
                const p = this.currentFrameData.perception;
                const p_left_lane_line_x = p.left_lane_line_x !== undefined ? p.left_lane_line_x : (p.left_lane_x !== undefined ? p.left_lane_x : undefined);  // Backward compatibility
                const p_right_lane_line_x = p.right_lane_line_x !== undefined ? p.right_lane_line_x : (p.right_lane_x !== undefined ? p.right_lane_x : undefined);  // Backward compatibility
                if (p_left_lane_line_x !== undefined && p_right_lane_line_x !== undefined) {
                    const detectedWidth = p_right_lane_line_x - p_left_lane_line_x;
                    const widthError = Math.abs(detectedWidth - width);
                    updateField('gt-width-error', `${widthError.toFixed(3)}m (perception vs GT)`);
                    
                    const detectedCenter = (p_left_lane_line_x + p_right_lane_line_x) / 2;
                    const centerError = Math.abs(detectedCenter - gt.lane_center_x);
                    updateField('gt-center-error', `${centerError.toFixed(3)}m (perception vs GT)`);
                } else {
                    updateField('gt-width-error', '- (no perception data)');
                    updateField('gt-center-error', '- (no perception data)');
                }
            } else {
                updateField('gt-width-error', '- (no perception data)');
                updateField('gt-center-error', '- (no perception data)');
            }
        }
    }


    updateOverlays() {
        this.overlayRenderer.clear();
        this.projectionDiagnostics = {};
        let plannerPathForMetrics = [];
        let oraclePathForMetrics = [];
        const forceMainViewEgoAnchoring = true;
        const mainViewAnchorPoint = { x: 0.0, y: 1.5 };
        
        if (!this.currentFrameData) {
            console.log('[OVERLAY] No frame data available');
            return;
        }
        
        console.log('[OVERLAY] Updating overlays:', {
            hasPerception: !!this.currentFrameData.perception,
            hasGroundTruth: !!this.currentFrameData.ground_truth,
            hasTrajectory: !!this.currentFrameData.trajectory,
            toggleGroundTruth: document.getElementById('toggle-ground-truth').checked,
            toggleLanes: document.getElementById('toggle-lanes').checked
        });
        
        // NEW: Get actual 8m position from Unity camera calibration (if available)
        // This is the TRUE y pixel where 8m on the ground appears, from Unity's WorldToScreenPoint
        // CRITICAL: Cache the last valid value so black line persists across frames
        // (Unity only calculates it every 60 frames, but we want to show it on all frames)
        let y8mActual = null;
        if (this.currentFrameData.vehicle && 
            this.currentFrameData.vehicle.camera_8m_screen_y !== undefined) {
            const camera8mY = this.currentFrameData.vehicle.camera_8m_screen_y;
            if (camera8mY > 0) {
                // Valid value - use it and cache it
                y8mActual = camera8mY;
                this.lastValidY8m = camera8mY;  // Cache for future frames
            } else if (this.lastValidY8m !== undefined && this.lastValidY8m > 0) {
                // Invalid value (-1.0) but we have a cached valid value - use cached
                y8mActual = this.lastValidY8m;
            }
        } else if (this.lastValidY8m !== undefined && this.lastValidY8m > 0) {
            // No vehicle data but we have cached value - use cached
            y8mActual = this.lastValidY8m;
        }

        if (y8mActual !== null && y8mActual > 0) {
            const baseDistance = 8.0 * ((this.overlayRenderer.imageHeight - y8mActual) / this.overlayRenderer.imageHeight);
            this.overlayRenderer.setBaseDistance(baseDistance);
        }

        let yLookaheadActual = null;
        if (this.currentFrameData.vehicle &&
            this.currentFrameData.vehicle.camera_lookahead_screen_y !== undefined) {
            const lookaheadY = this.currentFrameData.vehicle.camera_lookahead_screen_y;
            if (lookaheadY > 0) {
                yLookaheadActual = lookaheadY;
                this.lastValidYLookahead = lookaheadY;
            } else if (this.lastValidYLookahead !== undefined && this.lastValidYLookahead > 0) {
                yLookaheadActual = this.lastValidYLookahead;
            }
        } else if (this.lastValidYLookahead !== undefined && this.lastValidYLookahead > 0) {
            yLookaheadActual = this.lastValidYLookahead;
        }
        
        // NEW: Update overlay renderer with Unity's actual horizontal FOV from recording
        // This ensures visualizer uses the same FOV that Unity actually uses (not hardcoded 110°)
        if (this.currentFrameData.vehicle && 
            this.currentFrameData.vehicle.camera_horizontal_fov !== undefined &&
            this.currentFrameData.vehicle.camera_horizontal_fov > 0) {
            const unityHorizontalFOV = this.currentFrameData.vehicle.camera_horizontal_fov;
            this.overlayRenderer.setCameraFov(unityHorizontalFOV);
        }

        const vehicle = this.currentFrameData?.vehicle || {};
        const streamFrontFrameDelta = Number(vehicle.stream_front_frame_id_delta);
        const streamFrontUnityDtMs = Number(vehicle.stream_front_unity_dt_ms);
        const syncPolicy = String(this.currentRecordingMeta?.metadata?.stream_sync_policy || '').toLowerCase();
        const frameDeltaRiskThreshold = (syncPolicy === 'latest') ? 3.0 : 2.0;
        const unityDtRiskThresholdMs = 20.0;
        const frameDeltaRisk = Number.isFinite(streamFrontFrameDelta) && streamFrontFrameDelta >= frameDeltaRiskThreshold;
        const unityDtRisk = Number.isFinite(streamFrontUnityDtMs) && Math.abs(streamFrontUnityDtMs) >= unityDtRiskThresholdMs;
        const cadenceRisk = frameDeltaRisk || unityDtRisk;
        const sync = this.currentFrameData?.sync || {};
        const syncTrajStatus = String(sync?.trajectory_alignment_status || '').toLowerCase();
        const syncControlStatus = String(sync?.control_alignment_status || '').toLowerCase();
        const hasSyncContract = Boolean(syncTrajStatus || syncControlStatus);
        const overlayAlignmentRisk = (
            syncTrajStatus === 'misaligned' ||
            syncTrajStatus === 'missing' ||
            syncControlStatus === 'misaligned' ||
            syncControlStatus === 'missing'
        );
        const overlayDegradeRisk = hasSyncContract ? overlayAlignmentRisk : (cadenceRisk || overlayAlignmentRisk);
        this.currentOverlaySnapRisk = overlayDegradeRisk;
        
        // Draw black reference line FIRST (shows where 8m actually appears)
        // This line is always drawn, using cached value if current frame doesn't have it
        if (y8mActual !== null && y8mActual > 0) {
            this.overlayRenderer.drawReferenceLine(y8mActual);
        } else {
            // Fallback: Draw at default 350px if no valid 8m position available
            this.overlayRenderer.drawReferenceLine(350);
        }
        
        // Draw segmentation mask (model output) before lane overlays
        if (document.getElementById('toggle-seg-mask').checked) {
            const p = this.currentFrameData.perception;
            const method = p && p.detection_method ? String(p.detection_method).toLowerCase() : '';
            if (method === 'segmentation' && p && p.segmentation_mask_png) {
                const maskData = this.overlayRenderer.drawSegmentationMaskFromPng(
                    p.segmentation_mask_png,
                    '#ffd400',
                    '#00bfff',
                    0.75,
                    () => this.updateOverlays()
                );
                if (maskData) {
                    this.overlayRenderer.drawSegmentationMaskImageData(maskData);
                }
            }
        }

        // Draw ground truth FIRST (green lines) - background layer
        if (document.getElementById('toggle-ground-truth').checked) {
            if (this.currentFrameData.ground_truth) {
                const gt = this.currentFrameData.ground_truth;
                // Extract ground truth lane line positions (with backward compatibility)
                const gt_left_lane_line_x = gt.left_lane_line_x !== undefined ? gt.left_lane_line_x : (gt.left_lane_x !== undefined ? gt.left_lane_x : undefined);
                const gt_right_lane_line_x = gt.right_lane_line_x !== undefined ? gt.right_lane_line_x : (gt.right_lane_x !== undefined ? gt.right_lane_x : undefined);
                
                if (gt_left_lane_line_x !== undefined && gt_right_lane_line_x !== undefined) {
                    // Draw ground truth in green (solid lines)
                    // FIXED: Always use tunable slider distance (user can override actual distance)
                    // The slider allows manual tuning to align green lines with red lines
                    // If user wants to use actual distance, they can set slider to match it
                    this.overlayRenderer.drawGroundTruth(gt_left_lane_line_x, gt_right_lane_line_x, this.groundTruthDistance, y8mActual);
                }
            }
        }
        
        // Draw fit points (points used for polynomial fitting) - NEW
        const fitPointsToggle = document.getElementById('toggle-fit-points');
        if (fitPointsToggle && fitPointsToggle.checked) {
            // First try to use fit_points from generate-debug cache (on-demand, always current code)
            let fit_points_left = null;
            let fit_points_right = null;
            
            if (this.generatedFitPointsCache && this.generatedFitPointsCache[this.currentFrameIndex]) {
                const cached = this.generatedFitPointsCache[this.currentFrameIndex];
                fit_points_left = cached.left;
                fit_points_right = cached.right;
            }
            
            // Fallback to stored fit_points from recording (if available)
            if (!fit_points_left && !fit_points_right && this.currentFrameData.perception) {
                const p = this.currentFrameData.perception;
                fit_points_left = p.fit_points_left;
                fit_points_right = p.fit_points_right;
            }
            
            // Draw points if available
            const cfgMin = Number.isFinite(Number(this.summaryConfig?.segmentation_fit_min_row_ratio))
                ? Number(this.summaryConfig.segmentation_fit_min_row_ratio)
                : 0.45;
            const cfgMax = Number.isFinite(Number(this.summaryConfig?.segmentation_fit_max_row_ratio))
                ? Number(this.summaryConfig.segmentation_fit_max_row_ratio)
                : 0.85;
            const leftFiltered = this.filterFitPointsToRoadRegion(fit_points_left, cfgMin, cfgMax);
            const rightFiltered = this.filterFitPointsToRoadRegion(fit_points_right, cfgMin, cfgMax);
            if (leftFiltered.length > 0) {
                this.overlayRenderer.drawFitPoints(leftFiltered, '#ff00ff', 3);  // Magenta for left lane
            }
            if (rightFiltered.length > 0) {
                this.overlayRenderer.drawFitPoints(rightFiltered, '#00ffff', 3);  // Cyan for right lane
            }
        }

        const segFitPointsToggle = document.getElementById('toggle-seg-fit-points');
        if (segFitPointsToggle && segFitPointsToggle.checked) {
            const p = this.currentFrameData.perception;
            const cfgMin = Number.isFinite(Number(this.summaryConfig?.segmentation_fit_min_row_ratio))
                ? Number(this.summaryConfig.segmentation_fit_min_row_ratio)
                : 0.45;
            const cfgMax = Number.isFinite(Number(this.summaryConfig?.segmentation_fit_max_row_ratio))
                ? Number(this.summaryConfig.segmentation_fit_max_row_ratio)
                : 0.85;
            const leftFiltered = this.filterFitPointsToRoadRegion(p?.fit_points_left, cfgMin, cfgMax);
            const rightFiltered = this.filterFitPointsToRoadRegion(p?.fit_points_right, cfgMin, cfgMax);
            if (leftFiltered.length > 0) {
                this.overlayRenderer.drawFitPoints(leftFiltered, '#ffd400', 3);  // Yellow for left lane
            }
            if (rightFiltered.length > 0) {
                this.overlayRenderer.drawFitPoints(rightFiltered, '#00bfff', 3);  // Blue for right lane
            }
        }
        
        // Draw perception ROI (CV mask region)
        const roiToggle = document.getElementById('toggle-perception-roi');
        if (roiToggle && roiToggle.checked) {
            const w = this.overlayRenderer.imageWidth;
            const h = this.overlayRenderer.imageHeight;
            const yTop = h * 0.18;
            const yBottom = h * 0.80;
            this.overlayRenderer.drawRoiRect(0, yTop, w, yBottom, '#ffd400', 2, true);
        }
        const segFitRoiToggle = document.getElementById('toggle-seg-fit-roi');
        if (segFitRoiToggle && segFitRoiToggle.checked) {
            const minRatio = this.summaryConfig?.segmentation_fit_min_row_ratio;
            const maxRatio = this.summaryConfig?.segmentation_fit_max_row_ratio;
            const h = this.overlayRenderer.imageHeight;
            const w = this.overlayRenderer.imageWidth;
            if (maxRatio !== undefined && maxRatio !== null && maxRatio > 0) {
                const yMin = h * ((minRatio !== undefined && minRatio !== null) ? minRatio : 0.45);
                const yMax = h * maxRatio;
                this.overlayRenderer.drawRoiRect(0, yMin, w, yMax, '#00e5ff', 2, true);
                this.overlayRenderer.drawHorizontalLine(yMin, '#00e5ff', 2, true);
                this.overlayRenderer.drawHorizontalLine(yMax, '#00e5ff', 2, true);
            }
        }

        // Draw detected lane lines SECOND (red vertical lines) - overlay layer
        // This allows easy comparison: Green = GT, Red = Detected positions
        // FIXED: If we have polynomial coefficients, use them to draw red lines at y=350px
        // This ensures red lines match orange curves at the black line
        if (document.getElementById('toggle-lanes').checked) {
            if (this.currentFrameData.perception) {
                const p = this.currentFrameData.perception;
                const isCv = (p.detection_method || '').toLowerCase() === 'cv';
                // Extract perception lane line positions (with backward compatibility)
                const left_lane_line_x = p.left_lane_line_x !== undefined ? p.left_lane_line_x : (p.left_lane_x !== undefined ? p.left_lane_x : undefined);
                const right_lane_line_x = p.right_lane_line_x !== undefined ? p.right_lane_line_x : (p.right_lane_x !== undefined ? p.right_lane_x : undefined);
                const perceptionDistance = this.currentFrameData.vehicle && this.currentFrameData.vehicle.ground_truth_lookahead_distance
                    ? this.currentFrameData.vehicle.ground_truth_lookahead_distance
                    : 8.0;
                
                // Prefer polynomial coefficients only for CV (matches orange curves exactly)
                if (isCv && p.lane_line_coefficients && Array.isArray(p.lane_line_coefficients) && p.lane_line_coefficients.length >= 2) {
                    // NEW: Use actual 8m position so red lines align with black line
                    this.overlayRenderer.drawLaneLinesFromCoefficients(p.lane_line_coefficients, 350, '#ff0000', y8mActual);
                } else if (left_lane_line_x !== undefined && right_lane_line_x !== undefined) {
                    // Fallback: Use vehicle coords if coefficients not available
                    // FIXED: Keep red lines at fixed 8.0m (don't move visually)
                    // Width calculation will be updated separately using tunable distance
                    this.overlayRenderer.drawLaneLinesFromVehicleCoords(
                        left_lane_line_x, right_lane_line_x, perceptionDistance, '#ff0000', yLookaheadActual || y8mActual
                    );
                }

                // Draw perceived center line (cyan) when available, regardless of curves/lines source
                const perceptionCenterX = p.perception_lane_center_x !== undefined
                    ? p.perception_lane_center_x
                    : (
                        left_lane_line_x !== undefined && right_lane_line_x !== undefined
                            ? (left_lane_line_x + right_lane_line_x) / 2.0
                            : undefined
                    );
                const perceptionLookahead = p.perception_lookahead_distance
                    ? p.perception_lookahead_distance
                    : perceptionDistance;
                if (perceptionCenterX !== undefined) {
                    this.overlayRenderer.drawCenterLineFromVehicleCoords(
                        perceptionCenterX, perceptionLookahead, '#00ffff', yLookaheadActual || y8mActual
                    );
                }
            }
        }
        
        // Draw trajectory (if available)
        if (document.getElementById('toggle-trajectory').checked) {
            if (this.currentFrameData.trajectory && this.currentFrameData.trajectory.trajectory_points) {
                let trajectoryMinY = Math.floor(this.overlayRenderer.imageHeight * 0.2);
                if (y8mActual !== null && y8mActual > 0) {
                    const pxPerMeter = (this.overlayRenderer.imageHeight - y8mActual) / 8.0;
                    if (pxPerMeter > 0) {
                        const metersToShow = 17.5;
                        const yForMeters = this.overlayRenderer.imageHeight - (metersToShow * pxPerMeter);
                        trajectoryMinY = Math.max(0, Math.floor(yForMeters));
                    }
                }

                const rawTrajPoints = this.currentFrameData.trajectory.trajectory_points;
                const trajPoints = this.getDisplayTrajectoryPoints(rawTrajPoints);
                const mainRenderTraj = this.toForwardMonotonicPath(trajPoints);
                const trajDiag = this.currentFrameData?.trajectory || {};
                const dynamicHorizonApplied = Number(trajDiag?.diag_dynamic_effective_horizon_applied) > 0.5;
                const dynamicHorizonMeters = Number(trajDiag?.diag_dynamic_effective_horizon_m);
                // Fallback: use PP lookahead from control when trajectory diag not available
                const ppLookaheadM = Number(this.currentFrameData?.control?.pp_lookahead_distance);
                const mainHorizonM = (dynamicHorizonApplied && Number.isFinite(dynamicHorizonMeters))
                    ? dynamicHorizonMeters
                    : (Number.isFinite(ppLookaheadM) ? ppLookaheadM : null);
                const mainRenderTrajDisplaySource = mainHorizonM != null && mainHorizonM > 0
                    ? this.trimPathToForwardHorizon(mainRenderTraj, mainHorizonM)
                    : mainRenderTraj;
                const mainRenderTrajDisplay = forceMainViewEgoAnchoring
                    ? this.alignPathStartToAnchor(mainRenderTrajDisplaySource, mainViewAnchorPoint)
                    : mainRenderTrajDisplaySource;
                this.projectionDiagnostics.traj_display_trimmed_dynamic_horizon = mainHorizonM != null && mainHorizonM > 0;
                this.projectionDiagnostics.traj_display_trimmed_dynamic_horizon_m = mainHorizonM;
                this.projectionDiagnostics.traj_display_trimmed_points_raw = Number(mainRenderTraj.length);
                this.projectionDiagnostics.traj_display_trimmed_points_kept = Number(mainRenderTrajDisplaySource.length);
                plannerPathForMetrics = mainRenderTraj;
                this.projectionDiagnostics.source_turn_sign = this.computeTurnSign(mainRenderTraj, 'x', 'y');
                if (mainRenderTrajDisplay.length) {
                    const projected = this.projectTrajectoryToImage(mainRenderTrajDisplay);
                    if (projected && projected.length > 1) {
                        const clipped = [];
                        let prev = null;
                        for (const pt of projected) {
                            if (!Number.isFinite(pt?.x) || !Number.isFinite(pt?.y)) continue;
                            if (pt.y > this.overlayRenderer.imageHeight) continue;
                            if (!forceMainViewEgoAnchoring && pt.y < trajectoryMinY) continue;
                            if (prev) {
                                const jumpPx = Math.hypot(pt.x - prev.x, pt.y - prev.y);
                                if (jumpPx > 140) {
                                    prev = pt;
                                    continue;
                                }
                            }
                            clipped.push(pt);
                            prev = pt;
                        }
                        if (overlayDegradeRisk) {
                            this.overlayRenderer.drawImagePoints(clipped, '#ff00ff', 2);
                        } else {
                            this.overlayRenderer.drawImagePath(clipped, '#ff00ff', 2);
                        }
                        const diag = projected._diag || {};
                        this.projectionDiagnostics.main_first_visible_src_y_m = diag.main_first_visible_src_y_m;
                        this.projectionDiagnostics.main_mirror_sanity = diag.main_mirror_sanity || '-';
                        this.projectionDiagnostics.main_nearfield_blend = diag.main_nearfield_blend || '-';
                        this.projectionDiagnostics.main_nearfield_y_offset_m = diag.main_nearfield_y_offset_m;
                        this.projectionDiagnostics.main_nearfield_blend_distance_m = diag.main_nearfield_blend_distance_m;
                        this.projectionDiagnostics.main_turn_sign = this.computeTurnSign(projected, 'srcX', 'srcY');
                    } else {
                        const sortedPoints = [...mainRenderTrajDisplay]
                            .filter(point => point.y >= 0)
                            .sort((a, b) => (a.y || 0) - (b.y || 0));
                        this.overlayRenderer.drawTrajectory(
                            sortedPoints,
                            '#ff00ff',
                            2,
                            trajectoryMinY,
                            this.overlayRenderer.imageHeight
                        );
                        this.projectionDiagnostics.main_first_visible_src_y_m = null;
                        this.projectionDiagnostics.main_mirror_sanity = 'fallback';
                        this.projectionDiagnostics.main_nearfield_blend = this.projectionNearFieldBlendEnabled ? 'on' : 'off';
                        this.projectionDiagnostics.main_nearfield_y_offset_m = Number(this.projectionNearFieldGroundYOffsetMeters);
                        this.projectionDiagnostics.main_nearfield_blend_distance_m = Number(this.projectionNearFieldBlendDistanceMeters);
                        this.projectionDiagnostics.main_turn_sign = this.computeTurnSign(mainRenderTraj, 'x', 'y');
                    }
                }
            }
        }

        // Draw oracle trajectory (display only)
        if (document.getElementById('toggle-oracle-trajectory')?.checked) {
            const oracleScreenPoints = this.currentFrameData?.vehicle?.oracle_trajectory_screen_points;
            let drewScreenOracle = false;
            if (!forceMainViewEgoAnchoring && Array.isArray(oracleScreenPoints) && oracleScreenPoints.length > 1) {
                const validOracleScreenPoints = oracleScreenPoints
                    .map((p) => ({ x: Number(p?.x), y: Number(p?.y), valid: Boolean(p?.valid) }))
                    .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && p.valid);
                if (validOracleScreenPoints.length > 1) {
                    if (overlayDegradeRisk) {
                        this.overlayRenderer.drawImagePoints(validOracleScreenPoints, '#66ff66', 2);
                    } else {
                        this.overlayRenderer.drawImagePath(validOracleScreenPoints, '#66ff66', 2);
                    }
                    drewScreenOracle = true;
                }
            }
            const oracleWorldPoints = this.currentFrameData?.vehicle?.oracle_trajectory_world_points;
            let drewWorldOracle = false;
            if (!forceMainViewEgoAnchoring && !drewScreenOracle && Array.isArray(oracleWorldPoints) && oracleWorldPoints.length > 1) {
                const projectedWorldOracle = this.projectWorldPointsToImage(oracleWorldPoints);
                if (projectedWorldOracle && projectedWorldOracle.length > 1) {
                    if (overlayDegradeRisk) {
                        this.overlayRenderer.drawImagePoints(projectedWorldOracle, '#66ff66', 2);
                    } else {
                        this.overlayRenderer.drawImagePath(projectedWorldOracle, '#66ff66', 2);
                    }
                    drewWorldOracle = true;
                }
            }
            const oraclePoints = this.currentFrameData?.trajectory?.oracle_points;
            const renderOracle = (Array.isArray(oraclePoints) && oraclePoints.length > 0)
                ? this.toForwardMonotonicPath(oraclePoints)
                : [];
            if (renderOracle.length > 0) {
                oraclePathForMetrics = renderOracle;
            }
            const renderOracleDisplay = forceMainViewEgoAnchoring
                ? this.alignPathStartToAnchor(renderOracle, mainViewAnchorPoint)
                : renderOracle;
            if (!drewScreenOracle && !drewWorldOracle && renderOracleDisplay.length > 0) {
                const projectedOracle = this.projectTrajectoryToImage(renderOracleDisplay);
                if (projectedOracle && projectedOracle.length > 1) {
                    if (overlayDegradeRisk) {
                        this.overlayRenderer.drawImagePoints(projectedOracle, '#66ff66', 2);
                    } else {
                        this.overlayRenderer.drawImagePath(projectedOracle, '#66ff66', 2);
                    }
                } else {
                    const sortedOracle = [...renderOracleDisplay]
                        .filter(point => point.y >= 0)
                        .sort((a, b) => (a.y || 0) - (b.y || 0));
                    this.overlayRenderer.drawTrajectory(
                        sortedOracle,
                        '#66ff66',
                        2,
                        null,
                        this.overlayRenderer.imageHeight
                    );
                }
            }
        }
        if (forceMainViewEgoAnchoring) {
            const projectedAnchor = this.projectTrajectoryToImage([mainViewAnchorPoint]);
            if (Array.isArray(projectedAnchor) && projectedAnchor.length > 0) {
                const anchorPx = projectedAnchor[0];
                const ctx = this.overlayRenderer.ctx;
                if (ctx && Number.isFinite(Number(anchorPx?.x)) && Number.isFinite(Number(anchorPx?.y))) {
                    ctx.save();
                    ctx.strokeStyle = '#ffffff';
                    ctx.fillStyle = '#ffffff';
                    ctx.lineWidth = 1.5;
                    ctx.beginPath();
                    ctx.arc(anchorPx.x, anchorPx.y, 3, 0, Math.PI * 2);
                    ctx.fill();
                    ctx.beginPath();
                    ctx.arc(anchorPx.x, anchorPx.y, 6, 0, Math.PI * 2);
                    ctx.stroke();
                    ctx.restore();
                }
                this.projectionDiagnostics.traj_compare_anchor_px_x = Number(anchorPx?.x);
                this.projectionDiagnostics.traj_compare_anchor_px_y = Number(anchorPx?.y);
            }
            this.projectionDiagnostics.traj_compare_anchor_local_x_m = Number(mainViewAnchorPoint.x);
            this.projectionDiagnostics.traj_compare_anchor_local_y_m = Number(mainViewAnchorPoint.y);
        }
        const lateralMetrics = this.computeLateralErrorMetrics(plannerPathForMetrics, oraclePathForMetrics);
        this.projectionDiagnostics.lateral_error_5m = lateralMetrics.err5m;
        this.projectionDiagnostics.lateral_error_10m = lateralMetrics.err10m;
        this.projectionDiagnostics.lateral_error_15m = lateralMetrics.err15m;
        this.projectionDiagnostics.lateral_error_source = lateralMetrics.source;
        const turnMismatch = this.computeTurnStrengthMismatchMetrics(plannerPathForMetrics, oraclePathForMetrics);
        this.projectionDiagnostics.heading_delta_5m_deg = turnMismatch.headingDelta5mDeg;
        this.projectionDiagnostics.heading_delta_10m_deg = turnMismatch.headingDelta10mDeg;
        this.projectionDiagnostics.heading_delta_15m_deg = turnMismatch.headingDelta15mDeg;
        this.projectionDiagnostics.curvature_ratio_5m = turnMismatch.curvatureRatio5m;
        this.projectionDiagnostics.curvature_ratio_10m = turnMismatch.curvatureRatio10m;
        this.projectionDiagnostics.curvature_ratio_15m = turnMismatch.curvatureRatio15m;
        this.projectionDiagnostics.turn_mismatch_source = turnMismatch.source;
        const trajWaterfall = this.computeTrajectorySuppressionWaterfall(plannerPathForMetrics, oraclePathForMetrics, turnMismatch);
        this.projectionDiagnostics.traj_heading_zero_gate = trajWaterfall.headingZeroGate;
        this.projectionDiagnostics.traj_heading_zero_gate_center_a = trajWaterfall.headingZeroGateCenterA;
        this.projectionDiagnostics.traj_heading_zero_gate_threshold = trajWaterfall.headingZeroGateThreshold;
        this.projectionDiagnostics.traj_heading_zero_gate_center_a_on_threshold = trajWaterfall.headingZeroGateCenterAOnThreshold;
        this.projectionDiagnostics.traj_heading_zero_gate_center_a_off_threshold = trajWaterfall.headingZeroGateCenterAOffThreshold;
        this.projectionDiagnostics.traj_heading_zero_gate_heading_on_threshold_rad = trajWaterfall.headingZeroGateHeadingOnThresholdRad;
        this.projectionDiagnostics.traj_heading_zero_gate_heading_off_threshold_rad = trajWaterfall.headingZeroGateHeadingOffThresholdRad;
        this.projectionDiagnostics.traj_small_heading_gate = trajWaterfall.smallHeadingGate;
        this.projectionDiagnostics.traj_small_heading_gate_heading_rad = trajWaterfall.smallHeadingGateHeadingRad;
        this.projectionDiagnostics.traj_small_heading_gate_threshold_rad = trajWaterfall.smallHeadingGateThresholdRad;
        this.projectionDiagnostics.traj_multilookahead_active = trajWaterfall.multiLookaheadActive;
        this.projectionDiagnostics.traj_multilookahead_method = trajWaterfall.multiLookaheadMethod;
        this.projectionDiagnostics.traj_smoothing_jump_reject = trajWaterfall.smoothingJumpReject;
        this.projectionDiagnostics.traj_ref_x_rate_limit_active = trajWaterfall.refXRateLimitActive;
        this.projectionDiagnostics.traj_raw_ref_heading = trajWaterfall.rawRefHeading;
        this.projectionDiagnostics.traj_smoothed_ref_heading = trajWaterfall.smoothedRefHeading;
        this.projectionDiagnostics.traj_heading_suppression_abs = trajWaterfall.headingSuppressionAbs;
        this.projectionDiagnostics.traj_raw_ref_x = trajWaterfall.rawRefX;
        this.projectionDiagnostics.traj_smoothed_ref_x = trajWaterfall.smoothedRefX;
        this.projectionDiagnostics.traj_ref_x_suppression_abs = trajWaterfall.refXSuppressionAbs;
        this.projectionDiagnostics.traj_smoothing_alpha = trajWaterfall.smoothingAlpha;
        this.projectionDiagnostics.traj_smoothing_alpha_x = trajWaterfall.smoothingAlphaX;
        this.projectionDiagnostics.traj_ml_heading_base = trajWaterfall.mlHeadingBase;
        this.projectionDiagnostics.traj_ml_heading_far = trajWaterfall.mlHeadingFar;
        this.projectionDiagnostics.traj_ml_heading_blended = trajWaterfall.mlHeadingBlended;
        this.projectionDiagnostics.traj_ml_blend_alpha = trajWaterfall.mlBlendAlpha;
        this.projectionDiagnostics.traj_dynamic_horizon_m = trajWaterfall.dynamicHorizonM;
        this.projectionDiagnostics.traj_dynamic_horizon_base_m = trajWaterfall.dynamicHorizonBaseM;
        this.projectionDiagnostics.traj_dynamic_horizon_min_m = trajWaterfall.dynamicHorizonMinM;
        this.projectionDiagnostics.traj_dynamic_horizon_max_m = trajWaterfall.dynamicHorizonMaxM;
        this.projectionDiagnostics.traj_dynamic_horizon_speed_scale = trajWaterfall.dynamicHorizonSpeedScale;
        this.projectionDiagnostics.traj_dynamic_horizon_curvature_scale = trajWaterfall.dynamicHorizonCurvatureScale;
        this.projectionDiagnostics.traj_dynamic_horizon_confidence_scale = trajWaterfall.dynamicHorizonConfidenceScale;
        this.projectionDiagnostics.traj_dynamic_horizon_final_scale = trajWaterfall.dynamicHorizonFinalScale;
        this.projectionDiagnostics.traj_dynamic_horizon_speed_mps = trajWaterfall.dynamicHorizonSpeedMps;
        this.projectionDiagnostics.traj_dynamic_horizon_curvature_abs = trajWaterfall.dynamicHorizonCurvatureAbs;
        this.projectionDiagnostics.traj_dynamic_horizon_confidence_used = trajWaterfall.dynamicHorizonConfidenceUsed;
        this.projectionDiagnostics.traj_dynamic_horizon_limiter_code = trajWaterfall.dynamicHorizonLimiterCode;
        this.projectionDiagnostics.traj_dynamic_horizon_applied = trajWaterfall.dynamicHorizonApplied;
        this.projectionDiagnostics.traj_speed_horizon_guardrail_active = trajWaterfall.speedHorizonGuardrailActive;
        this.projectionDiagnostics.traj_speed_horizon_guardrail_margin_m = trajWaterfall.speedHorizonGuardrailMarginM;
        this.projectionDiagnostics.traj_speed_horizon_guardrail_horizon_m = trajWaterfall.speedHorizonGuardrailHorizonM;
        this.projectionDiagnostics.traj_speed_horizon_guardrail_time_headway_s = trajWaterfall.speedHorizonGuardrailTimeHeadwayS;
        this.projectionDiagnostics.traj_speed_horizon_guardrail_margin_buffer_m = trajWaterfall.speedHorizonGuardrailMarginBufferM;
        this.projectionDiagnostics.traj_speed_horizon_guardrail_allowed_speed_mps = trajWaterfall.speedHorizonGuardrailAllowedSpeedMps;
        this.projectionDiagnostics.traj_speed_horizon_guardrail_target_speed_before_mps = trajWaterfall.speedHorizonGuardrailTargetSpeedBeforeMps;
        this.projectionDiagnostics.traj_speed_horizon_guardrail_target_speed_after_mps = trajWaterfall.speedHorizonGuardrailTargetSpeedAfterMps;
        this.projectionDiagnostics.traj_far_band_contribution_limited_active = trajWaterfall.farBandContributionLimitedActive;
        this.projectionDiagnostics.traj_far_band_contribution_limit_start_m = trajWaterfall.farBandContributionLimitStartM;
        this.projectionDiagnostics.traj_far_band_contribution_limit_gain = trajWaterfall.farBandContributionLimitGain;
        this.projectionDiagnostics.traj_far_band_contribution_scale_mean_12_20m = trajWaterfall.farBandContributionScaleMean12to20m;
        this.projectionDiagnostics.traj_far_band_contribution_limited_frac_12_20m = trajWaterfall.farBandContributionLimitedFrac12to20m;
        this.projectionDiagnostics.traj_x_clip_count = trajWaterfall.xClipCount;
        this.projectionDiagnostics.traj_heavy_x_clipping = trajWaterfall.heavyXClipping;
        this.projectionDiagnostics.traj_preclip_abs_max = trajWaterfall.preclipXAbsMax;
        this.projectionDiagnostics.traj_preclip_abs_p95 = trajWaterfall.preclipXAbsP95;
        this.projectionDiagnostics.traj_preclip_mean_0_8m = trajWaterfall.preclipAbsMean0to8m;
        this.projectionDiagnostics.traj_preclip_mean_8_12m = trajWaterfall.preclipAbsMean8to12m;
        this.projectionDiagnostics.traj_preclip_mean_12_20m = trajWaterfall.preclipAbsMean12to20m;
        this.projectionDiagnostics.traj_preclip_lane_source_abs_mean_12_20m = trajWaterfall.preclipAbsMean12to20mLaneSourceX;
        this.projectionDiagnostics.traj_preclip_distance_scale_abs_mean_12_20m = trajWaterfall.preclipAbsMean12to20mDistanceScaleDeltaX;
        this.projectionDiagnostics.traj_preclip_camera_offset_abs_mean_12_20m = trajWaterfall.preclipAbsMean12to20mCameraOffsetDeltaX;
        this.projectionDiagnostics.traj_preclip_lane_source_mean_12_20m = trajWaterfall.preclipMean12to20mLaneSourceX;
        this.projectionDiagnostics.traj_preclip_distance_scale_mean_12_20m = trajWaterfall.preclipMean12to20mDistanceScaleDeltaX;
        this.projectionDiagnostics.traj_preclip_camera_offset_mean_12_20m = trajWaterfall.preclipMean12to20mCameraOffsetDeltaX;
        this.projectionDiagnostics.traj_postclip_mean_12_20m = trajWaterfall.postclipAbsMean12to20m;
        this.projectionDiagnostics.traj_postclip_nearclip_frac_12_20m = trajWaterfall.postclipNearClipFrac12to20m;
        this.projectionDiagnostics.traj_front_frame_delta = trajWaterfall.frontFrameIdDelta;
        this.projectionDiagnostics.traj_front_unity_dt_ms = trajWaterfall.frontUnityDtMs;
        this.projectionDiagnostics.traj_overlay_snap_risk = trajWaterfall.overlaySnapRisk;
        this.projectionDiagnostics.traj_contract_misaligned_risk = trajWaterfall.contractMisalignedRisk;
        this.projectionDiagnostics.traj_cadence_risk = trajWaterfall.cadenceRisk;
        this.projectionDiagnostics.traj_cadence_policy = trajWaterfall.cadencePolicy;
        this.projectionDiagnostics.traj_cadence_frame_delta_threshold = trajWaterfall.cadenceFrameDeltaRiskThreshold;
        this.projectionDiagnostics.traj_cadence_unity_dt_threshold_ms = trajWaterfall.cadenceUnityDtRiskThresholdMs;
        this.projectionDiagnostics.traj_cadence_frame_delta_risk = trajWaterfall.cadenceFrameDeltaRisk;
        this.projectionDiagnostics.traj_cadence_unity_dt_risk = trajWaterfall.cadenceUnityDtRisk;
        this.projectionDiagnostics.traj_control_curv_ratio_10m = trajWaterfall.controlCurvVsOracleRatio10m;
        this.projectionDiagnostics.traj_underturn_10m_flag = trajWaterfall.underTurnFlag10m;
        this.projectionDiagnostics.traj_band_err_0_8m = trajWaterfall.bandErr0to8m;
        this.projectionDiagnostics.traj_band_err_8_12m = trajWaterfall.bandErr8to12m;
        this.projectionDiagnostics.traj_band_err_12_20m = trajWaterfall.bandErr12to20m;
        this.projectionDiagnostics.traj_band_absx_max_12_20m = trajWaterfall.bandPlannerAbsXMax12to20m;
        this.projectionDiagnostics.traj_band_nearclip_frac_12_20m = trajWaterfall.bandNearClipFrac12to20m;
        this.projectionDiagnostics.traj_dominant_failure_band = trajWaterfall.dominantFailureBand;
        this.projectionDiagnostics.traj_triage_hint = trajWaterfall.triageHint;
        this.projectionDiagnostics.traj_waterfall_source = trajWaterfall.source;
        this.projectionDiagnostics.sync_overall_status = trajWaterfall.syncOverallStatus;
        this.projectionDiagnostics.sync_traj_status = trajWaterfall.syncTrajStatus;
        this.projectionDiagnostics.sync_traj_reason = trajWaterfall.syncTrajReason;
        this.projectionDiagnostics.sync_control_status = trajWaterfall.syncControlStatus;
        this.projectionDiagnostics.sync_control_reason = trajWaterfall.syncControlReason;
        this.projectionDiagnostics.sync_window_ms = trajWaterfall.syncWindowMs;
        this.projectionDiagnostics.sync_dt_cam_traj_ms = trajWaterfall.syncDtCamTrajMs;
        this.projectionDiagnostics.sync_dt_cam_control_ms = trajWaterfall.syncDtCamControlMs;
        this.projectionDiagnostics.sync_dt_cam_vehicle_ms = trajWaterfall.syncDtCamVehicleMs;
        this.projectionDiagnostics.clock_front_ts_reused = trajWaterfall.frontTsReused;
        this.projectionDiagnostics.clock_front_ts_nonmonotonic = trajWaterfall.frontTsNonMonotonic;
        this.projectionDiagnostics.clock_front_id_reused = trajWaterfall.frontIdReused;
        this.projectionDiagnostics.clock_front_negative_delta = trajWaterfall.frontNegativeDelta;
        this.projectionDiagnostics.clock_front_jump = trajWaterfall.frontClockJump;
        this.projectionDiagnostics.clock_top_ts_reused = trajWaterfall.topTsReused;
        this.projectionDiagnostics.clock_top_ts_nonmonotonic = trajWaterfall.topTsNonMonotonic;
        this.projectionDiagnostics.clock_top_id_reused = trajWaterfall.topIdReused;
        this.projectionDiagnostics.clock_top_negative_delta = trajWaterfall.topNegativeDelta;
        this.projectionDiagnostics.clock_top_jump = trajWaterfall.topClockJump;
        this.projectionDiagnostics.main_nearfield_blend = this.projectionNearFieldBlendEnabled ? 'on' : 'off';
        this.projectionDiagnostics.main_nearfield_y_offset_m = Number(this.projectionNearFieldGroundYOffsetMeters);
        this.projectionDiagnostics.main_nearfield_blend_distance_m = Number(this.projectionNearFieldBlendDistanceMeters);
        const rightFidDiag = this.getRightLaneFiducialDiagnostics();
        this.projectionDiagnostics.right_fiducial_err_5m = rightFidDiag.err5m;
        this.projectionDiagnostics.right_fiducial_err_10m = rightFidDiag.err10m;
        this.projectionDiagnostics.right_fiducial_err_15m = rightFidDiag.err15m;
        this.projectionDiagnostics.right_fiducial_err_mean = rightFidDiag.meanErr;
        this.projectionDiagnostics.right_fiducial_err_max = rightFidDiag.maxErr;
        this.projectionDiagnostics.right_fiducial_source = rightFidDiag.source;
        if (document.getElementById('toggle-right-lane-fiducials')?.checked) {
            this.drawRightLaneFiducialsOverlay(rightFidDiag);
        }
        this.drawMainDistanceScale();
        
        // Draw reference point
        if (document.getElementById('toggle-reference').checked) {
            if (this.currentFrameData.trajectory && this.currentFrameData.trajectory.reference_point) {
                // NEW: Pass actual 8m position so red dot aligns with black line
                this.overlayRenderer.drawReferencePoint(
                    this.currentFrameData.trajectory.reference_point,
                    '#ff0000',
                    8,
                    y8mActual  // Use actual 8m position from Unity
                );
                if (this.currentFrameData.trajectory.reference_point_raw) {
                    this.overlayRenderer.drawReferencePoint(
                        this.currentFrameData.trajectory.reference_point_raw,
                        '#ffa500',
                        6,
                        y8mActual
                    );
                }
            }
        }

        this.updateTopdownOverlay();
        this.updateProjectionData();
    }

    async updateDebugOverlays() {
        const canvas = document.getElementById('debug-overlay-canvas');
        if (!canvas) {
            return;
        }
        
        const ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        
        if (!this.currentFrameData) {
            console.warn('No current frame data available');
            return;
        }
        
        const frameId = this.dataLoader.formatFrameId(this.currentFrameIndex);
        
        // Load and display debug images based on toggles
        const types = [
            { id: 'toggle-combined', name: 'combined' },
            { id: 'toggle-edges', name: 'edges' },
            { id: 'toggle-yellow-mask', name: 'yellow_mask' },
            { id: 'toggle-histogram', name: 'histogram', prefix: 'line_histogram_' }
        ];
        
        // Collect all checked types
        const checkedTypes = types.filter(type => {
            const elem = document.getElementById(type.id);
            return elem && elem.checked;
        });
        
        if (checkedTypes.length === 0) return; // Nothing to show
        
        // Check if we have on-demand generated debug images
        const cacheKey = `${this.currentRecording}_${this.currentFrameIndex}`;
        const hasGenerated = this.generatedDebugCache && this.generatedDebugCache[cacheKey];
        
        // Load all images first, then composite them
        const images = [];
        const missingImages = [];
        for (const type of checkedTypes) {
            try {
                let imageUrl = null;
                
                // First try on-demand generated images
                if (hasGenerated && type.name !== 'histogram') {
                    const generated = this.generatedDebugCache[cacheKey];
                    if (generated[type.name]) {
                        imageUrl = generated[type.name];
                    }
                }
                
                // Fallback to saved debug images
                if (!imageUrl) {
                    imageUrl = await this.dataLoader.loadDebugImage(this.currentFrameIndex, type.name);
                }
                
                if (imageUrl) {
                    const img = new Image();
                    await new Promise((resolve, reject) => {
                        img.onload = resolve;
                        img.onerror = () => {
                            console.warn(`Debug image ${type.name} failed to load for frame ${this.currentFrameIndex}`);
                            missingImages.push(type.name);
                            resolve(); // Don't reject, just continue
                        };
                        img.src = imageUrl;
                    });
                    if (img.complete && img.naturalWidth > 0) {
                        images.push({img, type: type.name});
                    }
                } else {
                    missingImages.push(type.name);
                }
            } catch (error) {
                console.error(`Error loading debug image ${type.name}:`, error);
                missingImages.push(type.name);
            }
        }
        
        // Show message if images are missing (only if not using generated images)
        if (missingImages.length > 0 && checkedTypes.length > 0 && !hasGenerated) {
            const nearestFrame = Math.floor(this.currentFrameIndex / 30) * 30;
            console.info(`Debug images not available for frame ${this.currentFrameIndex}. ` +
                        `Debug images are saved every 30 frames. Nearest frame with debug images: ${nearestFrame}. ` +
                        `Click "Generate Debug Overlays" to create them on-demand.`);
        }
        
        // Composite all images (draw them on top of each other)
        // If only one image, draw it directly; otherwise blend them
        if (images.length === 1) {
            ctx.globalAlpha = 1.0;
            ctx.drawImage(images[0].img, 0, 0, canvas.width, canvas.height);
        } else if (images.length > 1) {
            // Draw first image at full opacity
            ctx.globalAlpha = 1.0;
            ctx.drawImage(images[0].img, 0, 0, canvas.width, canvas.height);
            // Draw remaining images with reduced opacity for blending
            ctx.globalAlpha = 0.5;
            for (let i = 1; i < images.length; i++) {
                ctx.drawImage(images[i].img, 0, 0, canvas.width, canvas.height);
            }
            ctx.globalAlpha = 1.0; // Reset
        } else {
            console.warn('No debug images to display');
        }
    }

    filterFitPointsToRoadRegion(points, minRowRatio = 0.45, maxRowRatio = 0.85) {
        if (!Array.isArray(points) || points.length === 0) {
            return [];
        }
        const minY = this.overlayRenderer.imageHeight * minRowRatio;
        const maxY = this.overlayRenderer.imageHeight * maxRowRatio;
        return points.filter((pt) =>
            Array.isArray(pt) &&
            pt.length >= 2 &&
            Number.isFinite(pt[0]) &&
            Number.isFinite(pt[1]) &&
            pt[1] >= minY &&
            pt[1] <= maxY
        );
    }

    switchTab(tabName) {
        // Update tab buttons
        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.classList.remove('active');
            if (btn.dataset.tab === tabName) {
                btn.classList.add('active');
            }
        });
        
        // Update tab panes
        document.querySelectorAll('.tab-pane').forEach(pane => {
            pane.classList.remove('active');
        });
        // Handle "all-data" tab name mapping
        const tabId = tabName === 'all-data' ? 'all-data-tab' : `${tabName}-tab`;
        const targetPane = document.getElementById(tabId);
        if (targetPane) {
            targetPane.classList.add('active');
        }
        
        // Load data for tabs that need it when switched to
        if (this.currentRecording) {
            if (tabName === 'summary') {
                this.loadSummary();
            } else if (tabName === 'compare') {
                this.loadCompare();
            } else if (tabName === 'gates') {
                this.loadGates();
            } else if (tabName === 'issues') {
                this.loadIssues();
            } else if (tabName === 'diagnostics') {
                this.loadDiagnostics();
            } else if (tabName === 'cadence') {
                this.loadCadenceBreakdown();
            } else if (tabName === 'layers') {
                this.loadLayers();
            } else if (tabName === 'triage') {
                this.loadTriage();
            } else if (tabName === 'chain') {
                this.loadStaleEvents();
                this.loadTrajectoryDegradationEvents();
                this.loadOscillationAttribution();
                this.loadGradeLateral();
            } else if (tabName === 'mpc-pipeline') {
                this.loadMpcPipeline();
            }
        } else if (tabName === 'gates') {
            this.loadGates();
        }
    }

    async jumpToFrame(frameIndex) {
        // Alias for goToFrame - used by click handlers in HTML
        await this.goToFrame(frameIndex);
    }

    prevFrame() {
        if (this.currentFrameIndex > 0) {
            this.goToFrame(this.currentFrameIndex - 1);
        }
    }

    nextFrame() {
        if (this.currentFrameIndex < this.frameCount - 1) {
            this.goToFrame(this.currentFrameIndex + 1);
        }
    }

    togglePlay() {
        if (this.isPlaying) {
            this.stopPlayback();
        } else {
            this.startPlayback();
        }
    }

    startPlayback() {
        this.isPlaying = true;
        document.getElementById('play-pause-btn').textContent = '⏸ Pause';
        const interval = 1000 / (30 * this.playSpeed); // 30 FPS base
        this.playInterval = setInterval(() => {
            if (this.currentFrameIndex < this.frameCount - 1) {
                this.nextFrame();
            } else {
                this.stopPlayback();
            }
        }, interval);
    }

    stopPlayback() {
        this.isPlaying = false;
        document.getElementById('play-pause-btn').textContent = '▶ Play';
        if (this.playInterval) {
            clearInterval(this.playInterval);
            this.playInterval = null;
        }
    }

    exportFrame() {
        // Create a composite canvas with all overlays
        const composite = document.createElement('canvas');
        composite.width = 640;
        composite.height = 480;
        const ctx = composite.getContext('2d');
        
        // Draw camera frame
        const cameraCanvas = document.getElementById('camera-canvas');
        ctx.drawImage(cameraCanvas, 0, 0);
        
        // Draw overlays
        const overlayCanvas = document.getElementById('overlay-canvas');
        ctx.drawImage(overlayCanvas, 0, 0);
        
        // Draw debug overlays
        const debugCanvas = document.getElementById('debug-overlay-canvas');
        ctx.globalAlpha = parseFloat(document.getElementById('debug-overlay-canvas').style.opacity || 0.5);
        ctx.drawImage(debugCanvas, 0, 0);
        ctx.globalAlpha = 1.0;
        
        // Download
        composite.toBlob((blob) => {
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `frame_${String(this.currentFrameIndex).padStart(6, '0')}.png`;
            a.click();
            URL.revokeObjectURL(url);
        });
    }

    async exportVideo() {
        alert('Video export not yet implemented. This would require server-side processing with FFmpeg.');
        // TODO: Implement video export using MediaRecorder API or server-side FFmpeg
    }
    
    async analyzePolynomialFitting() {
        if (!this.currentRecording || this.currentFrameIndex === undefined) {
            alert('Please load a recording and select a frame first.');
            return;
        }
        
        const btn = document.getElementById('polynomial-inspector-btn');
        const resultsDiv = document.getElementById('polynomial-inspector-results');
        const contentDiv = document.getElementById('polynomial-inspector-content');
        
        // Show loading state
        btn.disabled = true;
        btn.textContent = 'Analyzing...';
        resultsDiv.style.display = 'block';
        contentDiv.innerHTML = '<div style="color: #888;">Loading analysis...</div>';
        
        try {
            const response = await fetch(
                `/api/recording/${this.currentRecording}/frame/${this.currentFrameIndex}/polynomial-analysis`
            );
            
            if (!response.ok) {
                throw new Error(`HTTP ${response.status}: ${await response.text()}`);
            }
            
            const analysis = await response.json();
            
            // Format and display results
            let html = '<div style="line-height: 1.6;">';
            
            html += `<h4 style="margin-top: 0; color: #4a90e2;">Frame ${analysis.frame_index} Analysis</h4>`;
            
            // Show comparison: Recorded vs Re-run
            if (analysis.recorded) {
                html += `<div style="margin-bottom: 1rem; padding: 0.75rem; background: #2a2a2a; border-radius: 4px; border-left: 3px solid #4a90e2;">`;
                html += `<strong style="color: #4a90e2;">📼 RECORDED (Original Run):</strong><br/>`;
                html += `<span style="font-size: 0.9rem;">Lanes Detected: <strong>${analysis.recorded.num_lanes_detected || 0}</strong></span>`;
                if (analysis.recorded.using_stale_data) {
                    html += ` | <span style="color: #ff6b6b;">⚠️ Using Stale Data</span>`;
                    if (analysis.recorded.stale_data_reason) {
                        html += ` (${analysis.recorded.stale_data_reason})`;
                    }
                }
                html += `</div>`;
            }

            html += `<div style="margin-bottom: 1rem; padding: 0.75rem; background: #2a2a2a; border-radius: 4px; border-left: 3px solid #ffa500;">`;
            html += `<strong style="color: #ffa500;">🔄 RE-RUN (Current Code):</strong><br/>`;
            html += `<span style="font-size: 0.9rem;">Lanes Detected: <strong>${analysis.num_lanes_detected || 0}</strong></span>`;
            if (analysis.recorded && analysis.recorded.num_lanes_detected !== analysis.num_lanes_detected) {
                html += ` <span style="color: #ff6b6b;">(Different from recorded!)</span>`;
            }
            html += `</div>`;
            
            if (analysis.debug_info) {
                const di = analysis.debug_info;
                html += `<p><strong>Line Segments:</strong> ${di.num_lines_detected || 0} total `;
                html += `(${di.left_lines_count || 0} left, ${di.right_lines_count || 0} right)</p>`;
                
                // Show polynomial evaluations
                for (const lane of ['left', 'right']) {
                    const laneIdx = lane === 'left' ? 0 : 1;
                    const coeffs = analysis.lane_coefficients[laneIdx];
                    
                    if (coeffs) {
                        html += `<div style="margin-top: 1rem; padding: 0.75rem; background: #1a1a1a; border-radius: 4px;">`;
                        html += `<strong style="color: #4a90e2;">${lane.toUpperCase()} LANE</strong>`;
                        html += `<div style="margin-top: 0.5rem; font-family: monospace; font-size: 0.85rem;">`;
                        html += `Coefficients: a=${coeffs[0].toFixed(6)}, b=${coeffs[1].toFixed(6)}, c=${coeffs[2].toFixed(6)}`;
                        html += `</div>`;
                        
                        // Point information
                        if (di[`${lane}_points_count`]) {
                            html += `<div style="margin-top: 0.5rem; font-size: 0.9rem;">`;
                            html += `Points used: ${di[`${lane}_points_count`]}`;
                            if (di[`${lane}_y_range`]) {
                                const yRange = di[`${lane}_y_range`];
                                const imageHeight = 480; // Assuming standard height
                                const extrapolation = imageHeight - yRange[1];
                                html += ` | Y range: [${yRange[0].toFixed(0)}, ${yRange[1].toFixed(0)}]px`;
                                if (extrapolation > 0) {
                                    const color = extrapolation > 100 ? '#ff6b6b' : '#ffa500';
                                    html += ` | <span style="color: ${color};">Extrapolation: ${extrapolation.toFixed(0)}px</span>`;
                                }
                            }
                            html += `</div>`;
                        }
                        
                        // Polynomial evaluation
                        if (di[`${lane}_polynomial_evaluation`]) {
                            html += `<div style="margin-top: 0.5rem; font-size: 0.85rem;">`;
                            html += `<strong>Polynomial Evaluation:</strong><br/>`;
                            di[`${lane}_polynomial_evaluation`].forEach(evaluation => {
                                const status = evaluation.in_bounds ? '✅' : '❌';
                                html += `  y=${evaluation.y.toString().padStart(3)}px: x=${evaluation.x.toFixed(1)}px ${status}<br/>`;
                            });
                            html += `</div>`;
                        }
                        
                        html += `</div>`;
                    }
                }
                
                // Validation failures - only show if there are actual failures
                const hasFailures = di.validation_failures && Object.keys(di.validation_failures).length > 0;
                const failureCount = hasFailures ? Object.values(di.validation_failures).reduce((sum, failures) => sum + failures.length, 0) : 0;
                
                if (failureCount > 0) {
                    html += `<div style="margin-top: 1rem; padding: 0.75rem; background: #3a1a1a; border-radius: 4px; color: #ff6b6b;">`;
                    html += `<strong>⚠️ Validation Failures (Why Re-run Rejected):</strong><br/>`;
                    for (const [lane, failures] of Object.entries(di.validation_failures)) {
                        if (failures.length > 0) {
                            html += `<strong>${lane}:</strong> ${failures.join(', ')}<br/>`;
                        }
                    }
                    html += `<div style="margin-top: 0.5rem; font-size: 0.85rem; color: #aaa;">`;
                    html += `💡 <em>These detections were rejected by current validation rules. `;
                    html += `The original recording may have used these (with stale data flag) or had different validation.</em></div>`;
                    html += `</div>`;
                } else {
                    // Show success message when no failures
                    html += `<div style="margin-top: 1rem; padding: 0.75rem; background: #1a3a1a; border-radius: 4px; color: #4caf50;">`;
                    html += `<strong>✅ Validation Passed:</strong><br/>`;
                    html += `<span style="font-size: 0.9rem;">All detections passed validation rules. `;
                    html += `Both lanes were accepted by current code (same as recorded).</span>`;
                    html += `</div>`;
                }
            }
            
            // Show recorded coefficients if available and different
            if (analysis.recorded && analysis.recorded.lane_coefficients) {
                html += `<div style="margin-top: 1rem; padding: 0.75rem; background: #1a2a1a; border-radius: 4px; border-left: 3px solid #4a90e2;">`;
                html += `<strong style="color: #4a90e2;">📼 Recorded Coefficients:</strong><br/>`;
                for (let i = 0; i < 2; i++) {
                    const laneName = i === 0 ? 'left' : 'right';
                    const recordedCoeffs = analysis.recorded.lane_coefficients[i];
                    if (recordedCoeffs) {
                        html += `<div style="margin-top: 0.5rem; font-family: monospace; font-size: 0.85rem;">`;
                        html += `<strong>${laneName.toUpperCase()}:</strong> a=${recordedCoeffs[0].toFixed(6)}, b=${recordedCoeffs[1].toFixed(6)}, c=${recordedCoeffs[2].toFixed(6)}`;
                        html += `</div>`;
                    }
                }
                html += `</div>`;
            }
            
            // NEW: Full System Validation (what av_stack.py would do)
            if (analysis.full_system_validation) {
                const fsv = analysis.full_system_validation;
                const borderColor = fsv.would_reject ? '#ff6b6b' : '#4caf50';
                const bgColor = fsv.would_reject ? '#3a1a1a' : '#1a3a1a';
                const textColor = fsv.would_reject ? '#ff6b6b' : '#4caf50';
                
                html += `<div style="margin-top: 1.5rem; padding: 0.75rem; background: ${bgColor}; border-radius: 4px; border-left: 3px solid ${borderColor};">`;
                html += `<strong style="color: ${textColor}; font-size: 1.1rem;">${fsv.would_reject ? '❌' : '✅'} FULL SYSTEM VALIDATION (av_stack.py):</strong><br/>`;
                html += `<span style="font-size: 0.9rem;">${fsv.would_reject ? 'Would REJECT' : 'Would ACCEPT'} these detections</span><br/><br/>`;
                
                // Polynomial x-value validation
                if (fsv.polynomial_x_validation) {
                    html += `<strong style="color: #ffa500;">1. Polynomial X-Value Validation:</strong><br/>`;
                    for (const [lane, validation] of Object.entries(fsv.polynomial_x_validation)) {
                        const status = validation.passed ? '✅' : '❌';
                        const color = validation.passed ? '#4caf50' : '#ff6b6b';
                        html += `<span style="color: ${color};">  ${status} ${lane.toUpperCase()} lane: `;
                        if (validation.passed) {
                            html += `Passed (all x-values within reasonable range)</span><br/>`;
                        } else {
                            html += `FAILED - Extreme x-values detected:</span><br/>`;
                            validation.extreme_positions.forEach(pos => {
                                html += `<span style="margin-left: 1rem; font-size: 0.85rem; color: #ff6b6b;">`;
                                html += `  • y=${pos.y}px: ${pos.reason}</span><br/>`;
                            });
                        }
                    }
                    html += `<br/>`;
                }
                
                // Lane width validation
                if (fsv.lane_width_validation) {
                    const widthVal = fsv.lane_width_validation;
                    html += `<strong style="color: #ffa500;">2. Lane Width Validation:</strong><br/>`;
                    if (widthVal.passed !== null) {
                        const status = widthVal.passed ? '✅' : '❌';
                        const color = widthVal.passed ? '#4caf50' : '#ff6b6b';
                        html += `<span style="color: ${color};">  ${status} Width: ${widthVal.width_meters.toFixed(3)}m `;
                        if (widthVal.passed) {
                            html += `(within range [${widthVal.expected_range[0]}, ${widthVal.expected_range[1]}]m)</span><br/>`;
                        } else {
                            html += `(OUTSIDE range [${widthVal.expected_range[0]}, ${widthVal.expected_range[1]}]m)</span><br/>`;
                        }
                        html += `<span style="margin-left: 1rem; font-size: 0.85rem; color: #aaa;">`;
                        html += `Left: ${widthVal.left_x_vehicle.toFixed(3)}m, Right: ${widthVal.right_x_vehicle.toFixed(3)}m</span><br/>`;
                    } else {
                        html += `<span style="color: #ffa500;">  ⚠️ Could not validate (error: ${widthVal.error})</span><br/>`;
                    }
                }
                
                // Rejection reasons and recommendations
                if (fsv.would_reject && fsv.rejection_reasons.length > 0) {
                    html += `<br/><strong style="color: #ff6b6b;">Rejection Reasons:</strong><br/>`;
                    fsv.rejection_reasons.forEach(reason => {
                        html += `<span style="color: #ff6b6b;">  • ${reason}</span><br/>`;
                    });
                    html += `<br/><strong style="color: #ffa500;">💡 Recommendations:</strong><br/>`;
                    if (fsv.rejection_reasons.includes('left_extreme_coefficients') || 
                        fsv.rejection_reasons.includes('right_extreme_coefficients')) {
                        html += `<span style="font-size: 0.9rem;">  • Polynomial produces extreme x-values → Improve point detection/fitting</span><br/>`;
                        html += `<span style="font-size: 0.9rem;">  • Points may be too sparse or from upcoming curves</span><br/>`;
                        html += `<span style="font-size: 0.9rem;">  • Consider stricter curve filtering or better polynomial constraints</span><br/>`;
                    }
                    if (fsv.rejection_reasons.includes('invalid_width')) {
                        html += `<span style="font-size: 0.9rem;">  • Lane width invalid → Check coordinate conversion or detection accuracy</span><br/>`;
                    }
                } else if (!fsv.would_reject) {
                    html += `<br/><span style="color: #4caf50;">✅ All validations passed - detections would be accepted by full system</span>`;
                }
                
                html += `</div>`;
            }
            
            html += '</div>';
            contentDiv.innerHTML = html;
            
        } catch (error) {
            contentDiv.innerHTML = `<div style="color: #ff6b6b;">Error: ${error.message}</div>`;
        } finally {
            btn.disabled = false;
            btn.textContent = 'Analyze Current Frame';
        }
    }
    
    async generateDebugOverlays() {
        if (!this.currentRecording || this.currentFrameIndex === undefined) {
            alert('Please load a recording and select a frame first.');
            return;
        }
        
        const btn = document.getElementById('generate-debug-btn');
        if (!btn) {
            console.error('Generate debug button not found');
            return;
        }
        
        btn.disabled = true;
        btn.textContent = 'Generating...';
        
        try {
            const response = await fetch(
                `/api/recording/${this.currentRecording}/frame/${this.currentFrameIndex}/generate-debug`
            );
            
            if (!response.ok) {
                const errorText = await response.text();
                throw new Error(`HTTP ${response.status}: ${errorText}`);
            }
            
            const data = await response.json();
            
            // Store generated debug images in cache
            if (!this.generatedDebugCache) {
                this.generatedDebugCache = {};
            }
            
            // Store fit_points in cache if available
            if (data.fit_points_left || data.fit_points_right) {
                if (!this.generatedFitPointsCache) {
                    this.generatedFitPointsCache = {};
                }
                this.generatedFitPointsCache[this.currentFrameIndex] = {
                    left: data.fit_points_left || null,
                    right: data.fit_points_right || null
                };
            }
            
            // Update overlays to show new fit points if checkbox is checked
            const fitPointsToggle = document.getElementById('toggle-fit-points');
            if (fitPointsToggle && fitPointsToggle.checked) {
                this.updateOverlays();
            }
            const cacheKey = `${this.currentRecording}_${this.currentFrameIndex}`;
            this.generatedDebugCache[cacheKey] = {
                edges: data.edges,
                yellow_mask: data.yellow_mask,
                combined: data.combined
            };
            
            // Store fit_points in cache if available
            if (data.fit_points_left || data.fit_points_right) {
                if (!this.generatedFitPointsCache) {
                    this.generatedFitPointsCache = {};
                }
                this.generatedFitPointsCache[this.currentFrameIndex] = {
                    left: data.fit_points_left || null,
                    right: data.fit_points_right || null
                };
            }
            
            // Auto-check the checkboxes
            const edgesToggle = document.getElementById('toggle-edges');
            const yellowToggle = document.getElementById('toggle-yellow-mask');
            const combinedToggle = document.getElementById('toggle-combined');
            if (edgesToggle) edgesToggle.checked = true;
            if (yellowToggle) yellowToggle.checked = true;
            if (combinedToggle) combinedToggle.checked = true;
            
            // Update debug overlays display
            await this.updateDebugOverlays();
            
            // Update overlays to show fit points if checkbox is checked
            if (fitPointsToggle && fitPointsToggle.checked) {
                this.updateOverlays();
            }
            
            // Show success message
            btn.textContent = '✅ Generated!';
            setTimeout(() => {
                btn.textContent = 'Generate Debug Overlays (Current Frame)';
            }, 2000);
            
        } catch (error) {
            console.error('Error generating debug overlays:', error);
            alert(`Error generating debug overlays: ${error.message}`);
            btn.textContent = 'Generate Debug Overlays (Current Frame)';
        } finally {
            btn.disabled = false;
        }
    }

    async loadSignalsList() {
        try {
            const signals = await this.dataLoader.loadSignals();
            this.availableSignals = signals;
            this.renderSignalList();
            this.populateXAxisOptions();
            this.populateCurvatureOptions();
            this.renderSavedViews();
            this.applyLastChartView();
        } catch (error) {
            console.error('Error loading signals:', error);
        }
    }

    populateXAxisOptions() {
        const select = document.getElementById('chart-x-axis');
        if (!select) return;
        const signalNames = this.availableSignals.map(s => s.name);
        select.innerHTML = '';
        for (const name of signalNames) {
            const option = document.createElement('option');
            option.value = name;
            option.textContent = name;
            select.appendChild(option);
        }
        if (!signalNames.includes(this.chartXAxisKey)) {
            const defaultKey = (signalNames.includes('derived/scoring_time_s') ? 'derived/scoring_time_s' : null)
                || signalNames.find(name => name.includes('timestamps')) || signalNames[0] || '';
            this.chartXAxisKey = defaultKey;
        }
        if (this.chartXAxisKey) {
            select.value = this.chartXAxisKey;
        }
    }

    populateCurvatureOptions() {
        const select = document.getElementById('chart-curvature-signal');
        if (!select) return;
        const signalNames = this.availableSignals.map(s => s.name);
        select.innerHTML = '';
        const autoOption = document.createElement('option');
        autoOption.value = '';
        autoOption.textContent = 'Auto (curvature)';
        select.appendChild(autoOption);
        for (const name of signalNames) {
            const option = document.createElement('option');
            option.value = name;
            option.textContent = name;
            select.appendChild(option);
        }
    }

    renderSignalList() {
        const container = document.getElementById('chart-signal-list');
        if (!container) return;
        const query = (document.getElementById('chart-signal-search')?.value || '').toLowerCase();
        const signals = this.availableSignals
            .map(s => s.name)
            .filter(name => !name.includes('timestamps'));
        container.innerHTML = '';
        for (const name of signals) {
            if (query && !name.toLowerCase().includes(query)) continue;
            const item = document.createElement('label');
            item.className = 'chart-signal-item';
            const checkbox = document.createElement('input');
            checkbox.type = 'checkbox';
            checkbox.value = name;
            item.appendChild(checkbox);
            const text = document.createElement('span');
            text.textContent = name;
            item.appendChild(text);
            container.appendChild(item);
        }
    }

    getSelectedSignals() {
        const container = document.getElementById('chart-signal-list');
        if (!container) return [];
        const selected = [];
        container.querySelectorAll('input[type="checkbox"]').forEach(cb => {
            if (cb.checked) {
                selected.push(cb.value);
            }
        });
        return selected;
    }

    async plotSelectedSignals() {
        const signals = this.getSelectedSignals();
        const xAxisKey = document.getElementById('chart-x-axis')?.value || '';
        if (!signals.length) {
            alert('Select at least one signal to plot.');
            return;
        }
        try {
            const data = await this.dataLoader.loadTimeSeries(signals, xAxisKey);
            const expectedLen = data.time?.length || data.signals[signals[0]].length;
            await Promise.all([
                this.loadCurvatureSeries(xAxisKey, expectedLen),
                this.loadRegimeSeries(xAxisKey, expectedLen),
            ]);
            this.renderChart(data);
        } catch (error) {
            console.error('Error plotting signals:', error);
            alert(`Failed to plot signals: ${error.message}`);
        }
    }

    renderChart(data) {
        const ctx = document.getElementById('chart-canvas');
        if (!ctx) return;
        const labels = data.time || data.signals[Object.keys(data.signals)[0]].map((_, i) => i);
        const usesTime = !!data.time;
        this.chartTimeSeries = data.time || null;
        this.chartUsesTime = usesTime;
        this.chartSeriesData = data.signals || {};
        this.chartSeriesNames = Object.keys(this.chartSeriesData);
        if (labels.length) {
            this.chartXMin = labels[0];
            this.chartXMax = labels[labels.length - 1];
        } else {
            this.chartXMin = null;
            this.chartXMax = null;
        }
        const palette = [
            '#4a90e2', '#e94f37', '#8bc34a', '#f4b400',
            '#9c27b0', '#00bcd4', '#ff9800', '#cddc39',
        ];
        const datasets = Object.entries(data.signals).map(([name, values], idx) => {
            const seriesData = usesTime
                ? values.map((value, i) => ({ x: data.time[i], y: value }))
                : values;
            return {
                label: name,
                data: seriesData,
                borderColor: palette[idx % palette.length],
                borderWidth: 2,
                pointRadius: 0,
                fill: false,
                tension: 0.2,
            };
        });

        if (this.chart) {
            const xType = this.chart.options.scales?.x?.type || 'category';
            if ((usesTime && xType !== 'linear') || (!usesTime && xType !== 'category')) {
                this.chart.destroy();
                this.chart = null;
            } else {
                this.chart.data.labels = labels;
                this.chart.data.datasets = datasets;
                this.chart.options.scales.x.min = this.chartXMin;
                this.chart.options.scales.x.max = this.chartXMax;
                this.chart.update();
                this.updateQuickChartValuesTable();
                return;
            }
        }
        const cursorPlugin = {
            id: 'frameCursor',
            afterDraw: (chart) => {
                if (this.chartCursorValue === null && this.chartCursorIndex === null) {
                    return;
                }
                const xScale = chart.scales.x;
                const value = this.chartUsesTime ? this.chartCursorValue : this.chartCursorIndex;
                if (value === null || value === undefined) {
                    return;
                }
                const x = xScale.getPixelForValue(value);
                if (!Number.isFinite(x)) {
                    return;
                }
                const ctx2 = chart.ctx;
                ctx2.save();
                ctx2.strokeStyle = '#ffffff';
                ctx2.lineWidth = 1;
                ctx2.beginPath();
                ctx2.moveTo(x, chart.chartArea.top);
                ctx2.lineTo(x, chart.chartArea.bottom);
                ctx2.stroke();
                ctx2.restore();
            },
        };
        const curveShadePlugin = {
            id: 'curveShade',
            beforeDatasetsDraw: (chart) => {
                if (!this.chartCurvatureSeries || !this.isCurveShadingEnabled()) {
                    return;
                }
                const xScale = chart.scales.x;
                const ctx2 = chart.ctx;
                const light = this.getCurveThresholdLight();
                const dark = this.getCurveThresholdDark();
                const timeSeries = this.chartTimeSeries;
                const series = this.chartCurvatureSeries;
                const isTime = this.chartUsesTime;

                let current = null;
                const ranges = [];
                for (let i = 0; i < series.length; i++) {
                    const value = Math.abs(series[i]);
                    let level = 0;
                    if (value >= dark) {
                        level = 2;
                    } else if (value >= light) {
                        level = 1;
                    }
                    const xVal = isTime && timeSeries ? timeSeries[i] : i;
                    if (level === 0) {
                        if (current) {
                            current.end = xVal;
                            ranges.push(current);
                            current = null;
                        }
                        continue;
                    }
                    if (!current || current.level !== level) {
                        if (current) {
                            current.end = xVal;
                            ranges.push(current);
                        }
                        current = { start: xVal, end: xVal, level };
                    } else {
                        current.end = xVal;
                    }
                }
                if (current) {
                    ranges.push(current);
                }

                ctx2.save();
                for (const range of ranges) {
                    const color = range.level === 2 ? 'rgba(255,255,255,0.12)' : 'rgba(255,255,255,0.06)';
                    const xStart = xScale.getPixelForValue(range.start);
                    const xEnd = xScale.getPixelForValue(range.end);
                    ctx2.fillStyle = color;
                    ctx2.fillRect(xStart, chart.chartArea.top, xEnd - xStart, chart.chartArea.bottom - chart.chartArea.top);
                }
                ctx2.restore();
            },
        };
        const regimeShadePlugin = {
            id: 'regimeShade',
            beforeDatasetsDraw: (chart) => {
                if (!this.chartRegimeData || !this.isRegimeShadingEnabled()) {
                    return;
                }
                const xScale = chart.scales.x;
                const ctx2 = chart.ctx;
                const timeSeries = this.chartTimeSeries;
                const series = this.chartRegimeData;
                const isTime = this.chartUsesTime;

                const colors = {
                    '-1': 'rgba(76,175,80,0.12)',  // Stanley — faint green (precise)
                    0:    'rgba(74,144,226,0.08)', // PP — faint blue
                    1:    'rgba(156,39,176,0.08)', // LMPC — faint purple
                    2:    'rgba(255,152,0,0.08)',  // NMPC — faint orange
                };

                let current = null;
                const ranges = [];
                for (let i = 0; i < series.length; i++) {
                    const level = Math.round(series[i]);
                    const xVal = isTime && timeSeries ? timeSeries[i] : i;
                    if (!current || current.level !== level) {
                        if (current) {
                            current.end = xVal;
                            ranges.push(current);
                        }
                        current = { start: xVal, end: xVal, level };
                    } else {
                        current.end = xVal;
                    }
                }
                if (current) ranges.push(current);

                ctx2.save();
                for (const range of ranges) {
                    const color = colors[range.level];
                    if (!color) continue;
                    const xStart = xScale.getPixelForValue(range.start);
                    const xEnd = xScale.getPixelForValue(range.end);
                    ctx2.fillStyle = color;
                    ctx2.fillRect(xStart, chart.chartArea.top, xEnd - xStart, chart.chartArea.bottom - chart.chartArea.top);
                }
                ctx2.restore();
            },
        };
        this.chart = new Chart(ctx, {
            type: 'line',
            data: { labels, datasets },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: '#e0e0e0' } },
                },
                scales: {
                    x: {
                        type: usesTime ? 'linear' : 'category',
                        ticks: { color: '#cfcfcf' },
                        grid: { color: '#333' },
                    },
                    y: { ticks: { color: '#cfcfcf' }, grid: { color: '#333' } },
                },
            },
            plugins: [curveShadePlugin, regimeShadePlugin, cursorPlugin],
        });
        this.updateChartCursor();
        this.updateQuickChartValuesTable();
    }

    async loadCurvatureSeries(xAxisKey, expectedLength) {
        this.chartCurvatureSeries = null;
        if (!this.isCurveShadingEnabled()) {
            return;
        }
        const curvatureKey = this.getCurvatureSignalKey();
        if (!curvatureKey) {
            return;
        }
        try {
            const data = await this.dataLoader.loadTimeSeries([curvatureKey], xAxisKey);
            const series = data.signals[curvatureKey] || [];
            this.chartCurvatureSeries = series.slice(0, expectedLength);
        } catch (error) {
            console.warn('Failed to load curvature series:', error);
        }
    }

    isCurveShadingEnabled() {
        return !!document.getElementById('chart-shade-curves')?.checked;
    }

    async loadRegimeSeries(xAxisKey, expectedLength) {
        this.chartRegimeData = null;
        if (!this.isRegimeShadingEnabled()) {
            return;
        }
        try {
            const data = await this.dataLoader.loadTimeSeries(['control/regime'], xAxisKey);
            const series = data.signals['control/regime'] || [];
            this.chartRegimeData = series.slice(0, expectedLength);
        } catch (error) {
            // Silently ignore — PP-only recordings have no regime field
        }
    }

    isRegimeShadingEnabled() {
        return !!document.getElementById('chart-shade-regime')?.checked;
    }

    getCurvatureSignalKey() {
        const select = document.getElementById('chart-curvature-signal');
        const chosen = select?.value || '';
        if (chosen) {
            return chosen;
        }
        const candidates = [
            'ground_truth/path_curvature',
            'vehicle/ground_truth_path_curvature',
            'control/path_curvature_input',
            'trajectory/curvature',
        ];
        return candidates.find(name => this.availableSignals.find(s => s.name === name));
    }

    getCurveThresholdLight() {
        const value = parseFloat(document.getElementById('chart-curve-threshold-light')?.value);
        return Number.isFinite(value) ? value : 0.01;
    }

    getCurveThresholdDark() {
        const value = parseFloat(document.getElementById('chart-curve-threshold-dark')?.value);
        return Number.isFinite(value) ? value : 0.02;
    }

    updateChartCursor() {
        if (!this.chart) return;
        if (this.chartUsesTime && this.chartTimeSeries) {
            const idx = Math.min(this.currentFrameIndex, this.chartTimeSeries.length - 1);
            this.chartCursorIndex = idx;
            this.chartCursorValue = this.chartTimeSeries[idx];
        } else {
            this.chartCursorIndex = this.currentFrameIndex;
            this.chartCursorValue = null;
        }
        this.chart.update('none');
        this.updateQuickChartValuesTable();
    }

    clearChart() {
        if (this.chart) {
            this.chart.destroy();
            this.chart = null;
        }
        this.chartSeriesData = null;
        this.chartSeriesNames = [];
        this.chartXMin = null;
        this.chartXMax = null;
        this.updateQuickChartValuesTable();
    }

    loadChartViews() {
        try {
            const raw = localStorage.getItem('av_debug_chart_views');
            const defaults = this.getDefaultChartViews();
            if (raw) {
                const saved = JSON.parse(raw);
                const merged = [...saved];
                for (const view of defaults) {
                    if (!merged.some(existing => existing.name === view.name)) {
                        merged.push(view);
                    }
                }
                return merged;
            }
            return defaults;
        } catch (error) {
            return this.getDefaultChartViews();
        }
    }

    getDefaultChartViews() {
        return [
            {
                name: 'Steering Plan vs Command',
                signals: [
                    'ground_truth/path_curvature',
                    'control/path_curvature_input',
                    'control/steering'
                ],
                timeKey: 'derived/scoring_time_s'
            },
            {
                name: 'Perception Wiggle Debug',
                signals: [
                    'perception/left_lane_line_x',
                    'perception/right_lane_line_x',
                    'trajectory/reference_point_x',
                    'vehicle/road_frame_lane_center_offset',
                    'control/steering'
                ],
                timeKey: 'derived/scoring_time_s'
            },
            {
                name: 'Oscillation Lead-In',
                signals: [
                    'trajectory/reference_point_x',
                    'trajectory/reference_point_raw_x',
                    'derived/expected_right_center',
                    'perception/right_lane_line_x',
                    'perception/left_lane_line_x',
                    'derived/lateral_error_scored_m',
                    'control/lateral_error',
                    'control/heading_error',
                    'control/steering',
                    'vehicle/road_frame_lane_center_offset'
                ],
                timeKey: 'derived/scoring_time_s'
            },
            {
                name: 'Steering Errors vs Command',
                signals: [
                    'derived/lateral_error_scored_m',
                    'control/lateral_error',
                    'control/heading_error',
                    'control/total_error',
                    'control/steering'
                ],
                timeKey: 'derived/scoring_time_s'
            },
            {
                name: 'Steering Limiter Waterfall',
                signals: [
                    'control/steering_pre_rate_limit',
                    'control/steering_post_rate_limit',
                    'control/steering_post_jerk_limit',
                    'control/steering_post_hard_clip',
                    'control/steering_post_smoothing',
                    'control/steering'
                ],
                timeKey: 'derived/scoring_time_s'
            },
            {
                name: 'Steering Limiter Deltas',
                signals: [
                    'control/steering_rate_limited_delta',
                    'control/steering_jerk_limited_delta',
                    'control/steering_hard_clip_delta',
                    'control/steering_smoothing_delta',
                    'control/steering_authority_gap',
                    'control/steering_first_limiter_stage_code',
                    'control/feedback_steering',
                    'control/feedforward_steering'
                ],
                timeKey: 'derived/scoring_time_s'
            },
            {
                name: 'Curve Limiters + Overturn Attribution',
                signals: [
                    'control/steering_pre_rate_limit',
                    'control/steering_post_smoothing',
                    'control/steering_authority_gap',
                    'control/steering_first_limiter_stage_code',
                    'control/steering_hard_clip_delta',
                    'control/dynamic_curve_rate_deficit',
                    'control/dynamic_curve_entry_governor_scale',
                    'control/dynamic_curve_comfort_scale',
                    'control/pid_integral',
                    'control/lateral_error'
                ],
                timeKey: 'derived/scoring_time_s'
            },
            {
                name: 'Trajectory Reference vs Command',
                signals: [
                    'trajectory/reference_point_x',
                    'trajectory/reference_point_heading',
                    'trajectory/reference_point_velocity',
                    'control/steering'
                ],
                timeKey: 'derived/scoring_time_s'
            },
            {
                name: 'MPC State vs PP State',
                signals: [
                    'control/mpc_e_lat',
                    'control/mpc_e_heading',
                    'derived/lateral_error_scored_m',
                    'control/lateral_error',
                    'control/heading_error',
                    'control/mpc_gt_cross_track_m',
                    'control/mpc_gt_heading_error_rad'
                ],
                timeKey: 'derived/scoring_time_s'
            },
            {
                name: 'MPC Regime + Feasibility',
                signals: [
                    'control/regime',
                    'control/regime_blend_weight',
                    'control/mpc_feasible',
                    'control/mpc_fallback_active',
                    'control/mpc_solve_time_ms',
                    'control/mpc_using_ground_truth',
                    'control/steering'
                ],
                timeKey: 'derived/scoring_time_s'
            },
            {
                name: 'Speed + Curve Cap Tracking',
                signals: [
                    'vehicle/speed',
                    'control/target_speed_final',
                    'control/curve_cap_speed',
                    'control/curve_cap_active',
                    'ground_truth/path_curvature',
                    'control/throttle',
                    'control/brake'
                ],
                timeKey: 'derived/scoring_time_s'
            },
            {
                name: 'PP Lookahead + Gain Dynamics',
                signals: [
                    'control/pp_lookahead_distance',
                    'control/pp_alpha',
                    'control/pp_geometric_steering',
                    'control/pp_feedback_steering',
                    'derived/lateral_error_scored_m',
                    'control/lateral_error',
                    'ground_truth/path_curvature'
                ],
                timeKey: 'derived/scoring_time_s'
            },
            {
                name: 'Curve Entry Transient Debug',
                signals: [
                    'derived/lateral_error_scored_m',
                    'control/lateral_error',
                    'control/heading_error',
                    'control/steering',
                    'control/steering_rate_limited_delta',
                    'control/pp_lookahead_distance',
                    'ground_truth/path_curvature',
                    'vehicle/speed'
                ],
                timeKey: 'derived/scoring_time_s'
            },
            {
                name: 'MPC Sign Convention Debug',
                signals: [
                    'control/mpc_gt_cross_track_m',
                    'control/mpc_gt_cross_track_at_car_m',
                    'control/mpc_gt_cross_track_lookahead_m',
                    'control/mpc_e_lat',
                    'derived/lateral_error_scored_m',
                    'control/lateral_error',
                    'control/mpc_gt_heading_error_rad',
                    'control/mpc_e_heading',
                    'control/heading_error',
                    'control/steering',
                    'control/regime'
                ],
                timeKey: 'derived/scoring_time_s'
            },
            {
                name: 'MPC GT Contract',
                signals: [
                    'control/mpc_gt_cross_track_m',
                    'control/mpc_gt_cross_track_at_car_m',
                    'control/mpc_gt_cross_track_lookahead_m',
                    'derived/lateral_error_scored_m',
                    'control/lateral_error',
                    'vehicle/road_frame_lateral_offset',
                    'vehicle/road_frame_lane_center_error'
                ],
                timeKey: 'derived/scoring_time_s'
            },
            {
                name: 'PP vs MPC Steering Comparison',
                signals: [
                    'control/steering',
                    'control/pp_geometric_steering',
                    'control/regime',
                    'control/regime_blend_weight',
                    'derived/lateral_error_scored_m',
                    'control/lateral_error',
                    'vehicle/speed'
                ],
                timeKey: 'derived/scoring_time_s'
            }
        ];
    }

    loadLastChartViewName() {
        try {
            return localStorage.getItem('av_debug_chart_view_last') || '';
        } catch (error) {
            return '';
        }
    }

    saveLastChartViewName(name) {
        this.lastChartViewName = name || '';
        localStorage.setItem('av_debug_chart_view_last', this.lastChartViewName);
    }

    saveChartViews() {
        localStorage.setItem('av_debug_chart_views', JSON.stringify(this.chartSavedViews));
    }

    saveChartView() {
        const name = document.getElementById('chart-view-name')?.value?.trim();
        if (!name) {
            alert('Enter a view name.');
            return;
        }
        const signals = this.getSelectedSignals();
        if (!signals.length) {
            alert('Select signals before saving.');
            return;
        }
        const timeKey = document.getElementById('chart-x-axis')?.value || '';
        this.chartSavedViews = this.chartSavedViews.filter(v => v.name !== name);
        this.chartSavedViews.push({ name, signals, timeKey });
        this.saveChartViews();
        this.renderSavedViews();
        document.getElementById('chart-view-name').value = '';
    }

    renderSavedViews() {
        const select = document.getElementById('chart-saved-views-select');
        const quickSelect = document.getElementById('quick-saved-views-select');
        const currentValue = select ? select.value : '';
        const quickCurrentValue = quickSelect ? quickSelect.value : '';
        const fillSelect = (el, placeholderText) => {
            if (!el) return;
            el.innerHTML = '';
            const placeholder = document.createElement('option');
            placeholder.value = '';
            placeholder.textContent = this.chartSavedViews.length ? placeholderText : 'No saved views';
            el.appendChild(placeholder);
            for (const view of this.chartSavedViews) {
                const option = document.createElement('option');
                option.value = view.name;
                option.textContent = view.name;
                el.appendChild(option);
            }
        };
        fillSelect(select, 'Select a view');
        fillSelect(quickSelect, 'Quick select view');
        const preferred = currentValue || quickCurrentValue || this.lastChartViewName;
        if (preferred && this.chartSavedViews.some(v => v.name === preferred)) {
            if (select) select.value = preferred;
            if (quickSelect) quickSelect.value = preferred;
        }
    }

    loadSelectedChartView() {
        const select = document.getElementById('chart-saved-views-select');
        if (!select || !select.value) return;
        const quickSelect = document.getElementById('quick-saved-views-select');
        if (quickSelect) {
            quickSelect.value = select.value;
        }
        const view = this.chartSavedViews.find(v => v.name === select.value);
        if (view) {
            this.applyChartView(view);
        }
    }

    deleteSelectedChartView() {
        const select = document.getElementById('chart-saved-views-select');
        if (!select || !select.value) return;
        this.deleteChartView(select.value);
    }

    overwriteSelectedChartView() {
        const select = document.getElementById('chart-saved-views-select');
        if (!select || !select.value) return;
        const name = select.value;
        const signals = this.getSelectedSignals();
        if (!signals.length) {
            alert('Select signals before overwriting.');
            return;
        }
        const timeKey = document.getElementById('chart-x-axis')?.value || '';
        this.chartSavedViews = this.chartSavedViews.filter(v => v.name !== name);
        this.chartSavedViews.push({ name, signals, timeKey });
        this.saveChartViews();
        this.renderSavedViews();
        this.saveLastChartViewName(name);
    }

    applyChartView(view) {
        const select = document.getElementById('chart-x-axis');
        if (select && view.timeKey) {
            select.value = view.timeKey;
        }
        this.renderSignalList();
        const container = document.getElementById('chart-signal-list');
        if (container) {
            container.querySelectorAll('input[type="checkbox"]').forEach(cb => {
                cb.checked = view.signals.includes(cb.value);
            });
        }
        this.plotSelectedSignals();
        this.saveLastChartViewName(view.name);
    }

    deleteChartView(name) {
        this.chartSavedViews = this.chartSavedViews.filter(v => v.name !== name);
        if (name === this.lastChartViewName) {
            this.saveLastChartViewName('');
        }
        this.saveChartViews();
        this.renderSavedViews();
    }

    applyLastChartView() {
        if (!this.lastChartViewName) return;
        const view = this.chartSavedViews.find(v => v.name === this.lastChartViewName);
        if (view) {
            this.applyChartView(view);
        }
    }

    applyQuickSelectedChartView() {
        const quickSelect = document.getElementById('quick-saved-views-select');
        const mainSelect = document.getElementById('chart-saved-views-select');
        if (!quickSelect || !quickSelect.value) {
            return;
        }
        if (mainSelect) {
            mainSelect.value = quickSelect.value;
        }
        const view = this.chartSavedViews.find(v => v.name === quickSelect.value);
        if (view) {
            this.applyChartView(view);
        }
    }

    updateQuickChartValuesTable() {
        const body = document.getElementById('quick-chart-values-body');
        if (!body) return;

        if (!this.chartSeriesData || !this.chartSeriesNames.length) {
            body.innerHTML = '<tr><td colspan="2" style="text-align: center; color: #888;">Plot a chart view to see values</td></tr>';
            return;
        }

        const frameIndex = this.currentFrameIndex;
        const rows = [];
        for (const signal of this.chartSeriesNames) {
            const series = this.chartSeriesData[signal] || [];
            const value = frameIndex < series.length ? series[frameIndex] : null;
            rows.push(
                `<tr><td>${signal}</td><td>${this.formatQuickChartValue(value)}</td></tr>`
            );
        }
        body.innerHTML = rows.length
            ? rows.join('')
            : '<tr><td colspan="2" style="text-align: center; color: #888;">No chart data available</td></tr>';
    }

    formatQuickChartValue(value) {
        if (value === null || value === undefined || Number.isNaN(value)) {
            return '-';
        }
        if (!Number.isFinite(value)) {
            return String(value);
        }
        const abs = Math.abs(value);
        if (abs >= 1000) return value.toFixed(2);
        if (abs >= 100) return value.toFixed(3);
        if (abs >= 1) return value.toFixed(4);
        return value.toFixed(6);
    }

    zoomChart(factor) {
        if (!this.chart || this.chartXMin === null || this.chartXMax === null) {
            return;
        }
        const xScaleOpts = this.chart.options?.scales?.x;
        if (!xScaleOpts) {
            return;
        }
        const fullMin = this.chartXMin;
        const fullMax = this.chartXMax;
        let currentMin = xScaleOpts.min ?? fullMin;
        let currentMax = xScaleOpts.max ?? fullMax;
        if (!Number.isFinite(currentMin) || !Number.isFinite(currentMax)) {
            currentMin = fullMin;
            currentMax = fullMax;
        }
        const fullRange = fullMax - fullMin;
        if (fullRange <= 0) {
            return;
        }
        const center = this.chartUsesTime
            ? (this.chartCursorValue ?? ((currentMin + currentMax) / 2))
            : (this.chartCursorIndex ?? ((currentMin + currentMax) / 2));
        const minRange = this.chartUsesTime ? Math.max(fullRange / 1000, 1e-6) : 1;
        let nextRange = (currentMax - currentMin) * factor;
        if (!Number.isFinite(nextRange) || nextRange <= 0) {
            return;
        }
        nextRange = Math.min(fullRange, Math.max(minRange, nextRange));

        let nextMin = center - (nextRange / 2);
        let nextMax = center + (nextRange / 2);
        if (nextMin < fullMin) {
            nextMax += (fullMin - nextMin);
            nextMin = fullMin;
        }
        if (nextMax > fullMax) {
            nextMin -= (nextMax - fullMax);
            nextMax = fullMax;
        }
        nextMin = Math.max(fullMin, nextMin);
        nextMax = Math.min(fullMax, nextMax);
        xScaleOpts.min = nextMin;
        xScaleOpts.max = nextMax;
        this.chart.update('none');
    }

    resetChartZoom() {
        if (!this.chart || this.chartXMin === null || this.chartXMax === null) {
            return;
        }
        const xScaleOpts = this.chart.options?.scales?.x;
        if (!xScaleOpts) {
            return;
        }
        xScaleOpts.min = this.chartXMin;
        xScaleOpts.max = this.chartXMax;
        this.chart.update('none');
    }

    toggleLegend() {
        const panel = document.getElementById('legend-panel');
        const btn = document.getElementById('legend-toggle-btn');
        if (!panel || !btn) return;
        panel.classList.toggle('collapsed');
        btn.textContent = panel.classList.contains('collapsed') ? 'Legend' : 'Collapse';
    }

    setupPanelResize() {
        const handle = document.getElementById('panel-resize-handle');
        const cameraPanel = document.getElementById('camera-panel');
        const dataPanel = document.getElementById('data-panel');
        if (!handle || !cameraPanel || !dataPanel) return;

        const applySplit = (requestedLeftWidth) => {
            const main = document.getElementById('main-content');
            if (!main) return;
            const rect = main.getBoundingClientRect();
            if (!rect || rect.width <= 0) return;
            const minLeft = 520;
            const minRight = 320;
            const maxLeft = rect.width - minRight - 6;
            const clamped = Math.max(minLeft, Math.min(maxLeft, requestedLeftWidth));
            cameraPanel.style.flex = 'none';
            cameraPanel.style.width = `${clamped}px`;
            dataPanel.style.width = `${rect.width - clamped - 6}px`;
        };

        const savedLeft = localStorage.getItem(this.panelSplitLeftWidthKey);
        if (savedLeft) {
            const parsed = parseFloat(savedLeft);
            if (Number.isFinite(parsed) && parsed >= 320 && parsed <= 4000) {
                // Delay to ensure layout has settled before applying persisted split.
                requestAnimationFrame(() => applySplit(parsed));
            } else {
                localStorage.removeItem(this.panelSplitLeftWidthKey);
            }
        }

        let dragging = false;
        handle.addEventListener('mousedown', (event) => {
            dragging = true;
            document.body.style.cursor = 'col-resize';
            event.preventDefault();
        });
        document.addEventListener('mousemove', (event) => {
            if (!dragging) return;
            const main = document.getElementById('main-content');
            if (!main) return;
            const rect = main.getBoundingClientRect();
            const minLeft = 520;
            const minRight = 320;
            const maxLeft = rect.width - minRight - 6;
            const leftWidth = event.clientX - rect.left;
            const clamped = Math.max(minLeft, Math.min(maxLeft, leftWidth));
            cameraPanel.style.flex = 'none';
            cameraPanel.style.width = `${clamped}px`;
            dataPanel.style.width = `${rect.width - clamped - 6}px`;
        });
        document.addEventListener('mouseup', () => {
            if (dragging) {
                dragging = false;
                document.body.style.cursor = 'default';
                const leftWidth = cameraPanel.getBoundingClientRect().width;
                if (Number.isFinite(leftWidth) && leftWidth > 0) {
                    localStorage.setItem(this.panelSplitLeftWidthKey, String(Math.round(leftWidth)));
                }
            }
        });

        // Keep persisted split valid across browser resizes.
        window.addEventListener('resize', () => {
            const saved = localStorage.getItem(this.panelSplitLeftWidthKey);
            if (!saved) return;
            const parsed = parseFloat(saved);
            if (Number.isFinite(parsed)) {
                applySplit(parsed);
            }
        });
    }

    setupCameraGridResize() {
        const handle = document.getElementById('camera-grid-resize-handle');
        const grid = document.getElementById('camera-grid');
        const wrapper = document.getElementById('camera-grid-wrapper');
        if (!handle || !grid) {
            return;
        }

        const baseRect = grid.getBoundingClientRect();
        const baseHeight = baseRect.height || 1;
        const baseWidth = baseRect.width || 1;
        this.cameraGridBaseHeight = baseHeight;
        this.cameraGridBaseWidth = baseWidth;

        const applyHeight = (height) => {
            const clampedHeight = Math.max(200, height);
            const scale = clampedHeight / this.cameraGridBaseHeight;
            if (wrapper) {
                wrapper.style.height = `${clampedHeight}px`;
            }
            grid.style.width = `${this.cameraGridBaseWidth}px`;
            grid.style.height = `${this.cameraGridBaseHeight}px`;
            grid.style.transform = `scale(${scale})`;
        };

        const savedHeight = localStorage.getItem(this.cameraGridHeightKey);
        if (savedHeight) {
            const parsed = parseFloat(savedHeight);
            if (Number.isFinite(parsed) && parsed >= 300 && parsed <= 1400) {
                applyHeight(parsed);
            } else {
                localStorage.removeItem(this.cameraGridHeightKey);
                if (wrapper) wrapper.style.height = '60vh';
                grid.style.width = '';
                grid.style.height = '';
                grid.style.transform = '';
            }
        } else {
            if (wrapper) wrapper.style.height = '60vh';
            grid.style.width = '';
            grid.style.height = '';
            grid.style.transform = '';
        }

        let isResizing = false;
        let startY = 0;
        let startHeight = 0;

        const onMouseMove = (e) => {
            if (!isResizing) return;
            const delta = e.clientY - startY;
            const newHeight = Math.max(200, startHeight + delta);
            applyHeight(newHeight);
        };

        const onMouseUp = () => {
            if (!isResizing) return;
            isResizing = false;
            const currentHeight = wrapper
                ? wrapper.getBoundingClientRect().height
                : grid.getBoundingClientRect().height;
            localStorage.setItem(this.cameraGridHeightKey, String(Math.round(currentHeight)));
            document.body.style.cursor = '';
            document.removeEventListener('mousemove', onMouseMove);
            document.removeEventListener('mouseup', onMouseUp);
        };

        handle.addEventListener('mousedown', (e) => {
            isResizing = true;
            startY = e.clientY;
            startHeight = wrapper
                ? wrapper.getBoundingClientRect().height
                : grid.getBoundingClientRect().height;
            document.body.style.cursor = 'row-resize';
            document.addEventListener('mousemove', onMouseMove);
            document.addEventListener('mouseup', onMouseUp);
        });
    }
}

// Initialize visualizer when page loads. Wrap in try/catch so a single
// missing-element / null-deref / dimension-read failure during construction
// (common when the layout has hidden panels for mobile) doesn't leave the
// entire page silently dead. On failure, surface a small in-page indicator
// so the user knows something's wrong without having to open dev tools.
let visualizer;
document.addEventListener('DOMContentLoaded', () => {
    try {
        visualizer = new Visualizer();
        window.visualizer = visualizer;  // Make accessible globally for onclick handlers
    } catch (e) {
        console.error('Visualizer failed to construct:', e);
        // In-page diagnostic banner so the failure is observable on mobile
        // without dev tools. The recordings_bootstrap.js dropdown will still
        // be populated, so users can at least pick a recording even though
        // loading it will likely fail.
        const banner = document.createElement('div');
        banner.style.cssText = 'position:fixed;top:0;left:0;right:0;background:#7f1d1d;color:#fff;padding:0.5rem 0.75rem;font-size:0.8rem;font-family:ui-monospace,monospace;z-index:1000;text-align:center;border-bottom:2px solid #ef4444;';
        banner.textContent = `⚠ Visualizer init failed: ${e.message} — many controls will be unresponsive. (See console.)`;
        banner.title = e.stack || String(e);
        document.body.insertBefore(banner, document.body.firstChild);
    }
});
