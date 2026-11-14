using UnityEngine;

/// <summary>
/// Computes the desired speed for a lead vehicle at each simulation frame.
///
/// Profiles (matching step5_acc_plan.md scenario matrix):
///   constant    — always speedMps
///   slower      — constant at speedMps (< ego target); used for steady catch-up
///   hard_brake  — holds speedMps until brakeAtTimeS, then decelerates at 3 m/s²
///                 until brakeToSpeedMps, then holds
///   accel_away  — starts at speedMps, ramps up at 1.5 m/s² until stopGoTopSpeedMps
///   accel_at_time — holds speedMps until accelAtTimeS, then accelerates at accelMps2 toward accelToSpeedMps (Phase 4)
///   accel_on_ego_commit — holds speedMps until the ego's target lane switches to this actor's lane, then (+ accelDelayS) accelerates (Phase 4, L3)
///   stop_go     — sinusoidal oscillation between 0 and stopGoTopSpeedMps over
///                 stopGoPeriodS seconds (smooth stop-and-go)
/// </summary>
public class SpeedProfiler : MonoBehaviour
{
    // ── Configuration (set by LeadVehicle.Initialise) ─────────────────────────
    public string profileType  = "constant";
    public float  speedMps     = 20.0f;
    public float  brakeAtTimeS = 5.0f;
    public float  brakeToSpeedMps  = 5.0f;
    public float  stopGoPeriodS    = 10.0f;
    public float  stopGoTopSpeedMps = 20.0f;
    public float  accelAtTimeS      = 0.0f;    // accel_at_time (Phase 4, 2026-11-14)
    public float  accelMps2         = 1.5f;
    public float  accelToSpeedMps   = 25.0f;
    public float  accelDelayS       = 0.5f;    // accel_on_ego_commit (Phase 4): delay after the trigger
    private float _triggerElapsed   = -1.0f;   // accel_on_ego_commit: _elapsed at the ego's commit; < 0 = not yet

    // ── Runtime ──────────────────────────────────────────────────────────────
    private float _elapsed     = 0.0f;
    private float _currentSpeed = 0.0f;

    private const float HardBrakeDecelMps2  = 3.0f;
    private const float AccelAwayAccelMps2  = 1.5f;

    public void Initialise(LeadVehicleConfig cfg)
    {
        profileType        = cfg.speedProfileType;
        speedMps           = cfg.speedMps;
        brakeAtTimeS       = cfg.brakeAtTimeS;
        brakeToSpeedMps    = cfg.brakeToSpeedMps;
        stopGoPeriodS      = Mathf.Max(0.5f, cfg.stopGoPeriodS);
        stopGoTopSpeedMps  = cfg.stopGoTopSpeedMps;
        accelAtTimeS       = cfg.accelAtTimeS;
        accelMps2          = Mathf.Max(0.0f, cfg.accelMps2);
        accelToSpeedMps    = cfg.accelToSpeedMps;
        accelDelayS        = Mathf.Max(0.0f, cfg.accelDelayS);
        _triggerElapsed    = -1.0f;
        _elapsed           = 0.0f;
        _currentSpeed      = speedMps;
    }

    /// <summary>Phase 4: the ego committed a change INTO this actor's lane — start the accel_on_ego_commit clock (first trigger only).</summary>
    public void TriggerEgoCommit()
    {
        if (_triggerElapsed < 0.0f) _triggerElapsed = _elapsed;
    }

    public bool EgoCommitTriggered => _triggerElapsed >= 0.0f;

    public float GetSpeed(float dt)
    {
        _elapsed += dt;

        switch (profileType)
        {
            case "constant":
            case "slower":
                _currentSpeed = speedMps;
                break;

            case "hard_brake":
                if (_elapsed < brakeAtTimeS)
                {
                    _currentSpeed = speedMps;
                }
                else
                {
                    float target = Mathf.Max(brakeToSpeedMps, 0.0f);
                    _currentSpeed = Mathf.MoveTowards(_currentSpeed, target,
                                                      HardBrakeDecelMps2 * dt);
                }
                break;

            case "accel_away":
                _currentSpeed = Mathf.MoveTowards(
                    _currentSpeed,
                    stopGoTopSpeedMps,
                    AccelAwayAccelMps2 * dt
                );
                break;
            case "accel_at_time":   // Phase 4 (2026-11-14): hold speedMps, then from accelAtTimeS accelerate at accelMps2 toward accelToSpeedMps (the L3 follower)
                if (_elapsed < accelAtTimeS)
                    _currentSpeed = speedMps;
                else
                    _currentSpeed = Mathf.MoveTowards(_currentSpeed, accelToSpeedMps, accelMps2 * dt);
                break;
            case "accel_on_ego_commit":   // Phase 4 (2026-11-14): hold speedMps until the ego's target lane switches to this actor's lane (AVBridge.TriggerEgoCommit) + accelDelayS, then accelerate
                if (_triggerElapsed < 0.0f || _elapsed < _triggerElapsed + accelDelayS)
                    _currentSpeed = speedMps;
                else
                    _currentSpeed = Mathf.MoveTowards(_currentSpeed, accelToSpeedMps, accelMps2 * dt);
                break;

            case "stop_go":
            {
                // Smooth sinusoidal: speed = topSpeed * 0.5 * (1 − cos(2π t / T))
                // At t=0: speed=0; at t=T/2: speed=topSpeed; at t=T: speed=0
                float phase = (_elapsed % stopGoPeriodS) / stopGoPeriodS;
                _currentSpeed = stopGoTopSpeedMps * 0.5f *
                                (1.0f - Mathf.Cos(2.0f * Mathf.PI * phase));
                break;
            }

            default:
                _currentSpeed = speedMps;
                break;
        }

        return Mathf.Max(0.0f, _currentSpeed);
    }
}
