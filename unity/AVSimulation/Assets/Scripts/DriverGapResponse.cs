using System;

/// <summary>Opt-in preferred-speed response; actual motion remains the existing IDM.</summary>
public sealed class DriverGapResponse
{
    public enum Mode { Off = 0, Open = 1, Hold = 2, Close = 3 }
    public readonly Mode AuditMode;
    public readonly double DeltaMps, DelayS, RateMps2, JerkMps3, RangeM;
    public bool Capable => AuditMode != Mode.Off;
    public int Phase { get; private set; } // 0 idle, 1 waiting, 2 ramping, 3 settled, 4 returning
    public int Role { get; private set; } // +1 actor ahead, -1 behind; latched from observed geometry
    public double AgeS { get; private set; }
    public double OffsetMps { get; private set; }
    public double OffsetRateMps2 { get; private set; }
    private double fromOffset, targetOffset, duration;
    private bool episode;
    private bool releaseRequested;

    public static Mode ParseMode(string text)
    {
        switch ((text ?? "off").Trim().ToLowerInvariant())
        {
            case "off": return Mode.Off;
            case "open": return Mode.Open;
            case "hold": return Mode.Hold;
            case "close": return Mode.Close;
            default: throw new ArgumentException("Unknown driver gap response mode");
        }
    }

    public DriverGapResponse(Mode mode, double delta, double delay, double rate, double jerk, double range)
    {
        AuditMode = mode; DeltaMps = delta; DelayS = delay; RateMps2 = rate; JerkMps3 = jerk; RangeM = range;
        if (!Capable) return;
        if (!Finite(delta) || !Finite(delay) || !Finite(rate) || !Finite(jerk) || !Finite(range) ||
            delta <= 0 || delay < 0 || rate <= 0 || jerk <= 0 || range <= 0)
            throw new ArgumentException("Explicit finite positive driver response bounds required");
    }

    private static bool Finite(double x) => !double.IsNaN(x) && !double.IsInfinity(x);

    public static double RampDuration(double magnitude, double rate, double jerk)
    {
        if (!Finite(magnitude) || magnitude < 0 || !Finite(rate) || rate <= 0 || !Finite(jerk) || jerk <= 0)
            throw new ArgumentException("Finite ramp magnitude/rate/jerk required");
        // Exact maxima of Q'(u) and |Q''(u)| for Q=10u^3-15u^4+6u^5.
        return Math.Max(1.875 * magnitude / rate, Math.Sqrt((10.0 / Math.Sqrt(3.0)) * magnitude / jerk));
    }

    public void Observe(bool indicated, int indicatedLane, int actorLane, bool adjacent, double actorMinusEgoM)
    {
        if (!Capable) return;
        bool sameIndication = indicated && indicatedLane == actorLane;
        if (episode)
        {
            releaseRequested = !sameIndication;
            if (releaseRequested && Phase == 1 && OffsetMps == 0)
            { episode = false; Phase = 0; Role = 0; AgeS = 0; }
            else if (releaseRequested && Phase == 3) BeginReturn();
            return;
        }
        if (Phase == 4) return; // complete the smooth return before starting another episode
        if (sameIndication && adjacent && Finite(actorMinusEgoM) && Math.Abs(actorMinusEgoM) <= RangeM)
        {
            Role = actorMinusEgoM >= 0 ? 1 : -1;
            int sign = AuditMode == Mode.Open ? Role : AuditMode == Mode.Close ? -Role : 0;
            fromOffset = OffsetMps; targetOffset = sign * DeltaMps;
            duration = RampDuration(DeltaMps, RateMps2, JerkMps3);
            AgeS = 0; Phase = 1; episode = true; releaseRequested = false;
        }
    }

    private void BeginReturn()
    {
        episode = false; fromOffset = OffsetMps; targetOffset = 0;
        duration = RampDuration(DeltaMps, RateMps2, JerkMps3); AgeS = 0; Phase = 4;
    }

    public float Step(float baseDesiredMps, double dt)
    {
        if (!Capable) return baseDesiredMps; // preserve the legacy path exactly
        if (!Finite(baseDesiredMps) || baseDesiredMps < 0 || !Finite(dt) || dt <= 0)
            throw new ArgumentException("Finite current preference and positive step required");
        if (Phase == 0) return baseDesiredMps;
        AgeS += dt;
        double age = episode ? AgeS - DelayS : AgeS;
        if (age <= 0) { OffsetMps = fromOffset; OffsetRateMps2 = 0; return Math.Max(0f, baseDesiredMps + (float)OffsetMps); }
        double u = duration > 0 ? Math.Min(1, age / duration) : 1;
        double q = u*u*u*(10 + u*(-15 + 6*u));
        double dq = 30*u*u*(1-u)*(1-u);
        OffsetMps = fromOffset + (targetOffset - fromOffset)*q;
        OffsetRateMps2 = duration > 0 ? (targetOffset - fromOffset)*dq/duration : 0;
        Phase = episode ? (u < 1 ? 2 : 3) : (u < 1 ? 4 : 0);
        if (!episode && Phase == 0) Role = 0;
        // A cancellation during a ramp finishes that bounded transition first.
        // Resetting its derivative mid-ramp would violate the declared jerk bound.
        if (episode && Phase == 3 && releaseRequested) BeginReturn();
        return Math.Max(0f, baseDesiredMps + (float)OffsetMps);
    }
}
