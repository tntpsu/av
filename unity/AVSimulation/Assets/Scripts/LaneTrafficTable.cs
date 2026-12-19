using System;

// One current native observation. Every desired value is selected with the
// same actor as its gap/speed; it is not a future profile sample.
public sealed class LaneTrafficTable
{
    public readonly float[] LeaderGap, LeaderSpeed, LeaderDesired;
    public readonly float[] FollowerGap, FollowerSpeed, FollowerDesired;
    // Unmodeled/scripted or unknown preferences retain the legacy reader.
    public int DesiredSpeedSchema { get; private set; } = 1;

    public LaneTrafficTable(int lanes)
    {
        if (lanes < 1) throw new ArgumentOutOfRangeException(nameof(lanes));
        LeaderGap = new float[lanes]; LeaderSpeed = new float[lanes]; LeaderDesired = new float[lanes];
        FollowerGap = new float[lanes]; FollowerSpeed = new float[lanes]; FollowerDesired = new float[lanes];
        for (int i = 0; i < lanes; i++) {
            LeaderGap[i] = LeaderSpeed[i] = LeaderDesired[i] = -1f;
            FollowerGap[i] = FollowerSpeed[i] = FollowerDesired[i] = -1f;
        }
    }

    public void Consider(int lane, float arcDelta, float speed, float desired, bool reactionIdm)
    {
        if (lane < 0 || lane >= LeaderGap.Length) return;
        bool finiteDesired = !float.IsNaN(desired) && !float.IsInfinity(desired) && desired >= 0f;
        if (!reactionIdm || !finiteDesired) DesiredSpeedSchema = 0;
        float preference = finiteDesired ? desired : -1f;
        if (arcDelta >= 0f) {
            if (LeaderGap[lane] < 0f || arcDelta < LeaderGap[lane]) {
                LeaderGap[lane] = arcDelta; LeaderSpeed[lane] = speed; LeaderDesired[lane] = preference;
            }
        } else {
            float gap = -arcDelta;
            if (FollowerGap[lane] < 0f || gap < FollowerGap[lane]) {
                FollowerGap[lane] = gap; FollowerSpeed[lane] = speed; FollowerDesired[lane] = preference;
            }
        }
    }
}
