using System;
using System.Text.RegularExpressions;

/// <summary>
/// A negative-control lock, never a departure or prediction permission.
/// The authored positive world stays byte-identical while the native command
/// boundary permits only ordinary driving in its explicit original lane.
/// </summary>
public sealed class ResponseNoRequestControl
{
    public const string EnvironmentName = "AV_RESPONSE_NO_REQUEST_CONTROL";
    public int OriginLane { get; private set; }
    private string roadId, trackSha;

    public static ResponseNoRequestControl Create(string declaration, TrackConfig track,
        bool hasOtherPermission, string rootRoadId, string originalTrackSha, bool isRoot)
    {
        if (String.IsNullOrEmpty(declaration)) return null;
        if (declaration != "1" || hasOtherPermission || track == null ||
            !track.laneChangePermitted || track.lanes < 2 || track.egoLane < 0 || track.egoLane >= track.lanes ||
            track.driverSignalProbeLane >= 0 || !isRoot || String.IsNullOrEmpty(rootRoadId) ||
            !Regex.IsMatch(originalTrackSha ?? "", "\\A[0-9a-f]{64}\\z"))
            throw new ArgumentException("Explicit native no-request control requires its original lane/root world and no other permission or signal probe");
        return new ResponseNoRequestControl { OriginLane = track.egoLane, roadId = rootRoadId, trackSha = originalTrackSha };
    }

    public void RequireIndication(bool enabled, int target, int side, bool holdApplied)
    {
        if (enabled || target != -1 || side != 0 || holdApplied)
            throw new ArgumentException("Native no-request control forbids every indication and held signal");
    }

    public void RequireTarget(int lane)
    {
        if (lane != -1 && lane != OriginLane)
            throw new ArgumentException("Native no-request control retains the original lane");
    }

    public void RequireCommand(ControlCommand command)
    {
        if (command == null) throw new ArgumentException("Original no-request control command required");
        RequireTarget(command.target_lane_index);
        RequireIndication(command.indication_enabled, command.indication_target_lane,
            command.indication_side, command.indication_hold_applied);
        if (command.ground_truth_mode || command.randomize_start ||
            !String.IsNullOrEmpty(command.response_qualification_sha256) || !String.IsNullOrEmpty(command.response_path_epoch) ||
            !String.IsNullOrEmpty(command.route_connection_id) ||
            (!String.IsNullOrEmpty(command.route_road_id) && (command.route_road_id != roadId || command.route_track_sha256 != trackSha)))
            throw new ArgumentException("Native no-request control forbids a new route, experiment owner, teleport or ground-truth driving");
    }
}
