"""Fan measured own-history receipts into the passive response observer only."""

def runtime(route):
    candidate=getattr(route,'coordination_runtime',None)
    if candidate is None:return None
    from av_stack.response_prediction import ResponseCoordinationRuntime
    return candidate if isinstance(candidate,ResponseCoordinationRuntime) else None


def request_options(owner,since):
    result=dict(own_history_after_physics_s=since)
    if runtime(getattr(owner,'_exit_route_runtime',None)) is not None:
        result['include_response_history']=True
    return result


def observe(route,raw,estimator,time_s,*,snapshot=None):
    observer=runtime(route)
    if observer is None:return False
    # A passive query must never initialize or reset the camera observer.
    if snapshot is None:
        if getattr(getattr(estimator,'inner',None),'observer',None) is None:return False
        from av_stack.exit_route import plain
        snapshot=plain(estimator.snapshot(time_s))
    options = {}
    if snapshot.get('local_candidate_eligible') is False:
        # Only the real root-chart sensor/localization producer can supply a
        # scalar receipt. No old camera state is relabelled as current, and no
        # observer is initialized or reset by this passive query.
        from perception.junction_feedback import JunctionFeedback
        from behavior.response_observation import ScalarStationReceipt
        if (isinstance(estimator,JunctionFeedback) and estimator.inner.observer is not None
                and estimator.inner.sensors):
            sample, station = estimator.inner.sensors[-1]
            if (station is not None and sample.time_s == time_s == station.time_s and
                    sample.unity_frame_count == station.frame_id == raw.get('unityFrameCount') and
                    station.source_road_id == estimator.root_id and station.sigma_m == estimator.localization_sigma_m and
                    station.uncertainty_model == estimator.inner.joint_settings.station_uncertainty_model):
                station.validate()
                options['station_source'] = ScalarStationReceipt(station.time_s,int(station.frame_id),
                    station.source_road_id,station.station_m,station.sigma_m,station.source,station.uncertainty_model)
    return observer.observe_source(raw,snapshot,lane_count=estimator.map.lanes,**options)
