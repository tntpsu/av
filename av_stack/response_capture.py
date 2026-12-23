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


def observe(route,raw,estimator,time_s,*,snapshot=None,sensor_only=False):
    observer=runtime(route)
    if observer is None:return False
    # Sensor-only fan-out does not need another lateral estimate merely to
    # advance already witnessed timers. The actual image callback below still
    # obtains and validates the full current snapshot before any forecast.
    if type(sensor_only) is not bool:raise ValueError('Explicit sensor-only callback flag required')
    if snapshot is None and getattr(getattr(estimator,'inner',None),'observer',None) is None:
        return False
    from perception.junction_feedback import JunctionFeedback
    from behavior.response_observation import ScalarStationReceipt
    station_source=None
    if (isinstance(estimator,JunctionFeedback) and estimator.inner.observer is not None
            and estimator.inner.sensors):
        sample,station=estimator.inner.sensors[-1]
        if (station is not None and sample.time_s==time_s==station.time_s and
                sample.unity_frame_count==station.frame_id==raw.get('unityFrameCount') and
                station.source_road_id==estimator.root_id and station.sigma_m==estimator.localization_sigma_m and
                station.uncertainty_model==estimator.inner.joint_settings.station_uncertainty_model):
            station.validate()
            station_source=ScalarStationReceipt(station.time_s,int(station.frame_id),
                station.source_road_id,station.station_m,station.sigma_m,station.source,station.uncertainty_model)
    if (sensor_only and snapshot is None and station_source is not None and
            observer.observe_active_receipt(raw,station_source,lane_count=estimator.map.lanes)):
        return True
    if snapshot is None:
        from av_stack.exit_route import plain
        snapshot=plain(estimator.snapshot(time_s))
    options={}
    if snapshot.get('local_candidate_eligible') is False and station_source is not None:
        options['station_source']=station_source
    return observer.observe_source(raw,snapshot,lane_count=estimator.map.lanes,**options)
