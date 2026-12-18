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
    return observer.observe_source(raw,snapshot,lane_count=estimator.map.lanes)
