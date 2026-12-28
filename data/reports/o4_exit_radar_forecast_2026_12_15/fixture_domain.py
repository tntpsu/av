"""Prospective fixture compatibility with the actual qualified actor domain."""
def require_actor_domain(track,domain,*,original_owner_parity=False):
    from av_stack.exit_coordination import ExitCoordinationRuntime
    actors=list(track.get('traffic_actors',[]))
    if track.get('lead_vehicle',{}).get('enabled'):actors.insert(0,track['lead_vehicle'])
    desired=[ExitCoordinationRuntime.fixed_desired_speed(a) for a in actors]
    unsupported=any(v is None or not 0<=v<=domain['maximum_actor_desired_mps'] for v in desired)
    if unsupported and not original_owner_parity:
        raise ValueError('Fixture actors exceed the current qualified fixed-desired motion domain')
    return dict(actor_desired_speeds=desired,maximum_qualified_actor_desired_mps=domain['maximum_actor_desired_mps'],
        supported_new_coordination=not unsupported,original_owner_parity=bool(original_owner_parity))
