"""Unchanged original response-model error and source budgets."""
# Exactly the frozen C23 error policy. New response data cannot enlarge it.
ORIGINAL_POLICY=dict(horizon_s=12,own_station_m=.1,own_station_rate_mps=.4,own_station_accel_mps2=0,
    own_speed_mps=1.2,own_speed_rate_mps2=0,actor_station_m=1,actor_station_rate_mps=.05,
    actor_station_accel_mps2=0,actor_speed_mps=.15,actor_speed_rate_mps2=.01)
