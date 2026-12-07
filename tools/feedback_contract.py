"""Read direct MPC state availability without calling camera inputs ground truth."""
import numpy as np


def mpc_state_feedback_active(recording, n=None):
    """Per-frame new provenance, with exact historical-field fallback."""
    def read(name):
        if name not in recording:
            return None
        value = np.asarray(recording[name][:n] if n is not None else recording[name][:], dtype=float)
        return value if value.ndim == 1 else None
    direct = read('control/mpc_state_feedback_active')
    legacy = read('control/mpc_using_ground_truth')
    if direct is None:
        return legacy
    if legacy is not None and legacy.shape == direct.shape:
        return np.where(np.isfinite(direct), direct, legacy)
    return direct
