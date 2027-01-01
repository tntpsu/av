"""Additional evidence for the full-size passing observer, without track updates."""
from perception.image_tracks import MAX_AGE_NS
from perception.reacquisition import _projects_into
from perception.surround_radar import RIG
from perception.surround_tracking import EXPIRE_MS
from perception.visual_continuity import MS, PERIOD_MS, _overlap

# Same axis-aligned sedan footprint as the full-size offline rig.
HALF_LENGTH_M = 4.43 / 2
HALF_WIDTH_M = 1.80 / 2


def intersects(target, lead):
    """Check the whole rectangle along a measured rear sensor's sightline."""
    x, y = target.state[:2]
    a, b = lead.state[:2]
    if x >= -4 or a-x < 2*HALF_LENGTH_M:
        return False
    for name in target.last_sensors:
        if name == "front":
            continue
        mount = RIG[name]
        if a >= mount.x_m:
            continue
        # The segment runs backwards from the mount toward the follower.
        # Over the lead's extent its lateral coordinate varies linearly.
        slope = (y-mount.y_m)/(x-mount.x_m)
        near = mount.y_m+slope*min(0., a+HALF_LENGTH_M-mount.x_m)
        far = mount.y_m+slope*(a-HALF_LENGTH_M-mount.x_m)
        if min(near, far) <= b+HALF_WIDTH_M and max(near, far) >= b-HALF_WIDTH_M:
            return True
    return False


def conflicts(frame, image, target, other):
    if other is target or not _overlap(target.last_box, other.last_box):
        return False
    # A tentative mask fragment near a wheel is not a second plausible
    # vehicle at this distance. Any confirmed box, projected return or
    # substantial competing silhouette still vetoes the match.
    w, h = target.last_box.size
    u, v = other.last_box.size
    return (other.status != "tentative" or u*4 >= w or v*4 >= h
            or any(_projects_into(frame, image, other, p) for p in frame.tracks.values()))


def _rear_box(frame, owners):
    """Return a fresh, unique silhouette containing exactly these projections."""
    image = frame.images.get("rear")
    if not image or not image.available or image.ambiguous_boxes:
        return None
    boxes = [t for t in image.tracks if t.status in ("observed", "tentative")]
    matches = []
    for t in boxes:
        stamp = image.now_ns-t.age_ns
        if (t.status != "observed" or not 0 <= frame.now_ms*MS-stamp < MAX_AGE_NS
                or any(conflicts(frame, image, t, u) for u in boxes)):
            continue
        projected = {k for k, p in frame.tracks.items() if _projects_into(frame, image, t, p)}
        if projected == owners:
            matches.append((t.local_id, stamp))
    return matches[0] if len(matches) == 1 else None


def corner_witnesses(frames, old):
    """Only count repeated agreement between the occlusion ray and rear image."""
    previous = None
    witnessed = set()
    for frame in frames:
        target = frame.tracks.get(old)
        if not target or target.status != "coasting":
            break
        possible = [k for k, lead in frame.tracks.items()
                    if k != old and intersects(target, lead)]
        if len(possible) > 1:
            # Competing blockers invalidate even a previously plausible match.
            return set(possible)
        key = possible[0] if possible else None
        box = _rear_box(frame, {old, key}) if frame.measured(key) else None
        if not box:
            previous = None
            continue
        if previous and previous[0] == key and previous[1] == box[0] and previous[2] < box[1]:
            witnessed.add(key)
        previous = key, *box
    return witnessed


def witnessed_gap(frames, index, blocker):
    """Require the same live radar ID and uninterrupted rear images on both sides.

    This checks an already finished gap in a recorded history. The current
    decision cannot invent an earlier radar update or extend filter expiry.
    """
    before = after = index
    while before > 0 and not frames[before].measured(blocker):
        before -= 1
    while after+1 < len(frames) and not frames[after].measured(blocker):
        after += 1
    if not (before < index < after and frames[before].measured(blocker)
            and frames[after].measured(blocker)
            and frames[after].now_ms-frames[before].now_ms <= EXPIRE_MS):
        return False
    # The first returned scan can still be awaiting independent confirmation.
    # Allow one more decision to verify the same label and radar association.
    if blocker not in frames[after].rear:
        after += 1
    if after >= len(frames) or not frames[after].measured(blocker):
        return False
    label = frames[before].rear.get(blocker)
    if label is None or frames[after].rear.get(blocker) != label:
        return False
    previous = None
    for i in range(before, after+1):
        frame = frames[i]
        track = frame.tracks.get(blocker)
        if (not track or track.status not in ("observed", "coasting") or track.age_ms > EXPIRE_MS
                or frame.rear.get(blocker, label) != label
                or (i > before and frame.now_ms-frames[i-1].now_ms != PERIOD_MS)):
            return False
        box = _rear_box(frame, {blocker})
        if not box or (previous and (box[0] != previous[0] or box[1] <= previous[1])):
            return False
        previous = box
    return True
