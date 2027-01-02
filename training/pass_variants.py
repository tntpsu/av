"""Synthetic stress fixtures around measured curved Unity paths. No driving interface."""
from dataclasses import asdict, dataclass
from itertools import product
from math import atan2, copysign, cos, degrees, hypot, radians, sin

import cv2
import numpy as np

from perception.image_tracks import BALANCED_RIG, WideSnapshot, dimensions
from perception.surround_fusion import HEIGHT, optics
from perception.vehicle_mask import Box
from training.surround_sensor import Body


@dataclass(frozen=True)
class Size:
    length: float
    width: float
    height: float


SEDAN = Size(4.43, 1.80, 1.50)
COMPACT = Size(3.90, 1.72, 1.43)
LARGE = Size(5.10, 2.00, 1.85)
# Follower, blocker, third vehicle. No size or profile is given to the observer.
SIZES = {"standard": (SEDAN, SEDAN, SEDAN), "small_behind": (COMPACT, LARGE, SEDAN),
         "large_behind": (LARGE, COMPACT, SEDAN)}
# Final velocity change in m/s for the follower and the blocker.
CHANGES = {"steady": (0., 0.), "accelerate": (1.2, 1.2), "brake": (-1.2, -1.2),
           "fall_back": (-1.65, 0.)}
ONSET = 3.3
RAMP = 1.5


def displacement(t, delta_v):
    """Integrated linear speed ramp. Preserve position and speed at both boundaries."""
    elapsed = max(0., t-ONSET)
    return delta_v*(elapsed**2/(2*RAMP) if elapsed < RAMP else elapsed-RAMP/2)


def trajectory(original, headings, scene, sizes, profile):
    """Shift along the local road tangent of the original follower on each bend."""
    result = {}
    for tick in range(0, 720, 6):
        angle = radians(headings[scene, tick, 3])
        result[scene, tick] = {}
        for actor, p in original[scene, tick].items():
            spec = SIZES[sizes][actor-3]
            delta = displacement(tick/60, CHANGES[profile][actor-3]) if actor < 5 else 0.
            x, y = p.x+delta*cos(angle), p.y+delta*sin(angle)
            previous = result[scene, tick-6][actor] if tick else None
            vx, vy = (10*(x-previous.x), 10*(y-previous.y)) if tick else (0., 0.)
            result[scene, tick][actor] = Body(x, y, vx, vy, spec.length, spec.width)
    return result


def replacement_path(original, headings, scene):
    """Two identical sedans exchange longitudinal order without disappearing.

    Approximate the Unity clone challenge in the original follower's road
    frame. The departing car stays behind ego, the trailing car passes it.
    """
    path, angles = {}, dict(headings)
    side = copysign(3.6, original[scene, 198][3].y)
    for tick in range(0, 720, 6):
        t = tick/60
        turn = min(1., max(0., (t-3.3)/3))
        across = -side*turn**2*(3-2*turn)
        elapsed = max(0., t-4.45)
        ramp = min(elapsed, 2.15)
        slow = -6.4*ramp/2.15
        longitudinal = slow*(elapsed-ramp/2)
        following = -5.65+displacement(t-2.6, -1.65)
        leader = original[scene, tick][4]
        source = original[scene, tick][3]
        bearing = headings[scene, tick, 3]
        c, s = cos(radians(bearing)), sin(radians(bearing))
        path[scene, tick] = {4: leader}
        for key, dx, dy in ((3, longitudinal, across), (5, following, 0.)):
            x, y = source.x+c*dx-s*dy, source.y+s*dx+c*dy
            prior = path[scene, tick-6][key] if tick else None
            vx, vy = (10*(x-prior.x), 10*(y-prior.y)) if tick else (0., 0.)
            path[scene, tick][key] = Body(x, y, vx, vy)
            yaw = degrees(atan2(-side*2*turn*(1-turn), 18+slow)) if key == 3 else 0.
            angles[scene, tick, key] = bearing+yaw
    return path, angles


def pose_at(path, headings, scene, tick):
    """Interpolate within the sample interval. Use the final segment for the last 5 ticks."""
    lower = min(tick-tick % 6, 708)
    upper = lower+6
    u = (tick-lower)/6
    result = {}
    for key, p in path[scene, lower].items():
        q = path[scene, upper][key]
        first, last = headings[scene, lower, key], headings[scene, upper, key]
        yaw = first+u*((last-first+180) % 360-180)
        result[key] = (Body(p.x+u*(q.x-p.x), p.y+u*(q.y-p.y), q.vx, q.vy, p.length, p.width), yaw)
    return result


def _project(image, vehicle, height):
    """Clip an oriented 3D cuboid against the near plane before projection."""
    p, angle = vehicle
    u, v = cos(radians(angle)), sin(radians(angle))
    ox, oy, yaw, f = optics(image)
    c, s = cos(yaw), sin(yaw)
    w, h = dimensions(image)
    corners = []
    for a, b in product((-p.length/2, p.length/2), (-p.width/2, p.width/2)):
        dx, dy = p.x+a*u-b*v-ox, p.y+a*v+b*u-oy
        corners.append((c*dx+s*dy, c*dy-s*dx))
    near = .3
    front = [(z, x) for z, x in corners if z >= near]
    for i, j in ((0, 1), (0, 2), (1, 3), (2, 3)):
        (z, x), (r, y) = corners[i], corners[j]
        if (z >= near) != (r >= near):
            front.append((near, x+(y-x)*(near-z)/(r-z)))
    if not front:
        return None
    pixels = [(w/2+f*x/z, h/2+f*(HEIGHT-high)/z) for z, x in front for high in (0., height)]
    return cv2.convexHull(np.rint(pixels).astype(np.int32))


def foreground_boxes(mask, *, view, raw_front=False):
    """Reject a stepped roof without using the instance labels.

    A single projected cuboid is convex. A concave upper edge suggests
    different roofs in one component. Allow one pixel for rounding.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    boxes = []
    rejected = 0
    for i in range(1, n):
        x, y, width, height, count = map(int, stats[i])
        if count < 6:
            continue
        if raw_front or view != "front" or not _stepped_roof(labels[y:y+height, x:x+width] == i):
            boxes.append(asdict(Box(x, y, x+width, y+height, 1.)))
        else:
            rejected += 1
    return sorted(boxes, key=lambda b: (b["x0"], b["y0"])), rejected


def _stepped_roof(mask):
    # Keep rear/side merged silhouettes for the passing observer's
    # blocker and separation checks. The front view lacks that history.
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(contours[0])
    return any(y < mask.shape[0]/2 and cv2.pointPolygonTest(hull, (x, y), True) > 1.
               for x, y in contours[0][:, 0].tolist())


def synthetic_image(view, poses, sizes, *, raw_front=False):
    """Depth-order silhouettes by center distance. Emit only anonymous foreground boxes.

    The separate instance raster is for evaluation. Overlapping silhouettes
    can contribute at most one detection, regardless of their true owners.
    """
    image = WideSnapshot(view, 0, True, (), 0, calibration=BALANCED_RIG)
    w, h = dimensions(image)
    ox, oy, _, _ = optics(image)
    raster = np.zeros((h, w), np.uint8)
    area = 0

    def distance(key):
        body = poses[key][0]
        return hypot(body.x-ox, body.y-oy)

    for actor in sorted(poses, key=distance, reverse=True):
        polygon = _project(image, poses[actor], SIZES[sizes][actor-3].height)
        if polygon is not None:
            cv2.fillConvexPoly(raster, polygon, actor)
            if actor == 3 and view == "rear":
                area = int(np.count_nonzero(raster == 3))
    boxes, rejected = foreground_boxes((raster > 0).astype(np.uint8), view=view, raw_front=raw_front)
    fraction = np.count_nonzero(raster == 3)/area if area else None
    return {"boxes": boxes, "rejected": rejected}, raster, fraction
