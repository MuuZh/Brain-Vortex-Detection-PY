"""Phase-field operators on the flat cortical grid.

``edge_field`` turns one frame of wrapped phase into the unit phase-flow field (the direction of -grad phase) and
its vorticity (curl of the unit field). ``annular`` grows a ring around a candidate centre until the flow stops
rotating around it, which gives the spiral radius.
"""
from dataclasses import dataclass
import numpy as np


def wrap(value):
    return (value + np.pi) % (2 * np.pi) - np.pi


@dataclass(frozen=True)
class Boundary:
    """Ring-growth rule: the mean signed tangential component of the unit flow in each 1-pixel ring must be at
    least cos(angle_degrees); growth stops after ``persistence`` failing rings, when fewer than
    ``support_fraction`` of the ring (overall and in 6 of 8 sectors) lies on the cortex, or at ``max_radius``."""
    angle_degrees: float = 45.
    width: float = 1.
    persistence: int = 2
    support_fraction: float = .75
    inner_radius: float = 1.5
    max_radius: float = 100.


def edge_field(phase):
    """Unit phase-flow field and its curl from one frame (rows, columns) of wrapped phase.

    The phase gradient at a pixel is the mean of the wrapped differences on its two adjacent edges along each axis.
    Returns gx, gy, magnitude, nx, ny (unit vector along -grad phase), angle (direction of n) and curl.
    """
    ex = wrap(phase[:, 1:] - phase[:, :-1])
    ey = wrap(phase[1:, :] - phase[:-1, :])
    gx, gy = np.full(phase.shape, np.nan), np.full(phase.shape, np.nan)
    gx[:, 1:-1] = (ex[:, 1:] + ex[:, :-1]) / 2
    gy[1:-1, :] = (ey[1:, :] + ey[:-1, :]) / 2
    magnitude = np.hypot(gx, gy)
    valid = np.isfinite(magnitude) & (magnitude > np.finfo(float).eps * 64)
    nx, ny = np.full(phase.shape, np.nan), np.full(phase.shape, np.nan)
    np.divide(-gx, magnitude, out=nx, where=valid)
    np.divide(-gy, magnitude, out=ny, where=valid)
    return dict(gx=gx, gy=gy, magnitude=magnitude, nx=nx, ny=ny,
                angle=np.angle(nx + 1j * ny), curl=np.gradient(ny, axis=1) - np.gradient(nx, axis=0))


def annular(center, field, sign, spec=Boundary(), return_pixels=False):
    """Radius of the rotating region around ``center`` (x, y) with rotation ``sign`` (+1 or -1).

    Stops after sustained directional failure, keeping support censoring explicit. Returns a dict with radius
    (0 when unresolved), footprint_area, stop_reason and the per-ring evidence.
    """
    cx, cy = map(float, center)
    assert np.isfinite([cx, cy]).all() and sign in [-1, 1]
    h, w = field['angle'].shape
    threshold = float(np.cos(np.deg2rad(spec.angle_degrees)))
    radii = np.arange(spec.inner_radius + spec.width, spec.max_radius + spec.width, spec.width)
    radii[-1] = min(radii[-1], spec.max_radius)
    radii = np.unique(radii[radii <= spec.max_radius])
    required_sectors = int(np.ceil(8 * spec.support_fraction))
    chosen_radius, reason, evidence, failures = 0., 'unresolved', [], 0
    used = 0
    for bound in [12., 24., 48., spec.max_radius]:
        bound = min(bound, spec.max_radius)
        x0, x1 = int(np.floor(cx - bound - 1)), int(np.ceil(cx + bound + 2))
        y0, y1 = int(np.floor(cy - bound - 1)), int(np.ceil(cy + bound + 2))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx, dy = xx - cx, yy - cy
        distance = np.hypot(dx, dy)
        inside = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        angle = np.full(distance.shape, np.nan)
        angle[inside] = field['angle'][yy[inside], xx[inside]]
        available = np.isfinite(angle)
        radial = np.arctan2(dy, dx)
        projection = sign * np.sin(angle - radial)
        sector = np.minimum(np.floor((radial + np.pi) / (np.pi / 4)).astype(int), 7)
        local_radii = radii[radii <= bound]
        done = False
        for index in range(used, len(local_radii)):
            radius = float(local_radii[index])
            previous = spec.inner_radius if index == 0 else float(local_radii[index - 1])
            ring = (distance > previous) & (distance <= radius)
            n = int(ring.sum())
            supported = ring & available
            count = int(supported.sum())
            denominator = np.bincount(sector[ring], minlength=8)
            numerator = np.bincount(sector[supported], minlength=8)
            sector_fraction = np.divide(numerator, denominator, out=np.zeros(8), where=denominator > 0)
            coverage = count / n if n else 0.
            sectors = int((sector_fraction >= spec.support_fraction).sum())
            support_ok = coverage >= spec.support_fraction and sectors >= required_sectors
            mean = float(np.mean(projection[supported])) if count else np.nan
            direction_ok = np.isfinite(mean) and mean >= threshold
            evidence.append(dict(radius=radius, geometric_pixels=n, valid_pixels=count,
                                 coverage=coverage, sectors_supported=sectors, mean_signed_tangent=mean,
                                 threshold=threshold, support_ok=support_ok, direction_ok=bool(direction_ok)))
            if not support_ok:
                reason = 'support_censored' if chosen_radius else 'unresolved_support'
                done = True
                break
            if direction_ok:
                failures = 0
                chosen_radius = radius
            else:
                failures += 1
                if failures >= spec.persistence:
                    reason = 'direction_boundary' if chosen_radius else 'unresolved_rotation'
                    done = True
                    break
        used = len(local_radii)
        if done or bound >= spec.max_radius:
            if not done:
                reason = 'radius_censored' if chosen_radius else 'unresolved_rotation'
            break
    inner = distance <= spec.inner_radius
    qualified = available & (projection >= threshold)
    support = available
    mask = (distance <= chosen_radius) & support & (qualified | inner) if chosen_radius else np.zeros(distance.shape, bool)
    area = int(mask.sum())
    region_area = int(((distance <= chosen_radius) & support).sum()) if chosen_radius else 0
    result = dict(radius=chosen_radius, footprint_area=area, region_area=region_area,
                  resolved=bool(area > 0), boundary_censored=reason in ['support_censored', 'radius_censored'],
                  stop_reason=reason, stop_radius=evidence[-1]['radius'] if evidence else 0.,
                  rings_evaluated=len(evidence), rings=evidence)
    if return_pixels:
        result['pixels_y'], result['pixels_x'] = yy[mask], xx[mask]
    return result
