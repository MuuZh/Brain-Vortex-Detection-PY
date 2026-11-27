"""Instantaneous (frame-wise) spiral detection.

For every frame:
  1. ``edge_field`` gives the unit phase-flow field and its curl;
  2. candidate centres are the geometric centres of 8-connected regions with curl >= 1 (anticlockwise, sign +1)
     or curl <= -1 (clockwise, sign -1)  -> ``region_centres``;
  3. each centre gets the radius of its rotating region from ``annular``; centres with radius 0 are dropped
     -> ``centre_radii``;
  4. the footprint of a spiral is the set of cortical pixels within its radius whose flow is within 45 degrees of
     the rotation direction (all pixels within 1.5 pixels are kept); this gives its area, its curl-weighted centroid
     and, when a label grid is given, the label covering at least half of its labelled pixels -> ``footprints``.

``detect_scan`` runs these steps on a whole scan and also returns the occupancy count (number of frames in which
each pixel lies in at least one footprint).
"""
import numpy as np
import pandas as pd
from scipy import ndimage

from .field import edge_field, annular, Boundary


def region_centres(curl, cutoff=1.):
    """Unweighted centres (x, y, sign) of 8-connected regions with sign * curl >= cutoff."""
    centres = []
    for sign in (1, -1):
        labels, n = ndimage.label(sign * curl >= cutoff, structure=np.ones((3, 3), bool))
        if n:
            yy, xx = np.nonzero(labels)
            group = labels[yy, xx]
            weights = np.ones(len(xx))
            mass = np.bincount(group, weights)[1:]
            cx = np.bincount(group, weights * xx)[1:] / mass
            cy = np.bincount(group, weights * yy)[1:] / mass
            centres.extend(zip(cx, cy, [sign] * n))
    return centres


def centre_radii(centres, field, spec=Boundary()):
    """Array (n, 4) of x, y, sign, radius for the centres with a resolved (positive) radius."""
    result = []
    for x, y, sign in centres:
        radius = annular((x, y), field, sign, spec)['radius']
        if radius > 0:
            result.append((x, y, sign, radius))
    return np.asarray(result, float).reshape(-1, 4)


def footprints(events, field, labels, union, n_labels=7):
    """Footprint area, majority label (-1 if none), curl-weighted centroid x and y of each event.

    events: (n, 4) array from ``centre_radii``; labels: integer grid with -1 outside labelled cortex;
    union: boolean grid, set True on every footprint pixel (updated in place).
    Events are grouped by bounding-box size so that the pixel test is vectorized.
    """
    output = np.empty((len(events), 4), float)
    shape = labels.shape
    for width in np.unique(np.ceil(events[:, 3]).astype(int) + 1):
        ids = np.flatnonzero(np.ceil(events[:, 3]).astype(int) + 1 == width)
        for part in np.array_split(ids, max(1, int(np.ceil(len(ids) * (2 * width + 1) ** 2 / 150000)))):
            cx, cy, sign, r = events[part].T[:, :, None]
            off = np.arange(-width, width + 1)
            oy, ox = np.meshgrid(off, off, indexing='ij')
            xx = np.floor(cx).astype(int) + ox.ravel()
            yy = np.floor(cy).astype(int) + oy.ravel()
            dx, dy = xx - cx, yy - cy
            dist = np.hypot(dx, dy)
            good = (xx >= 0) & (xx < shape[1]) & (yy >= 0) & (yy < shape[0])
            np.clip(xx, 0, shape[1] - 1, out=xx)
            np.clip(yy, 0, shape[0] - 1, out=yy)
            angle = field['angle'][yy, xx]
            proj = sign * np.sin(angle - np.arctan2(dy, dx))
            mask = good & np.isfinite(angle) & (dist <= r) & ((proj >= np.cos(np.pi / 4)) | (dist <= 1.5))
            i, j = np.nonzero(mask)
            y, x = yy[i, j], xx[i, j]
            union[y, x] = True
            area = np.bincount(i, minlength=len(part))
            assert (area > 0).all()
            lab = labels[y, x]
            valid = lab >= 0
            tally = np.bincount(i[valid] * n_labels + lab[valid], minlength=len(part) * n_labels).reshape(-1, n_labels)
            best = tally.argmax(axis=1)
            assigned = np.where((tally.sum(1) > 0) & (2 * tally.max(1) >= tally.sum(1)), best, -1)
            w = np.nan_to_num(np.abs(field['curl'][y, x]), nan=0., posinf=0., neginf=0.)
            den = np.bincount(i, w, minlength=len(part))
            xy = []
            for v in [x, y]:
                xy.append(np.divide(np.bincount(i, w * v, minlength=len(part)), den,
                                    out=np.bincount(i, v, minlength=len(part)) / area, where=den > 0))
            output[part] = np.column_stack([area, assigned, *xy])
    return output


def detect_scan(phase, labels=None, n_labels=7, cutoff=1., spec=Boundary()):
    """Detect instantaneous spirals in every frame of a phase cube (rows, columns, frames).

    labels: optional integer grid (rows, columns), -1 outside labelled cortex (e.g. the seven Schaefer networks).
    Returns (events, occupancy, n_candidates):
      events     DataFrame, one row per resolved spiral: frame, centre_x, centre_y, sign, radius, area,
                 label, centroid_x, centroid_y (curl-weighted centroid of the footprint);
      occupancy  uint16 grid, number of frames in which each pixel lies in at least one footprint;
      n_candidates  number of curl regions before the radius test.
    """
    h, w, T = phase.shape
    if labels is None:
        labels = np.full((h, w), -1, np.int16)
    occupancy = np.zeros((h, w), np.uint16)
    rows, n_candidates = [], 0
    for t in range(T):
        field = edge_field(phase[:, :, t])
        centres = region_centres(field['curl'], cutoff)
        n_candidates += len(centres)
        events = centre_radii(centres, field, spec)
        union = np.zeros((h, w), bool)
        result = footprints(events, field, labels, union, n_labels)
        occupancy += union
        rows.append(pd.DataFrame(dict(frame=t, centre_x=events[:, 0], centre_y=events[:, 1],
                                      sign=events[:, 2].astype(int), radius=events[:, 3], area=result[:, 0],
                                      label=result[:, 1].astype(int), centroid_x=result[:, 2],
                                      centroid_y=result[:, 3])))
    return pd.concat(rows, ignore_index=True), occupancy, n_candidates
