"""Spatiotemporally continuous spiral patterns.

The curl of the unit phase flow of every frame (``edge_field``) is stacked into a rows x columns x frames volume.
Voxels with curl >= 1 (anticlockwise) or <= -1 (clockwise) are grouped into 18-connected 3-D components; components
spanning fewer than 3 pixels along either spatial axis are discarded. In each frame of a component, the core centre is
the |curl|-weighted centre of mass of the component's voxels in that frame, and the spiral radius and footprint are
found with ``annular`` as for instantaneous spirals. Frames with a resolved footprint form the observations of the
component; a component is split into separate patterns wherever a frame is missing, so that every pattern is a run of
consecutive frames. These patterns are used for trajectory measures (mean-squared displacement and rotation speed);
the identity of a pattern as one physical spiral is not validated.
"""
import numpy as np
import pandas as pd
from scipy import ndimage

from .field import edge_field, annular, Boundary


def components_3d(curl, cutoff=1., min_size=3, min_duration=1, connectivity=18):
    """Per-frame cores of the 3-D components of sign * curl >= cutoff (component, frame, centre, sign, pixels)."""
    rows, pid = [], 0
    structure = ndimage.generate_binary_structure(3, {6: 1, 18: 2, 26: 3}[connectivity])
    for sign in (1, -1):
        labels, _ = ndimage.label(sign * curl >= cutoff, structure=structure)
        for label_id, box in enumerate(ndimage.find_objects(labels), 1):
            if box is None:
                continue
            ys, xs, ts = box
            if min(ys.stop - ys.start, xs.stop - xs.start) < min_size or ts.stop - ts.start < min_duration:
                continue
            pid += 1
            volume = labels[box] == label_id
            for i, t in enumerate(range(ts.start, ts.stop)):
                local = volume[:, :, i]
                weights = np.zeros(curl.shape[:2], dtype=float)
                weights[ys, xs] = np.where(local, np.abs(curl[ys, xs, t]), 0.)
                cy, cx = ndimage.center_of_mass(weights)
                rows.append(dict(component=pid, frame=t, centre_x=cx, centre_y=cy, seed_pixels=int(local.sum()),
                                 sign=sign))
    return pd.DataFrame(rows, columns=['component', 'frame', 'centre_x', 'centre_y', 'seed_pixels', 'sign'])


def detect_continuous(phase, spec=Boundary()):
    """Continuous spiral patterns of a phase cube (rows, columns, frames).

    Returns one row per pattern frame: pattern (run of consecutive resolved frames of one component), component,
    frame, centre_x, centre_y, sign, radius, area, centroid_x, centroid_y (footprint centroid) and
    weighted_centroid_x, weighted_centroid_y (|curl|-weighted footprint centroid).
    """
    T = phase.shape[-1]
    curl = np.empty(phase.shape, float)
    fields = []
    for t in range(T):
        f = edge_field(phase[:, :, t])
        curl[:, :, t] = f['curl']
        fields.append(dict(angle=f['angle'], curl=f['curl']))
    cores = components_3d(curl).sort_values(['frame', 'component']).reset_index(drop=True)
    del curl
    rows = []
    for core in cores.itertuples(index=False):
        field = fields[int(core.frame)]
        result = annular((core.centre_x, core.centre_y), field, int(core.sign), spec, return_pixels=True)
        yy, xx = result['pixels_y'], result['pixels_x']
        if not (result['resolved'] and result['radius'] > 0 and result['footprint_area'] > 0):
            continue
        weights = np.abs(np.nan_to_num(field['curl'][yy, xx], nan=0., posinf=0., neginf=0.))
        rows.append(dict(component=int(core.component), frame=int(core.frame), centre_x=core.centre_x,
                         centre_y=core.centre_y, sign=int(core.sign), radius=result['radius'],
                         area=int(result['footprint_area']), centroid_x=float(xx.mean()), centroid_y=float(yy.mean()),
                         weighted_centroid_x=float(np.average(xx, weights=weights)) if weights.sum() else float(xx.mean()),
                         weighted_centroid_y=float(np.average(yy, weights=weights)) if weights.sum() else float(yy.mean())))
    frames = pd.DataFrame(rows, columns=['component', 'frame', 'centre_x', 'centre_y', 'sign', 'radius', 'area',
                                         'centroid_x', 'centroid_y', 'weighted_centroid_x', 'weighted_centroid_y'])
    frames = frames.sort_values(['component', 'frame']).reset_index(drop=True)
    first = frames.component.ne(frames.component.shift()) | frames.frame.diff().ne(1)
    frames.insert(0, 'pattern', first.cumsum().astype(np.int64))
    return frames
