# Brain-Vortex-Detection-PY

Generalized phase and instantaneous spiral detection for cortical fMRI.

This repository contains the general-purpose part of the analysis pipeline of the psychedelic cortical spiral study:
it turns the cortical BOLD signal of one hemisphere into a phase field on a flat 2-D grid and detects rotating
(spiral) patterns of that phase field frame by frame. The study-specific measures, statistics and figures are in
[psychedelic-spiral-manuscript-analysis](https://github.com/MuuZh/psychedelic-spiral-manuscript-analysis); the
individual functional gradients are in [cortex-gradient-computation](https://github.com/MuuZh/cortex-gradient-computation).

## Contents

```
src/matphase/
  io/          CIFTI dense time series, GIFTI surfaces, grid parcellation masks
  preprocess/  interpolation onto the flat grid, temporal band-pass with Hilbert phase, spatial difference of Gaussians
  phase/       generalized phase (spatially smoothed catch-up correction of the Hilbert phase)
  detect/      phase-field operators (phase gradient, unit flow, curl, ring growth), frame-wise spiral detection and
               spatiotemporally continuous spiral patterns
scripts/
  compute_phase.py    CIFTI scan + hemisphere -> generalized-phase cube
  detect_spirals.py   phase cube -> spirals of every frame and the occupancy map
configs/preprocessing.json   parameters used in the study
testdata/                    flat fs_LR 32k surfaces (L, R) and the cortical masks of the flat grid (left, right)
```

## Installation

Python 3.11 or newer.

```bash
git clone https://github.com/MuuZh/Brain-Vortex-Detection-PY.git
cd Brain-Vortex-Detection-PY
pip install -r requirements.txt     # exact versions used in the study (optional)
pip install -e .
```

## Input data

* A CIFTI dense time series in fs_LR 32k space (`*.dtseries.nii`, 91,282 grayordinates, as produced by the HCP
  minimal preprocessing pipelines), with its repetition time (TR). The study used TR = 2 s.
* The flat fs_LR 32k surface of each hemisphere and the cortical mask of the flat grid; both are in `testdata/`.

## Step 1: generalized phase (`scripts/compute_phase.py`)

One call per scan and hemisphere:

```bash
python scripts/compute_phase.py --cifti sub-01_ses-drug.dtseries.nii --hemisphere left \
    --surface testdata/L.flat.32k_fs_LR.surf.gii --parcellation testdata/left_brain_parcellation.npy \
    --tr 2 --out results/phase --name sub-01_drug_left
```

What it does (parameters in `configs/preprocessing.json`):

1. Interpolates each frame of the hemisphere's cortical time series onto a regular grid on the flat surface (cubic
   interpolation, 2-mm grid; left x -250..250 mm, y -150..200 mm; right x -270..230 mm, y -180..170 mm); grid points
   outside the cortical mask are NaN.
2. Band-passes every grid trace between 0.01 and 0.1 Hz (4th-order Butterworth, zero phase, `sosfiltfilt`).
3. Applies a spatial band-pass by a difference of Gaussians (`sigma_scales` 29.35 and 14.93, before the 2x
   down-sampling of the grid).
4. Takes the Hilbert phase of every trace and corrects it into a generalized phase: the unwrapped Hilbert phase is
   replaced by a monotonic catch-up curve through its successive record highs (PCHIP), the correction is smoothed
   over space with a Gaussian of 4.25 grid points, and the smoothed correction is added to the Hilbert phase
   (`matphase.phase.generalized_phase`).

Output: `results/phase/sub-01_drug_left_phase.npy`, a float32 array of shape (rows, columns, frames) in radians
(175 x 251 x frames for either hemisphere), NaN outside the cortex. `--save-hilbert` also writes the Hilbert phase and the
band-passed signal. Run time is about 2 minutes per scan and hemisphere (240 frames) and peak memory below 1 GB.

## Step 2: frame-wise spirals (`scripts/detect_spirals.py`)

```bash
python scripts/detect_spirals.py --phase results/phase/sub-01_drug_left_phase.npy \
    --out results/spirals --name sub-01_drug_left [--labels network_grid.npy]
```

For every frame (`matphase.detect.detect_scan`):

1. **Phase flow and curl.** The phase gradient at each grid point is the mean of the wrapped phase differences on
   its two adjacent edges along each axis; the unit flow is the direction of minus the gradient; the curl of the unit
   flow is the vorticity.
2. **Candidate centres.** Regions of 8-connected grid points with curl >= 1 (anticlockwise) or curl <= -1
   (clockwise); the centre of each region is its geometric centroid.
3. **Spiral radius.** Rings of 1-pixel width are grown around the centre from radius 2.5 pixels on. A ring passes
   when at least 75% of it (overall and in 6 of its 8 sectors) lies on the cortex and the mean signed tangential
   component of the unit flow is at least cos 45 degrees; growth stops after two failing rings, at the cortical
   border or at 100 pixels. The radius is the last passing ring; centres with no passing ring are discarded.
4. **Footprint.** The grid points within the radius whose flow is within 45 degrees of the rotation direction (plus
   all points within 1.5 pixels of the centre). Its size is the number of points (one point = 4 mm^2); its centroid
   is weighted by |curl|. With `--labels`, each spiral also gets the label that covers at least half of its labelled
   footprint (used for the network-resolved measures of the study).

Outputs:

| file | content |
|---|---|
| `<name>_events.csv` | one row per spiral: frame, centre_x, centre_y (grid columns and rows), sign (+1 anticlockwise, -1 clockwise), radius, area (grid points), label, centroid_x, centroid_y |
| `<name>_occupancy.npy` | number of frames in which each grid point lies in at least one footprint |
| `<name>_summary.json` | frames, candidates, resolved spirals, spirals per frame, mean size |

Detection takes a few seconds per scan and hemisphere.

## Continuous spiral patterns (`matphase.detect.detect_continuous`)

For trajectory measures, spirals are also followed through time: the curl volume (rows x columns x frames) is
thresholded at |curl| >= 1 and grouped into 18-connected 3-D components (components spanning fewer than 3 pixels
along either spatial axis are discarded); in each frame of a component the core centre is the |curl|-weighted centre
of mass of its voxels, and the radius and footprint come from the same ring growth as above. Frames with a resolved
footprint form the observations of the component, which is split into patterns wherever a frame is missing. The
output has one row per pattern frame (pattern, component, frame, centre, sign, radius, area, centroid, curl-weighted
centroid). The identity of a pattern as one physical spiral is not validated. The analysis repository uses these
patterns for the mean-squared-displacement exponent and the rotation speed.

## Python use

```python
import numpy as np
from matphase.detect import detect_scan, detect_continuous

phase = np.load('results/phase/sub-01_drug_left_phase.npy')
events, occupancy, n_candidates = detect_scan(phase)          # optional: detect_scan(phase, label_grid)
print(len(events) / phase.shape[-1], 'spirals per frame')
patterns = detect_continuous(phase)
```

## Place in the study pipeline

```
CIFTI scan --(this repository, step 1)--> phase cube --(this repository, step 2 via the analysis repository)--> spirals
          \--(cortex-gradient-computation)--> individual gradients
                                  all of the above --(psychedelic-spiral-manuscript-analysis)--> measures, statistics, figures
```

The analysis repository calls `matphase.detect.detect_scan` itself, with the seven-network grid of the Schaefer
atlas, so step 2 above is only needed when spirals are wanted without the study's measures. The complete,
step-by-step pipeline of the study is described in the README of
[psychedelic-spiral-manuscript-analysis](https://github.com/MuuZh/psychedelic-spiral-manuscript-analysis).

## License

MIT (see `LICENSE`).
