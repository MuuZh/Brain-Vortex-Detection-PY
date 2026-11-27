"""Compute the generalized phase of one hemisphere of one CIFTI scan on the flat cortical grid.

Steps (parameters from configs/preprocessing.json):
  1. read the cortical time series of the hemisphere from the CIFTI dense time series;
  2. interpolate every frame onto a regular 2-D grid on the flat fs_LR 32k surface (cubic, 2-mm spacing), keeping
     only grid points inside the cortical parcellation mask;
  3. band-pass every grid trace (0.01-0.1 Hz, 4th-order Butterworth, zero phase);
  4. spatial band-pass with a difference of Gaussians (sigma scales 29.35 and 14.93 grid units before
     down-sampling; see matphase.preprocess.spatial);
  5. Hilbert phase of every trace and generalized phase (matphase.phase.generalized_phase, sigma 4.25).

Output: <out>/<name>_phase.npy (generalized phase, float32, rows x columns x frames, NaN outside cortex) and, with
--save-hilbert, <out>/<name>_hilbert.npy and <out>/<name>_bandpass.npy.

Example:
  python scripts/compute_phase.py --cifti sub-01_task-rest.dtseries.nii --hemisphere left \
      --surface testdata/L.flat.32k_fs_LR.surf.gii --parcellation testdata/left_brain_parcellation.npy \
      --tr 2 --out results/phase --name sub-01_left
"""
import argparse
import json
from pathlib import Path

import numpy as np

from matphase.io import load_cifti, load_surface, load_parcellation, parcellation_to_mask
from matphase.preprocess import interpolate_to_grid_batch, temporal_bandpass_filter, spatial_bandpass_filter
from matphase.phase import generalized_phase

HERE = Path(__file__).resolve().parent


def bandpassed_cube(cifti, hemisphere, surface, parcellation, sampling_rate, p):
    data = load_cifti(str(cifti))
    mesh = load_surface(str(surface))
    mask = parcellation_to_mask(load_parcellation(str(parcellation)))
    box = p['grid_range_mm'][hemisphere]
    grid = interpolate_to_grid_batch(signal=data.get_full_surface_data('CORTEX_' + hemisphere.upper()),
                                     positions=mesh.vertices[:, :2], faces=None,
                                     x_range=tuple(box['x']), y_range=tuple(box['y']),
                                     downsample_rate=p['downsample_rate'], method=p['interpolation_method'],
                                     coordinate_system=p['interpolation_coordinate_system'],
                                     parcellation_mask=mask, n_jobs=1, show_progress=False)
    result = temporal_bandpass_filter(grid, sampling_rate=sampling_rate,
                                      freq_low=p['filter_low_freq_hz'], freq_high=p['filter_high_freq_hz'],
                                      filter_order=p['filter_order'], filter_method=p['filter_method'],
                                      filter_padtype=p['filter_padtype'], filter_precision=p['filter_precision'],
                                      phase_method='hilbert', demean=p['temporal_demean'], show_progress=False)
    del data, grid
    return spatial_bandpass_filter(result.bandpassed, sigma_scales=p['sigma_scales'],
                                   downsample_rate=p['downsample_rate'], mode=p['spatial_filter_mode'],
                                   show_progress=False).bandpass[:, :, :, 0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cifti', required=True, type=Path)
    ap.add_argument('--hemisphere', required=True, choices=['left', 'right'])
    ap.add_argument('--surface', required=True, type=Path, help='flat fs_LR 32k surface of the hemisphere (.surf.gii)')
    ap.add_argument('--parcellation', required=True, type=Path, help='grid parcellation mask of the hemisphere (.npy)')
    ap.add_argument('--tr', required=True, type=float, help='repetition time in seconds')
    ap.add_argument('--config', type=Path, default=HERE.parent / 'configs' / 'preprocessing.json')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--name', required=True, help='output file stem')
    ap.add_argument('--save-hilbert', action='store_true', help='also save the Hilbert phase and band-passed signal')
    args = ap.parse_args()
    p = json.loads(args.config.read_text())
    cube = bandpassed_cube(args.cifti, args.hemisphere, args.surface, args.parcellation, 1 / args.tr, p)
    hilbert, phase = generalized_phase(cube, 1 / args.tr, p['generalized_phase_sigma'])
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / (args.name + '_phase.npy'), phase)
    if args.save_hilbert:
        np.save(args.out / (args.name + '_hilbert.npy'), hilbert)
        np.save(args.out / (args.name + '_bandpass.npy'), cube.astype(np.float32))
    print(args.name, 'phase', phase.shape)


if __name__ == '__main__':
    main()
