"""Detect instantaneous spirals in every frame of a generalized-phase cube.

Input: the phase cube written by compute_phase.py; optionally an integer label grid of the same rows x columns
(-1 outside labelled cortex), for example the seven-network grid written by the manuscript-analysis repository.
Output:
  <out>/<name>_events.csv      one row per resolved spiral (frame, centre, sign, radius, area, label, centroid)
  <out>/<name>_occupancy.npy   number of frames in which each pixel lies in at least one spiral footprint
  <out>/<name>_summary.json    frames, candidates, resolved spirals, count per frame, mean size (pixels)

Example:
  python scripts/detect_spirals.py --phase results/phase/sub-01_left_phase.npy --out results/spirals --name sub-01_left
"""
import argparse
import json
from pathlib import Path

import numpy as np

from matphase.detect import detect_scan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--phase', required=True, type=Path)
    ap.add_argument('--labels', type=Path, help='optional integer label grid (.npy), -1 outside labelled cortex')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--name', required=True)
    args = ap.parse_args()
    phase = np.load(args.phase, mmap_mode='r')
    labels = np.load(args.labels) if args.labels else None
    events, occupancy, candidates = detect_scan(phase, labels)
    args.out.mkdir(parents=True, exist_ok=True)
    events.to_csv(args.out / (args.name + '_events.csv'), index=False)
    np.save(args.out / (args.name + '_occupancy.npy'), occupancy)
    T = phase.shape[-1]
    summary = dict(frames=T, candidates=int(candidates), resolved=len(events),
                   count_per_frame=len(events) / T, mean_size_pixels=float(events.area.mean()))
    (args.out / (args.name + '_summary.json')).write_text(json.dumps(summary, indent=2) + '\n')
    print(args.name, summary)


if __name__ == '__main__':
    main()
