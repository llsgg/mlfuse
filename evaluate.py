"""Score the saved fusion images using the archived seven-metric protocol."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from fusion_metrics.fmi import analysis_fmi
from fusion_metrics.metrics import EN_function, MI_function, Qabf_function, SCD_function, SD_function, VIF_function

KEYS = ('EN', 'SD', 'MI', 'SCD', 'VIF', 'Qabf', 'FMI_pixel')
MSRS_MANIFEST = Path(__file__).resolve().parent/'discrete_source/results/per_image.csv'


def png_names(directory):
    if not directory.is_dir():
        raise ValueError('Missing image directory: ' + str(directory))
    return {p.name for p in directory.glob('*.png') if p.is_file()}


def image_pairs(vis, ir, fused, msrs):
    names = png_names(vis)
    if not names or names != png_names(ir):
        raise ValueError('Visible and infrared directories must contain matching PNG names')
    if msrs:
        with MSRS_MANIFEST.open(newline='') as f:
            order = [(int(r['index']), r['msrs_name']) for r in csv.DictReader(f)]
        if (len(order) != 361 or {i for i, _ in order} != set(range(361))
                or len(names) != 361 or names != {n for _, n in order}):
            raise ValueError('MSRS evaluation requires exactly the 361 archived test pairs')
        order.sort()
    else:
        order = list(enumerate(sorted(names)))

    outputs = png_names(fused)
    if outputs == names:
        return [(i, n, vis/n, ir/n, fused/n) for i, n in order]
    if msrs and outputs == {'fusion_%d.png' % i for i, _ in order}:
        return [(i, n, vis/n, ir/n, fused/('fusion_%d.png' % i)) for i, n in order]
    raise ValueError('Fused PNG names do not match the source pairs or the archived MSRS indices')


def score(pair):
    index, name, vis_path, ir_path, fused_path = pair
    images = []
    for path in (ir_path, vis_path, fused_path):
        with Image.open(path) as image:
            images.append(np.asarray(image.convert('L'), dtype=np.float64))
    ir, vis, fused = images
    if not ir.shape == vis.shape == fused.shape:
        raise ValueError('Image sizes differ for ' + name)
    a, b, f = [x.astype(np.int32) for x in images]
    with np.errstate(divide='ignore', invalid='ignore'):
        values = (EN_function(f), SD_function(fused), MI_function(a, b, f, 256),
                  SCD_function(ir, vis, fused), VIF_function(ir, vis, fused),
                  Qabf_function(ir, vis, fused), analysis_fmi(ir, vis, fused))
    if not np.isfinite(values).all():
        raise ValueError('Undefined image metric for ' + name)
    return (index, name, *values)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('vis', 'ir', 'fused', 'out'):
        p.add_argument('--'+flag, type=Path, required=True)
    p.add_argument('--msrs', action='store_true', help='require the 361 archived MSRS test pairs in their original order')
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    if args.workers < 1:
        p.error('--workers must be positive')
    try:
        pairs = image_pairs(args.vis, args.ir, args.fused, args.msrs)
    except ValueError as e:
        p.error(str(e))
    if args.workers == 1:
        rows = list(map(score, pairs))
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(score, pairs))
    means = {k:mean(row[j] for row in rows) for j, k in enumerate(KEYS, 2)}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'per_image.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('index', 'msrs_name' if args.msrs else 'name', *KEYS))
        writer.writerows(rows)
    report = json.dumps(means, indent=2, allow_nan=False)
    (args.out/'means.json').write_text(report+'\n')
    print('Scored %d image pairs' % len(rows))
    print(report)


if __name__ == '__main__':
    main()
