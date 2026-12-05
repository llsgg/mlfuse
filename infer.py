"""Fuse registered grayscale pairs with either published MSRS model."""
import argparse
from pathlib import Path
import sys
import torch

def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('version', choices=('reproduction','discrete_source'))
    p.add_argument('--vis', type=Path, required=True)
    p.add_argument('--ir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--weights', type=Path)
    p.add_argument('--device', default='cpu', choices=('cpu','cuda'))
    args = p.parse_args()
    root = Path(__file__).resolve().parent / args.version
    sys.path.insert(0, str(root))
    from network import MLFNet
    from utils import load_img, _pil_gray
    weights = args.weights or root/'weights/msrs_epoch_100.pth'
    model = MLFNet().to(args.device).eval()
    model.load_state_dict(torch.load(weights, map_location=args.device)['model'], strict=True)
    if args.vis.is_file() and args.ir.is_file():
        pairs = [(args.vis,args.ir,args.vis.name)]
    else:
        names = sorted(p.name for p in args.vis.glob('*.png'))
        if not names or names != sorted(p.name for p in args.ir.glob('*.png')):
            p.error('Expected two files or two directories of identically named PNG pairs')
        pairs = [(args.vis/n,args.ir/n,n) for n in names]
    if args.out.resolve() in (args.vis.resolve(),args.ir.resolve(),pairs[0][0].parent.resolve(),pairs[0][1].parent.resolve()):
        p.error('Use a separate output directory')
    args.out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for vpath,ipath,name in pairs:
            v,i = [load_img(str(path)).to(args.device) for path in (vpath,ipath)]
            if v.shape != i.shape:
                raise ValueError('Unregistered sizes for '+name)
            y = model(v,i)[0][0].cpu()
            span = y.max() - y.min()
            y = (y-y.min())/span if span>0 else torch.zeros_like(y)
            _pil_gray(y).save(args.out/name)
if __name__=='__main__':
    main()
