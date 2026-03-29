# YOLOv5 structured channel pruning (BN-scale / Network Slimming style)
# Depends on torch-pruning for dependency-aware channel removal.
#
# Usage:
#   python utils/channel_prune.py --weights runs/train/exp/weights/best.pt --pruning-ratio 0.3 --save weights/pruned.pt
# Finetune:
#   python train.py --data data.yaml --weights weights/pruned.pt --cfg models/yolov5s.yaml --img 640
#   (cfg is ignored for pruned checkpoints; dataset nc must match the pruned model.)

from __future__ import annotations

import argparse
import sys
from pathlib import Path

FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn

from utils.general import LOGGER, colorstr, print_args
from utils.torch_utils import de_parallel, model_info, select_device


def _require_torch_pruning():
    try:
        import torch_pruning as tp  # noqa: F401
    except ImportError as e:
        raise ImportError(
            'Please install: pip install torch-pruning>=1.3.0'
        ) from e
    return __import__('torch_pruning', fromlist=['torch_pruning'])


def load_model(weights: str, device: torch.device):
    """Load YOLOv5 checkpoint (uses EMA weights if present)."""
    ckpt = torch.load(weights, map_location='cpu')
    model = (ckpt.get('ema') or ckpt['model']).float()
    if isinstance(model, nn.parallel.DataParallel):
        model = de_parallel(model)
    model = model.to(device)
    return model, ckpt


def prune_model(
    model,
    device: torch.device,
    imgsz: int,
    pruning_ratio: float,
    iterative_steps: int,
    round_to: int,
    global_pruning: bool,
    tp,
):
    """Apply BN-scale structured pruning; Detect head is excluded (output dim fixed)."""
    model.train()
    example_inputs = torch.randn(1, 3, imgsz, imgsz, device=device)

    ignored = list(model.model[-1].modules())

    importance = tp.importance.BNScaleImportance()

    pruner = tp.pruner.BNScalePruner(
        model,
        example_inputs,
        importance=importance,
        pruning_ratio=pruning_ratio,
        iterative_steps=iterative_steps,
        global_pruning=global_pruning,
        ignored_layers=ignored,
        round_to=round_to,
    )

    for _ in range(iterative_steps):
        pruner.step()

    with torch.no_grad():
        _ = model(example_inputs)
    LOGGER.info(f"{colorstr('prune:')} forward pass OK after structured pruning")


def parse_opt():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', type=str, required=True, help='trained .pt checkpoint (best.pt / last.pt)')
    p.add_argument('--device', default='', help='cuda device, i.e. 0, or cpu')
    p.add_argument('--imgsz', type=int, default=640, help='trace input size (multiple of max stride)')
    p.add_argument('--pruning-ratio', type=float, default=0.3, help='approx. fraction of channels to remove')
    p.add_argument('--round-to', type=int, default=8, help='round channels to multiple (e.g. 8 for accelerators)')
    p.add_argument('--iterative-steps', type=int, default=1, help='iterative pruning steps (see torch-pruning)')
    p.add_argument('--global-pruning', action='store_true', help='global channel ranking across layers')
    p.add_argument('--save', type=str, default='weights/pruned.pt', help='output checkpoint path')
    return p.parse_args()


def main(opt):
    print_args(vars(opt))
    tp = _require_torch_pruning()
    device = select_device(opt.device)

    model, ckpt = load_model(opt.weights, device)
    LOGGER.info(f"{colorstr('prune:')} loaded {opt.weights}")

    n_before = sum(x.numel() for x in model.parameters())
    prune_model(
        model,
        device,
        opt.imgsz,
        opt.pruning_ratio,
        opt.iterative_steps,
        opt.round_to,
        opt.global_pruning,
        tp,
    )
    n_after = sum(x.numel() for x in model.parameters())
    if n_before:
        LOGGER.info(
            f"{colorstr('prune:')} parameters {n_before} -> {n_after} "
            f"({100 * (1 - n_after / n_before):.1f}% reduction)"
        )
    else:
        LOGGER.info(f"{colorstr('prune:')} parameters {n_before} -> {n_after}")

    model = de_parallel(model).half()
    model_info(model, verbose=False, img_size=opt.imgsz)

    out = {
        'epoch': ckpt.get('epoch', -1),
        'best_fitness': ckpt.get('best_fitness', 0.0),
        'model': model,
        'ema': None,
        'updates': None,
        'optimizer': None,
        'train_args': ckpt.get('opt'),
        'pruned': True,
        'pruning_ratio': opt.pruning_ratio,
        'iterative_steps': opt.iterative_steps,
        'round_to': opt.round_to,
        'global_pruning': opt.global_pruning,
    }

    save_path = Path(opt.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, save_path)
    LOGGER.info(f"{colorstr('prune:')} saved to {save_path.resolve()}")
    LOGGER.info('Finetune with: python train.py --data <data.yaml> --weights %s --img %d' % (save_path, opt.imgsz))


if __name__ == '__main__':
    main(parse_opt())
