"""Optimize magnet positions and angles with the original CNN and field model."""
import argparse
from pathlib import Path
from magnetopt.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coordinates', type=Path, default=ROOT / 'data/coordinates.npz')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/default')
    parser.add_argument('--epochs', type=int, default=250)
    parser.add_argument('--steps-per-epoch', type=int, default=300)
    parser.add_argument('--seed', type=int, default=118)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--lr-step-size', type=int, default=50)
    parser.add_argument('--lr-gamma', type=float, default=0.1)
    parser.add_argument('--weight-decay', type=float, default=0.0)
    args = parser.parse_args()
    if args.epochs < 1 or args.steps_per_epoch < 1:
        parser.error('epochs and steps-per-epoch must be positive.')
    from magnetopt.training import optimize
    optimize(args)


if __name__ == '__main__':
    main()
