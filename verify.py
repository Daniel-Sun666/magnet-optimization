"""Verify the reference result or a result produced by train.py; no GPU required."""
import argparse
import json
from pathlib import Path
from magnetopt.evaluate import ROOT, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coordinates', type=Path, default=ROOT / 'data/coordinates.npz')
    parser.add_argument('--result', type=Path, default=ROOT / 'results/reference/best_result.npz')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check-reference', action='store_true', help='Check against published metrics.')
    args = parser.parse_args()
    metrics = evaluate(args.coordinates, args.result)
    for name, values in metrics.items():
        print(f"{name}: {values['ppm']:.6f} ppm, mean Bx = {values['mean_bx_T'] * 1000:.6f} mT")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, indent=2) + '\n', encoding='utf-8')
    if args.check_reference:
        expected = json.loads((ROOT / 'results/reference/metrics.json').read_text(encoding='utf-8'))
        for case in ('initial', 'optimized'):
            for key, tolerance in [('ppm', 0.5), ('mean_bx_T', 1e-7)]:
                if abs(metrics[case][key] - expected[case][key]) > tolerance:
                    raise SystemExit(f'Reference check failed: {case}.{key}')
            if metrics[case]['sample_count'] != expected[case]['sample_count']:
                raise SystemExit('Reference check failed: sample count')
        print('Reference check passed.')


if __name__ == '__main__':
    main()
