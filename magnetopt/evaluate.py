"""Independent CPU evaluation of the published dipole model (NumPy float64)."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_coordinates(path):
    with np.load(path, allow_pickle=False) as data:
        main = data['main_coordinates_m'].copy()
        shim = data['shim_coordinates_m'].copy()
    if main.shape != (726, 3) or shim.shape != (50, 3):
        raise ValueError('Expected 726 main magnets and 50 shim magnets.')
    if not np.isfinite(main).all() or not np.isfinite(shim).all():
        raise ValueError('Coordinates must be finite.')
    return main, shim


def load_result(path):
    with np.load(path, allow_pickle=False) as data:
        moves = data['moves_m'].copy()
        angles = data['angles_rad'].copy()
    if moves.shape != (776, 3) or angles.shape != (776, 1):
        raise ValueError('Expected moves_m (776, 3) and angles_rad (776, 1).')
    if not np.isfinite(moves).all() or not np.isfinite(angles).all():
        raise ValueError('Moves and angles must be finite.')
    return moves, angles


def spherical_points():
    axis = np.linspace(-0.1, 0.1, 51)
    x, y, z = np.meshgrid(axis, axis, axis)
    i, j, k = np.indices((51, 51, 51))
    mask = (i - 25)**2 + (j - 25)**2 + (k - 25)**2 <= 25**2
    return np.stack([x, y, z], axis=-1)[mask]


def calculate_bx(coordinates, angles, lengths, points):
    coordinates = np.asarray(coordinates, dtype=np.float64)
    angles = np.asarray(angles, dtype=np.float64).reshape(-1)
    theta = 2 * np.arctan(coordinates[:, 1] / (coordinates[:, 0] + 1e-10))
    theta = np.where(theta < 0, theta + 2 * np.pi, theta) + angles
    dipoles = np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], axis=1)
    bx = np.zeros(len(points), dtype=np.float64)
    for start in range(0, len(coordinates), 16):
        # Keep the coordinate convention used in the original implementation.
        r = coordinates[start:start + 16, None, :] + points[None, :, :]
        r2 = np.sum(r * r, axis=-1)
        if np.any(r2 == 0):
            raise ValueError('A sampling point coincides with a dipole.')
        moment = dipoles[start:start + 16]
        dot = np.sum(r * moment[:, None, :], axis=-1)
        contribution = 3 * dot * r[:, :, 0] / r2**2.5 - moment[:, 0, None] / r2**1.5
        strength = 1.47 * lengths[start:start + 16]**3 / (4 * np.pi)
        bx += np.sum(contribution * strength[:, None], axis=0)
    return bx


def field_metrics(bx):
    values = np.abs(bx)
    if not np.isfinite(values).all() or values.mean() == 0:
        raise ValueError('The evaluated field must be finite and have nonzero mean.')
    return {
        'mean_bx_T': float(np.mean(bx)),
        'mean_abs_bx_T': float(values.mean()),
        'max_abs_bx_T': float(values.max()),
        'min_abs_bx_T': float(values.min()),
        'peak_to_peak_T': float(values.max() - values.min()),
        'ppm': float((values.max() - values.min()) / values.mean() * 1e6),
        'sample_count': len(values),
    }


def evaluate(coordinates_path, result_path):
    main, shim = load_coordinates(coordinates_path)
    moves, angles = load_result(result_path)
    coordinates = np.concatenate([main, shim]).astype(np.float64)
    lengths = np.r_[np.full(726, 0.0254), np.full(50, 0.02)]
    points = spherical_points()
    initial = calculate_bx(coordinates, np.zeros(776), lengths, points)
    final = calculate_bx(coordinates + moves, angles, lengths, points)
    return {'initial': field_metrics(initial), 'optimized': field_metrics(final)}
