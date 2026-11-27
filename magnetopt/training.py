"""CUDA training loop. Field equations, constraints and optimizer match the source."""
import json
import random
import numpy as np
import torch
from .constraints import reshape_mov4, reshape_angle
from .evaluate import load_coordinates
from .field import CubeFieldCalculatorWithModel
from .model import AngOpt2


def sphere_mask(size):
    i, j, k = np.indices((size, size, size))
    center = (size - 1) // 2
    return torch.tensor(((i-center)**2 + (j-center)**2 + (k-center)**2 <= center**2),
                        dtype=torch.float32, device='cuda')


def metrics(field):
    values = field.abs().flatten()
    values = values[values != 0]
    mean = values.mean().abs().float()
    maximum = values.max().float()
    minimum = values.min().float()
    return mean, maximum, minimum, (maximum - minimum) / mean * 1e6


def original_loss(field):
    values = field[field != 0].abs()
    scaled_ppm = (values.max() - values.min()) / values.mean() * 10
    # Preserve the original broadcast-and-L1 reduction, including its rounding.
    predicted = scaled_ppm * torch.ones((101, 101, 101), device='cuda')
    return torch.nn.functional.l1_loss(predicted, torch.zeros_like(predicted))


def optimize(args):
    if not torch.cuda.is_available():
        raise RuntimeError('Training requires a CUDA GPU. verify.py supports CPU-only evaluation.')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if hasattr(value, '__fspath__') else value for key, value in vars(args).items()}
    (args.output / 'config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    main, shim = load_coordinates(args.coordinates)
    main_field = CubeFieldCalculatorWithModel(torch.tensor(main, device='cuda'), fov_r=0.1)
    shim_field = CubeFieldCalculatorWithModel(torch.tensor(shim, device='cuda'), magnet_l=0.02, fov_r=0.1)
    # The network input is the fixed initial main-magnet field at 101^3 points.
    field_input = main_field.GetFieldTest().unsqueeze(0).unsqueeze(0)
    model = AngOpt2(2, 776).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, amsgrad=True)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_step_size, args.lr_gamma)
    mask = sphere_mask(51)
    best_ppm = float('inf')
    model.train()
    for epoch in range(args.epochs):
        for iteration in range(args.steps_per_epoch):
            prediction = model(field_input)
            moves = reshape_mov4(prediction['movxy'], prediction['movz'])
            angles = reshape_angle(prediction['angel'])
            field = (main_field.GetMovAngleField(moves[:726], angles[:726])
                     + shim_field.GetMovAngleField(moves[726:], angles[726:])) * mask
            mean, maximum, minimum, ppm = metrics(field)
            value = float(ppm.detach())
            if not np.isfinite(value):
                raise RuntimeError('Non-finite field metric; optimization stopped.')
            if value < best_ppm:
                best_ppm = value
                np.savez_compressed(args.output / 'best_result.npz',
                                    moves_m=moves.detach().cpu().numpy(),
                                    angles_rad=angles.detach().cpu().numpy())
                best = {'ppm': value, 'mean_bx_T': float(mean.detach()),
                        'max_bx_T': float(maximum.detach()), 'min_bx_T': float(minimum.detach()),
                        'epoch': epoch, 'iteration': iteration}
                (args.output / 'best_metrics.json').write_text(json.dumps(best, indent=2) + '\n', encoding='utf-8')
            loss = original_loss(field)
            print(f'Epoch {epoch+1}/{args.epochs} step {iteration+1}/{args.steps_per_epoch}: '
                  f'{value:.3f} ppm, mean Bx {float(mean.detach())*1000:.6f} mT, best {best_ppm:.3f} ppm', flush=True)
            with torch.autograd.set_detect_anomaly(True):
                optimizer.zero_grad()
                loss.backward(retain_graph=True)
                optimizer.step()
        # Preserve the original scheduler's explicit epoch convention.
        scheduler.step(epoch)
