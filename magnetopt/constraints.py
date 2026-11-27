import torch
from torch import Tensor

def pos_mov1(movxy, movz):
    mov = torch.zeros(776, 3).cuda()
    movxy = torch.arctan(movxy / 10) / torch.pi * 2
    movz = torch.arctan(movz / 10) / torch.pi * 2
    movxy[:, 0] = movxy[:, 0] * 0.0025
    movxy[:, 1] = movxy[:, 1] * 0.0025
    movz[:, 0] = movz[:, 0] * 0.02
    for i in range(8):
        mov[64 * i:64 * (i + 1), 2] = movz[i, 0]
    mov[512:596, 2] = movz[8, 0]
    mov[596:726, 2] = movz[9, 0]
    mov[726:744, 2] = movz[8, 0]
    mov[744:776, 2] = movz[9, 0]
    mov[:, 0] = movxy[:, 0]
    mov[:, 1] = movxy[:, 1]
    mov[384:448, 2] = mov[384:448, 2] * 0.35
    return mov

def reshape_mov4(movxy, movz):
    mov = pos_mov1(movxy.reshape(-1, 2), movz.reshape(-1, 1))
    return mov

def pos_angle1(angle: Tensor):
    angle = torch.arctan(angle / 25) * (30 / 90)
    return angle

def reshape_angle(angle: Tensor):
    angle = pos_angle1(angle.reshape(-1, 1))
    return angle
