import torch
from torch import nn
from .network import EasyNet_Angel2

class AngOpt2(nn.Module):

    def __init__(self, in_chans: int, mag_num: int, conjugate_mask: bool=False):
        super().__init__()
        assert conjugate_mask is False
        self.samplers = nn.ModuleList()
        self.mag_num = mag_num
        self.samplers.append(EasyNet_Angel2(state_shape=(101, 101, 101), action_shape=mag_num))
        self.conjugate_mask = conjugate_mask
        if in_chans == 1:
            assert self.conjugate_mask, 'Reconstructor (denoiser) only take the real part of the ifft output'

    def forward(self, target, seed=None):
        magnet_field_mtx = target
        (Angel, Movxy, Movz) = self.samplers[0](magnet_field_mtx)
        output_dict = {'angel': Angel, 'movxy': Movxy, 'movz': Movz}
        return output_dict
