import torch
from torch import Tensor
import numpy as np
from torch.nn import Upsample

class CubeFieldCalculator:

    def __init__(self, magnet_l=0.0254, fov_r=0.15, fov_l=101, bRem=1.47):
        self.InL = 51
        self.Fov_Org = self._get_fov(fov_r, self.InL)
        self.bRem = bRem
        self.MagL = magnet_l
        self.DipMom = self._magnetization(magnet_l, self.bRem)
        self.fov_r = fov_r
        self.fov_l = fov_l
        self.Up = Upsample((fov_l, fov_l, fov_l), mode='trilinear')

    @staticmethod
    def _magnetization(dimensions, bRem=1.47):
        dip_mom = bRem * dimensions ** 3 / (4 * torch.pi)
        return dip_mom

    @staticmethod
    def _get_rotation_matrix_of_z_axis(angel: Tensor) -> Tensor:
        cos_angel = torch.cos(angel)
        sin_angel = torch.sin(angel)
        Zero = torch.zeros(angel.shape).cuda()
        One = torch.ones(angel.shape).cuda()
        rotation_matrix = torch.cat([torch.cat([cos_angel, sin_angel, Zero], dim=1).unsqueeze(-1), torch.cat([-sin_angel, cos_angel, Zero], dim=1).unsqueeze(-1), torch.cat([Zero, Zero, One], dim=1).unsqueeze(-1)], dim=2)
        return rotation_matrix

    @staticmethod
    def _get_rotation_matrix_of_y_axis(angel: Tensor) -> Tensor:
        cos_angel = torch.cos(angel)
        sin_angel = torch.sin(angel)
        Zero = torch.zeros(angel.shape).cuda()
        One = torch.ones(angel.shape).cuda()
        rotation_matrix = torch.cat([torch.cat([cos_angel, Zero, -sin_angel], dim=1).unsqueeze(-1), torch.cat([Zero, One, Zero], dim=1).unsqueeze(-1), torch.cat([sin_angel, Zero, cos_angel], dim=1).unsqueeze(-1)], dim=2)
        return rotation_matrix

    @staticmethod
    def _get_rotation_matrix_of_x_axis(angel: Tensor) -> Tensor:
        cos_angel = torch.cos(angel)
        sin_angel = torch.sin(angel)
        Zero = torch.zeros(angel.shape).cuda()
        One = torch.ones(angel.shape).cuda()
        rotation_matrix = torch.cat([torch.cat([One, Zero, Zero], dim=1).unsqueeze(-1), torch.cat([Zero, cos_angel, sin_angel], dim=1).unsqueeze(-1), torch.cat([Zero, -sin_angel, cos_angel], dim=1).unsqueeze(-1)], dim=2)
        return rotation_matrix

    def _get_rotation_matrix(self, MagnetAngel):
        rotation_matrix = torch.bmm(self._get_rotation_matrix_of_x_axis(MagnetAngel[:, 0].unsqueeze(-1)), self._get_rotation_matrix_of_y_axis(MagnetAngel[:, 1].unsqueeze(-1)))
        rotation_matrix = torch.bmm(rotation_matrix, self._get_rotation_matrix_of_z_axis(MagnetAngel[:, 2].unsqueeze(-1)))
        return rotation_matrix

    @staticmethod
    def _get_halabch_angel(MagnetCoord: Tensor) -> Tensor:
        magnet_num = MagnetCoord.shape[0]
        magnet_angel = torch.arctan(MagnetCoord[:, 1] / (MagnetCoord[:, 0] + 1e-10)) * 2
        magnet_angel[magnet_angel < 0] = 2 * torch.pi + magnet_angel[magnet_angel < 0]
        magnet_angel = torch.cat([torch.zeros(magnet_num, 2).cuda(), magnet_angel.unsqueeze(-1)], dim=1)
        return magnet_angel

    @staticmethod
    def _get_fov(fov_r: float, fov_l: int) -> Tensor:
        x0 = np.linspace(-fov_r, fov_r, fov_l)
        y0 = np.linspace(-fov_r, fov_r, fov_l)
        z0 = np.linspace(-fov_r, fov_r, fov_l)
        (xx, yy, zz) = np.meshgrid(x0, y0, z0)
        fov = np.array([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)])
        del x0, y0, z0, xx, yy, zz
        return Tensor(fov).cuda()

    def _build_magnets_fov(self, MagnetCoord: Tensor):
        MagnetNum = MagnetCoord.shape[0]
        Fov_Coord = MagnetCoord.unsqueeze(-1) + self.Fov_Org.unsqueeze(0).repeat(MagnetNum, 1, 1)
        return Fov_Coord

    def _build_magnets_dipole(self, MagnetAngle: Tensor):
        MagnetNum = MagnetAngle.shape[0]
        Rotation_Matrix = self._get_rotation_matrix(MagnetAngle)
        Origin_Vector = torch.Tensor([[1, 0, 0]]).repeat(MagnetNum, 1).cuda().unsqueeze(-1)
        Magnets_Dipole_Vector = torch.matmul(Rotation_Matrix, Origin_Vector)
        return Magnets_Dipole_Vector

    def _calculate_magnets_field(self, Fov_Coord, Magnets_Dipole_Vector):
        Vec_Mag = torch.sum(torch.square(Fov_Coord), dim=1)
        Vec_Mag_3 = torch.pow(Vec_Mag, 1.5).unsqueeze(1)
        Vec_Mag_5 = torch.pow(Vec_Mag, 2.5).unsqueeze(1)
        del Vec_Mag
        Vec_Dot_Dip = 3 * torch.sum(torch.mul(Fov_Coord, Magnets_Dipole_Vector), dim=1).unsqueeze(1)
        Fov_CoordX = Fov_Coord[:, 0, :].unsqueeze(1)
        del Fov_Coord
        Magnets_Dipole_VectorX = Magnets_Dipole_Vector[:, 0].unsqueeze(-1)
        del Magnets_Dipole_Vector
        B = (torch.divide(torch.multiply(Vec_Dot_Dip, Fov_CoordX), Vec_Mag_5) - torch.divide(Magnets_Dipole_VectorX, Vec_Mag_3)) * self.DipMom
        return B.squeeze()

class CubeFieldCalculatorWithModel(CubeFieldCalculator):

    def __init__(self, MagnetCoord, magnet_l=0.0254, fov_r=0.15, fov_l=101, bRem=1.47):
        super().__init__(magnet_l, fov_r, fov_l, bRem)
        self.MagnetCoord = MagnetCoord
        self.HalbachAngle = self._get_halabch_angel(self.MagnetCoord)

    def GetFieldTest(self):
        Fov_Coord = self._build_magnets_fov(self.MagnetCoord)
        Magnets_Dipole_Vector = self._build_magnets_dipole(self.HalbachAngle)
        B = self._calculate_magnets_field(Fov_Coord, Magnets_Dipole_Vector)
        B = torch.sum(B, dim=0).reshape(self.InL, self.InL, self.InL).unsqueeze(0).unsqueeze(0)
        B = self.Up(B).squeeze()
        return B

    def GetMovAngleField(self, Moves, Angles):
        Coord = self.MagnetCoord + Moves
        Angle = self._get_halabch_angel(Coord)
        Angle[:, 2] = Angle[:, 2] + Angles[:, 0]
        Fov_Coord = self._build_magnets_fov(Coord)
        Magnets_Dipole_Vector = self._build_magnets_dipole(Angle)
        B = self._calculate_magnets_field(Fov_Coord, Magnets_Dipole_Vector)
        B = torch.sum(B, dim=0).reshape(self.InL, self.InL, self.InL).unsqueeze(0).unsqueeze(0)
        B = B.squeeze()
        return B
