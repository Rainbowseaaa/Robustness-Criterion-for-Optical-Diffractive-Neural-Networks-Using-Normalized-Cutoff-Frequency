import torch
import torch.nn as nn
import numpy as np
from . import bluestein_method
import matplotlib
import torch.nn.functional as F

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt




def ft2(x):
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.fftshift(x)))/(torch.sqrt(torch.tensor(x.shape[-2]*x.shape[-1])))


def ift2(x):
    return torch.fft.ifftshift(torch.fft.ifft2(torch.fft.ifftshift(x)))*(torch.sqrt(torch.tensor(x.shape[-2]*x.shape[-1])))


class Propagator(nn.Module):
    # diffraction propagation, angular propagation method(APM)
    def __init__(self, lamb, coordinate, d, device='cpu'):
        super(Propagator, self).__init__()
        self.H = nn.Parameter(self.CTF(lamb, coordinate, d),
                              requires_grad=False).to(device)
        pass
    def forward(self, x):
        x = ft2(x)
        x = x * self.H
        x = ift2(x)
        return x

    def CTF(self, lamb, coordinate, d):
        k = 2 * np.pi / lamb
        determ_matrix = 1 - lamb ** 2 * (coordinate.fx ** 2 + coordinate.fy ** 2)
        H = torch.exp(1j * k * d * torch.sqrt(determ_matrix))
        H[determ_matrix < 0] = 0
        return H

class Propagator2(nn.Module):
    # 非等间隔传播，参考Numerical Simulation of Optical Wave Propagation with Examples in MATLAB，page 102
    # diffraction propagation, angular propagation method(APM)
    def __init__(self, lamb, coordinate_s, coordinate_t, d, device='cpu'):
        super(Propagator2, self).__init__()
        k = 2 * np.pi / lamb
        r1sq, r2sq = coordinate_s.r**2, coordinate_t.r**2
        m = coordinate_t.px / coordinate_s.px
        f1sq = coordinate_s.rho**2
        self.Q1 = torch.exp(1j * k / 2 * (1 - m) / d * r1sq)
        self.Q2 = torch.exp(-1j * torch.pi ** 2 * 2 * d / m / k * f1sq)
        self.Q3 = torch.exp(1j * k / 2 * (m - 1) / (m * d) * r2sq)
        self.m = torch.tensor(m)
        self.Q1, self.Q2, self.Q3, self.m = self.Q1.to(device), self.Q2.to(device), self.Q3.to(device), self.m.to(device)
        pass

    def forward(self, x):
        x = self.Q3 * ift2(self.Q2 * ft2(self.Q1 * x / self.m))
        return x

class BluesteinPropagator(nn.Module):
    def __init__(self,  lamb, coor_s, coor_t, d,device='cpu'):
        super(BluesteinPropagator, self).__init__()
        self.lamb =  lamb
        self.d = d
        self.device = device
        self.coor_s = coor_s
        self.coor_t = coor_t
    def forward(self, x):
        return bluestein_method.scalar_bluestein(self.lamb, x, self.coor_s, self.d ,self.coor_t, self.device)

class Coordinate:
    """
    :param Nx,Ny: 像素数
    :param px,py: 像素间距
    """
    def __init__(self, Ny_s, Ny_e, Nx_s,Nx_e, py, px, device='cpu'):

        self.Ny_s, self.Ny_e, self.Nx_s, self.Nx_e, self.py, self.px = Ny_s, Ny_e, Nx_s, Nx_e, py, px
        self.Ny = abs(Ny_s-Ny_e)+1
        self.Nx = abs(Nx_s-Nx_e)+1
        self.x_span = (self.Nx-1)*px
        self.y_span = (self.Ny-1)*py
        self.xstart,self.xend,self.ystart,self.yend = Nx_s*px, Nx_e*px, Ny_s*py, Ny_e*py
        x = torch.linspace(self.Nx_s, self.Nx_e, self.Nx)*px
        y = torch.linspace(self.Ny_s, self.Ny_e, self.Ny)*py
        self.x,self.y = torch.meshgrid(x, y, indexing="xy")
        self.r = torch.sqrt(self.x ** 2 + self.y ** 2)
        self.phi = torch.atan2(self.x, self.y)
        self.x, self.y, self.r, self.phi = self.x.to(device), self.y.to(device), self.r.to(device), self.phi.to(device)
class FreDomainCoordinate(Coordinate):
    # 用APM、SAPM方法时需要这个类
    def __init__(self, Ny_s, Ny_e, Nx_s,Nx_e, py, px, device='cpu'):
        super(FreDomainCoordinate, self).__init__(Ny_s, Ny_e, Nx_s,Nx_e, py, px, device,)
        self.delta_fx = 1/self.x_span
        self.delta_fy = 1/self.y_span
        self.fx_span = self.delta_fx*self.Nx
        self.fy_span = self.delta_fy*self.Ny
        temp1 = torch.linspace(0, self.fx_span - self.delta_fx, self.Nx)
        temp1 = temp1 - temp1[self.Nx // 2]  # 中心右侧像素处为0位置
        temp2 = torch.linspace(0, self.fy_span - self.delta_fy, self.Ny)
        temp2 = temp2 - temp2[self.Ny // 2]
        self.fx, self.fy = torch.meshgrid(temp1, temp2, indexing="xy")
        self.rho = torch.sqrt(self.fx**2+self.fy**2)
        self.fx, self.fy, self.rho = self.fx.to(device), self.fy.to(device), self.rho.to(device)
class sensor(nn.Module):
    def __init__(self):
        super(sensor, self).__init__()
    def forward(self, x):
        return x.abs()**2
class Modulator(nn.Module):
    # SLM layer
    def __init__(self, Ny,Nx,discretion_bits=None):
        super(Modulator, self).__init__()
        self.discretion_bits = discretion_bits
        # self.mod = nn.Parameter(torch.randn(self.size, self.size), requires_grad=True).to("cuda")
        self.mask = nn.Parameter(torch.zeros(Ny, Nx,
                                             requires_grad=True, dtype=torch.float32))
        self.flag = False
        self.mask_ = None
        pass

    def discrete_phase(self, mod_phase):
        temp = torch.angle(mod_phase)
        temp = torch.where(temp < 0, temp + 2 * torch.pi, temp)
        if self.discretion_bits == 8:
            temp = torch.round(temp / (2 * torch.pi) * (2 ** 8 - 1))  # 转换到8为整数，0~255
            mod_phase = temp / (2 ** 8 - 1) * (2 * torch.pi)  # 转换到0~2pi
        if self.discretion_bits == 10:
            temp = torch.round(temp / (2 * torch.pi) * (2 ** 10 - 1))  # 转换到10为整数，0~1023
            mod_phase = temp / (2 ** 10 - 1) * (2 * torch.pi)  # 转换到0~2pi
        return torch.exp(1j * mod_phase)

    def forward(self, complex_amp, shiftx=0., shifty=0.,):
        if self.flag:
            self.mod_phase = self.mask_
        else:
            self.mod_phase = 2 * torch.pi * self.mask
            # self.mod_phase = 2 * torch.pi * torch.sigmoid(self.mask)
        self.mod_phase = torch.exp(1j * self.mod_phase)
        if self.discretion_bits:
            self.mod_phase = self.discrete_phase(self.mod_phase)
        self.mod_phase = shift_tensor_fft(self.mod_phase, shiftx, shifty)
        return complex_amp * self.mod_phase
def shift_tensor_fft(x, shiftx=0.0, shifty=0.0):
    """
    使用傅里叶变换在横向和纵向上进行亚像素偏移。

    参数:
    x (torch.Tensor): 输入 tensor，假设为 2D，float 类型。
    shiftx (float): 横向偏移（像素），正值右移，负值左移。
    shifty (float): 纵向偏移（像素），正值下移，负值上移。

    返回:
    torch.Tensor: 偏移后的 tensor。
    """
    if x.ndim != 2:
        raise ValueError("只支持 2D tensor。")
    H, W = x.shape
    # 生成频率坐标
    fy = torch.fft.fftfreq(H, d=1.0).to(x.device).unsqueeze(1)  # [H, 1]
    fx = torch.fft.fftfreq(W, d=1.0).to(x.device).unsqueeze(0)  # [1, W]
    # 计算相位因子
    phase_shift = torch.exp(-2j * torch.pi * (fx * shiftx + fy * shifty))  # [H, W]

    # FFT、乘相位、逆FFT
    X_fft = torch.fft.fft2(x)
    X_fft_shifted = X_fft * phase_shift
    x_shifted = torch.fft.ifft2(X_fft_shifted)
    return x_shifted

def focal_pattern(coor, lamb, f):
    phase = torch.exp(-1j*2*torch.pi/lamb/(2*f)*coor.r**2)
    return phase
def OAM_pattern(coor, l=0, p=0, ):
    phase = torch.exp(1j*l*coor.phi)
    return phase

def tilt_pattern(coor, lamb, angle=0, direction='x'):
    angle = torch.tensor(angle*torch.pi/180,requires_grad=False)
    phase = torch.exp(1j*torch.sin(angle)*coor.x*2*torch.pi/lamb)
    return phase

def airy_pattern(coor, lamb,):
    A = (coor.x**2+coor.y**2)/3
    phase = torch.exp(-1j*2*torch.pi/lamb*A)
    return phase
class IntensitySumInRegions(nn.Module):
    def __init__(self, N, class_region_centers, class_region_pixels):
        super(IntensitySumInRegions, self).__init__()
        self.centers_ratio = class_region_centers
        self.detec_region_y = N
        self.detec_region_x = N
        self.region_pixels = class_region_pixels
        self.boundarys = []
        weights = []
        for center_ratio in self.centers_ratio:
            center = (int(self.detec_region_y * center_ratio[0]),
                      int(self.detec_region_x * center_ratio[1]))  # (x,y)
            self.boundarys.append(
                [[int(self.detec_region_x * center_ratio[0]) - self.region_pixels,
                  int(self.detec_region_x * center_ratio[0]) - self.region_pixels,
                  int(self.detec_region_x * center_ratio[0]) + self.region_pixels,
                  int(self.detec_region_x * center_ratio[0]) + self.region_pixels,
                  int(self.detec_region_x * center_ratio[
                      0]) - self.region_pixels, ],  # x coor
                 [int(self.detec_region_y * center_ratio[1]) - self.region_pixels,
                  int(self.detec_region_y * center_ratio[1]) + self.region_pixels,
                  int(self.detec_region_y * center_ratio[1]) + self.region_pixels,
                  int(self.detec_region_y * center_ratio[1]) - self.region_pixels,
                  int(self.detec_region_y * center_ratio[1]) - self.region_pixels, ]  # y coor
                 ])
            # gaussian_weight = self.gaussian_weight(center)
            # weights.append(gaussian_weight)
            square_weight = self.square_weight(center)
            weights.append(square_weight)
        self.weights = nn.Parameter(torch.stack(weights, dim=-1),
                                    requires_grad=False)
        self.detect_region_to_show = torch.sum(self.weights, dim=-1)

    def show_boundaries(self, ax):
        for b in self.boundarys:
            ax.plot(b[0], b[1], 'w-')

    def square_weight(self, center):
        square_weight = torch.zeros(self.detec_region_y, self.detec_region_x)
        square_weight[
        center[1] - self.region_pixels:center[1] + self.region_pixels,
        center[0] - self.region_pixels:center[0] + self.region_pixels] = 1
        return square_weight

    def gaussian_weight(self, center):
        x, y = torch.meshgrid(torch.arange(self.detec_region_y), torch.arange(self.detec_region_x),
                              indexing="xy")
        gaussian_weight = torch.exp(
            -((x - center[0]) ** 2 + (y - center[1]) ** 2) / 2 / (
                        2 * self.region_pixels) ** 2)
        return gaussian_weight

    def forward(self, x):
        x = torch.unsqueeze(x, dim=-1)
        x = x.expand(*x.shape[:-1], len(self.centers_ratio))
        x = x * self.weights
        x = torch.sum(x, dim=(x.dim() - 3,
                              x.dim() - 2))  # 返回值形状(batch_size, 10)，这里10对应10个数字，存储10个区域的加权能量和
        return x