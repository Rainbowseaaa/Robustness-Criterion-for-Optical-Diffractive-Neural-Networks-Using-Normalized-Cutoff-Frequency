import numpy as np
import torch
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt


def nextpow2(x):
    """
    返回大于或等于x的最小2的幂次。

    参数:
    x (int or float): 输入值

    返回:
    int: 大于或等于x的最小2的幂次
    """
    x = torch.tensor(x)
    return int(torch.ceil(torch.log2(x)))


def bluestein_fft_1d(x, f1, f2, fs, mout, device):
    """
    :param x: 输入场
    :param f1:
    :param f2:
    :param fs:
    :param mout:   输出面采样点数目
    :return:
    """
    m, n = x.shape[-2:]
    f11 = torch.tensor(f1 + (mout * fs + f2 - f1) / (2 * mout))
    f22 = torch.tensor(f2 + (mout * fs + f2 - f1) / (2 * mout))
    a = torch.exp(1j * 2 * torch.pi * f11 / fs).to(device)
    w = torch.exp(-1j * 2 * torch.pi * (f22 - f11) / (mout * fs)).to(device)
    h = torch.arange(-m + 1, np.max([mout, m])).to(device)
    mp = m + mout - 1
    h = w ** ((h ** 2) / 2)
    ft = torch.fft.fft(1 / h[:mp], 2 ** nextpow2(mp))

    temp1 = torch.arange(m).to(device)
    temp2 = torch.arange(m, 2 * m).to(device)
    b = a ** (-temp1) * h[temp2 - 1]

    temp3 = b.unsqueeze(1).repeat(1, n).to(device)
    b = torch.fft.fft(x * temp3, 2 ** nextpow2(mp), axis=-2)

    temp4 = ft.unsqueeze(dim=1).repeat(1, n).to(device)
    b = torch.fft.ifft(b * temp4, axis=-2)
    b = b[..., m - 1:mp, :n].transpose(-2, -1) * (h[m - 1:mp].unsqueeze(dim=0).repeat(n, 1))
    l = torch.linspace(0, mout - 1, mout).to(device)
    l = l / mout * (f22 - f11) + f11
    Mshift = -m / 2
    # temp5 = torch.exp(-1j * 2 * torch.pi * l * (Mshift + 1 / 2) / fs).to(device)
    # 这个1/2文章中没有提，猜测可能与他门的坐标定义有关。这里取消掉1/2可以保证对称性和与APM的一致性。
    temp5 = torch.exp(-1j * 2 * torch.pi * l * (Mshift) / fs).to(device)
    Mshift = temp5.unsqueeze(dim=0).repeat(n, 1)
    b = b * Mshift
    return b


def bluestein_fft_2d(gin, fx1, fx2, mxout, fsx, fy1, fy2, myout, fsy, device):
    return bluestein_fft_1d(bluestein_fft_1d(gin, fy1, fy2, fsy, myout, device), fx1, fx2, fsx, mxout, device)

