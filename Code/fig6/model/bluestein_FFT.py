import torch
import numpy as np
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
    return int(np.ceil(np.log2(x)))

def bluestein_fft_1d(x, f1, f2, fs, mout):
    """
    :param x: 输入场
    :param f1:
    :param f2:
    :param fs:
    :param mout:   输出面采样点数目
    :return:
    """
    m,n = x.shape
    f11 = f1 + (mout * fs + f2 - f1) / (2 * mout)
    f22 = f2 + (mout * fs + f2 - f1) / (2 * mout)
    a = np.exp(1j * 2 * np.pi * f11 / fs)
    w = np.exp(-1j * 2 * np.pi * (f22 - f11) / (mout * fs))
    h = np.arange(-m+1, np.max([mout, m]))
    mp = m + mout - 1
    h = w**((h ** 2) / 2)
    ft = np.fft.fft(1/h[:mp], 2**nextpow2(mp))

    temp1 = np.arange(m)
    temp2 = np.arange(m,2*m)
    b = a**(-temp1)*h[temp2-1]

    temp3 = np.repeat(b[:, np.newaxis], n, axis=1)
    b = np.fft.fft(x*temp3, 2**nextpow2(mp), axis=0)

    temp4 = np.repeat(ft[:, np.newaxis], n, axis=1)
    b = np.fft.ifft(b*temp4, axis=0)
    b = b[m-1:mp, :n].T * np.repeat(h[np.newaxis, m-1:mp], n, axis=0)
    l = np.linspace(0, mout-1, mout)
    l = l/mout*(f22-f11)+f11
    Mshift = -m/2
    temp5 = np.exp(-1j*2*np.pi*l*(Mshift+1/2)/fs)
    Mshift = np.repeat(temp5[np.newaxis,:], n, axis=0)
    b = b*Mshift
    return b

def scalar_bluestein(lamd,gin,mxin,myin,pixelin,d,xstart,xend,ystart,yend,mxout,myout):
    """
    :param gin:Complex amplitude of the incident light beam
    :param mxin, myin:resolution of the input plane in transverse and longitudinal directions
    :param pixelin:pixel size of the incident light beam
    :param d:diffraction distance
    :param xstart,xend:computation range in transverse direction
    :param ystart,yend:computation range in longitudinal direction
    :param mxout,myout:resolution of the output plane in transverse and longitudinal directions
    :return gout:Complex amplitude of the outgoing light beam
            pixelout:pixel size of the outgoing light beam
    """
    k = 2*np.pi/lamd
    L0 = (myin-1)*pixelin
    x0 = np.linspace(-L0/2, L0/2, mxin)
    y0 = np.linspace(-L0/2, L0/2, myin)
    [x0, y0] = np.meshgrid(x0, y0, indexing='xy')

    pixelout = (xend-xstart)/(mxout-1)
    x1 = np.linspace(xstart, xend, mxout)
    y1 = np.linspace(ystart, yend, myout)
    [x1, y1] = np.meshgrid(x1, y1, indexing='xy')

    F0 = np.exp(1j*k*d)/(1j*lamd*d)*np.exp(1j*k/2/d*(x1**2+y1**2))
    F = np.exp(1j*k/2/d*(x0**2+y0**2))
    gout = gin*F


    fs = lamd*d/pixelin
    fy1=ystart+fs/2
    fy2=yend+fs/2
    gout = bluestein_fft_1d(gout, fy1, fy2, fs, myout)
    fx1 = xstart+fs/2
    fx2 = xend+fs/2
    gout = bluestein_fft_1d(gout, fx1, fx2, fs, mxout)
    gout = F0*gout
    return gout
if __name__ == '__main__':
    d = 60000
    lamd = 0.1
    gin = np.ones((4, 5)) + 0j * np.ones((4, 5))
    mxin = 5
    myin = 4
    mxout = 3
    myout = 2
    pixelin = 8e-6
    xend = 10
    yend = 10
    xstart = -10
    ystart = 10
    a = scalar_bluestein(lamd,gin, mxin, myin, pixelin, d, xstart, xend, ystart, yend, mxout, myout)
