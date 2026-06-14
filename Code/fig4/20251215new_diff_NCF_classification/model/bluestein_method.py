import torch
import numpy as np
from .bluestein_FFT_tensor import *
def scalar_bluestein(lamb,gin,coor_s,d,coor_t, device):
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
    k = torch.tensor(2*torch.pi/lamb)
    pixelinx, pixeliny = coor_s.px, coor_s.py
    xstart, xend, ystart, yend = coor_t.xstart, coor_t.xend, coor_t.ystart, coor_t.yend
    mxout, myout = coor_t.Nx, coor_t.Ny
    x0, y0 = coor_s.x, coor_s.y
    x1, y1 = coor_t.x, coor_t.y

    F0 = torch.exp(1j*k*d)/(1j*lamb*d)*torch.exp(1j*k/2/d*(x1**2+y1**2))
    F = torch.exp(1j*k/2/d*(x0**2+y0**2))*coor_s.px*coor_s.py
    gout = gin*F


    fsx = lamb*d/pixelinx
    fsy = lamb*d/pixeliny
    fy1=ystart+fsy/2
    fy2=yend+fsy/2
    fx1 = xstart+fsx/2
    fx2 = xend+fsx/2
    gout = bluestein_fft_2d(gout, fx1, fx2, mxout, fsx, fy1, fy2, myout, fsy, device)
    gout = F0*gout
    return gout