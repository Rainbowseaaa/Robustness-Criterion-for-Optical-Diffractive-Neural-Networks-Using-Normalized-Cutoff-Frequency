import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.transforms.functional as tf
import torchvision
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
import numpy as np
import os
import matplotlib
import torch.nn.functional as F
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
def ft2(x):
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.fftshift(x)))
def ift2(x):
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.fftshift(x)))

n = 4
a = torch.rand(n,n)
x = torch.arange(n)
y = x
x, y = torch.meshgrid(x, y, indexing='xy')
deltax = x[0,1]-x[0,0]
deltay = y[1,0]-y[0,0]
deltafx = 1/n
fx_sp = 1/deltax
fx = torch.linspace(-fx_sp/2, fx_sp/2-deltafx, n)
fy = fx
fx,fy = torch.meshgrid(fx,fy,indexing="xy")


f = ft2(a)
f = f*torch.exp(-1j*2*torch.pi*(0.5*fx+0*fy))
f = ift2(f)


plt.figure()
ax0 = plt.subplot(1,2,1)
ax1 = plt.subplot(1,2,2)
ax0.imshow(a)
ax1.imshow(f.real)
plt.show(block=True)