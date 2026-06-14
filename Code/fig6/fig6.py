import utils.model_io as mio
import pandas as pd
import copy
import shutil
import torch.nn as nn
import string
from datetime import datetime
import torch
import yaml
import torchvision
import os
import numpy as np
import matplotlib.pyplot as plt
import random
import logging
from torch.utils.data import DataLoader
from torchvision import transforms
from utils.utils2 import *
from model import DNN1, my_loss_function
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup
from model import optical_unit as ou
from utils.utils import *
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms


model_dir = "./results/1028-211004-3_model_with_different_params-PtxK"

small_input_model = mio.load_model_from_results(model_dir, pth_name="net_params_setting1.pth", device="cuda")
small_input_model.eval()
with open(f"{model_dir}/config.yml", "r") as f:
    small_args = yaml.load(f, Loader=yaml.Loader)

big_input_model = mio.load_model_from_results(model_dir, pth_name="net_params_setting2.pth", device="cuda")
big_input_model.eval()
with open(f"{model_dir}/config.yml", "r") as f:
    big_args = yaml.load(f, Loader=yaml.Loader)

def save_phase_layers(model, out_dir, cmap="twilight", dpi=600, fmt="png"):
    os.makedirs(out_dir, exist_ok=True)
    for i, mod in enumerate(model.mods, start=1):
        # 如果 mask 已是相位(0~2π)，可把乘 2π 去掉
        phase = np.mod(mod.mask.detach().cpu().numpy() * 2*np.pi, 2*np.pi)

        fig, ax = plt.subplots(figsize=(3, 3), dpi=dpi)
        ax.imshow(phase, cmap=cmap, vmin=0, vmax=2*np.pi, origin="lower")
        ax.axis("off")  # 不要坐标轴/刻度/边框
        out_path = os.path.join(out_dir, f"phase_layer_{i}.{fmt}")
        plt.savefig(out_path, bbox_inches="tight", pad_inches=0)  # 去白边
        plt.close(fig)
        print(f"✓ saved: {out_path}")

# 保存到 ./fig6
save_phase_layers(small_input_model, "./fig6/small", cmap="twilight")
save_phase_layers(big_input_model,   "./fig6/big",   cmap="twilight")

# Todo:MNIST
ds = datasets.MNIST(root='./data', train=False, download=True,
                    transform=transforms.ToTensor())
x0 = next(img for img, y in ds if y == 0)  # [1,28,28]

def center_pad(x_chw, canvas=100):
    _, h, w = x_chw.shape
    ph = (canvas - h) // 2
    pw = (canvas - w) // 2
    return F.pad(x_chw, (pw, pw, ph, ph))  # (left,right,top,bottom)

# 28×28 → 100×100
x28 = x0                            # [1,28,28]
x28p = center_pad(x28, 100).squeeze(0).numpy()

# 28×28 先 resize 到 84×84（用 transforms.Resize 更直白），再 → 100×100
to84 = transforms.Resize((84, 84), antialias=True)
x84 = to84(x0)                      # 仍是 [1,H,W]
x84p = center_pad(x84, 100).squeeze(0).numpy()

# 展示 & 保存
os.makedirs("./fig6", exist_ok=True)
fig, axs = plt.subplots(1, 2, figsize=(4, 2))
axs[0].imshow(x28p, cmap="gray", vmin=0, vmax=1); axs[0].set_title("28→100"); axs[0].axis("off")
axs[1].imshow(x84p, cmap="gray", vmin=0, vmax=1); axs[1].set_title("84→100"); axs[1].axis("off")
plt.show()

plt.imsave("./fig6/mnist0_28to100.png", x28p, cmap="gray", vmin=0, vmax=1)
plt.imsave("./fig6/mnist0_84to100.png", x84p, cmap="gray", vmin=0, vmax=1)
print("✓ saved ./fig6/mnist0_28to100.png, ./fig6/mnist0_84to100.png")


# ================== Fig6：两层后平均谱 强度 ==================

import random
from torchvision import datasets, transforms

def _field_after_two_layers(model, xb):
    """仅传播两层；不经过后续层/探测器。"""
    x = model.input_padding(xb)
    x = model.pad_prop(x, model.prop0)
    x = model.mods[0](x)
    x = model.pad_prop(x, model.prop1)
    x = model.mods[1](x)
    return x  # 复振幅

def _fft_after_double_pad(field):
    """
    对复振幅做 2× 零填充后 FFT，再裁回原尺寸（中心对齐）。
    输入 shape 支持 [..., H, W]（可含 batch）。
    """
    *lead, H, W = field.shape
    H2, W2 = 2*H, 2*W
    canvas = torch.zeros(*lead, H2, W2, dtype=field.dtype, device=field.device)
    y0, x0 = H//2, W//2
    canvas[..., y0:y0+H, x0:x0+W] = field

    Fk = torch.fft.fft2(canvas)
    Fk = torch.fft.fftshift(Fk, dim=(-2, -1))

    cy, cx = H2//2, W2//2
    crop = Fk[..., cy-H//2:cy+H//2, cx-W//2:cx+W//2]
    return crop

# ================== Fig6：两层后 空间域/频域 强度平均 ==================
import random
from torch.utils.data import DataLoader

@torch.no_grad()
def avg_intensity_after_two_layers_both(model, device, in_size=28,
                                        n_samples=100, batch_size=32, seed=0,
                                        normalize=True):
    """
    随机取 n_samples 个 MNIST 样本（resize 到 in_size），
    传播前两层 -> 得到复振幅 x。
    - 空间域强度：|x|^2，样本平均
    - 频域强度：2×零填充 -> FFT -> 裁回 -> |.|^2，样本平均
    返回：(avg_spatial_np, avg_spectrum_np)，均归一化到 [0,1]（可关）
    """
    tfm = transforms.Compose([transforms.Resize(in_size), transforms.ToTensor()])
    ds  = datasets.MNIST('./data', train=False, download=True, transform=tfm)

    rng  = random.Random(seed)
    idxs = rng.sample(range(len(ds)), n_samples)
    sub  = torch.utils.data.Subset(ds, idxs)
    loader = DataLoader(sub, batch_size=batch_size, shuffle=False, num_workers=0)

    model.eval()
    sum_spatial  = None
    sum_spectrum = None
    count = 0

    for xb, _ in loader:                         # xb: [B,1,H,W]
        xb = xb.to(device)

        # —— 两层传播（与你前面一致）——
        x = model.input_padding(xb)
        x = model.pad_prop(x, model.prop0); x = model.mods[0](x)
        x = model.pad_prop(x, model.prop1); x = model.mods[1](x)
        x = model.pad_prop(x, model.prop2)
        # x: 复振幅，形状 [B,1,H,W] 或 [B,H,W]

        # —— 空间域强度 |x|^2 —— #
        inten_sp = (x.abs() ** 2)
        if inten_sp.dim() == 4:                  # [B,1,H,W] -> [B,H,W]
            inten_sp = inten_sp.mean(dim=1)
        batch_sp = inten_sp.sum(dim=0).detach().cpu()  # [H,W]
        sum_spatial = batch_sp if sum_spatial is None else (sum_spatial + batch_sp)

        # —— 2×零填充 -> FFT -> 裁回 -> |.|^2 —— #
        *lead, H, W = x.shape
        H2, W2 = 2*H, 2*W
        canvas = torch.zeros(*lead, H2, W2, dtype=x.dtype, device=x.device)
        y0, x0 = H//2, W//2
        canvas[..., y0:y0+H, x0:x0+W] = x

        Fk = torch.fft.fftshift(torch.fft.fft2(canvas), dim=(-2, -1))
        cy, cx = H2//2, W2//2
        spec = Fk[..., cy-H//2:cy+H//2, cx-W//2:cx+W//2]

        inten_fk = (spec.abs() ** 2)
        if inten_fk.dim() == 4:
            inten_fk = inten_fk.mean(dim=1)
        batch_fk = inten_fk.sum(dim=0).detach().cpu()
        sum_spectrum = batch_fk if sum_spectrum is None else (sum_spectrum + batch_fk)

        count += inten_sp.shape[0]

    avg_sp = (sum_spatial  / max(count, 1)).numpy()
    avg_fk = (sum_spectrum / max(count, 1)).numpy()

    if normalize:
        if avg_sp.max() > 0: avg_sp = avg_sp / avg_sp.max()
        if avg_fk.max() > 0: avg_fk = avg_fk / avg_fk.max()

    return avg_sp, avg_fk

# —— 计算并保存（28×28 与 84×84）—— #
os.makedirs("./fig6", exist_ok=True)

avg_sp_28, avg_fk_28 = avg_intensity_after_two_layers_both(
    small_input_model, small_args['device'], in_size=28, n_samples=100, batch_size=32, seed=42
)
avg_sp_84, avg_fk_84 = avg_intensity_after_two_layers_both(
    big_input_model,   big_args['device'],   in_size=84, n_samples=100, batch_size=32, seed=42
)

plt.imsave("./fig6/avg_spatial_28.pdf",  avg_sp_28, cmap="inferno", vmin=0, vmax=1)
plt.imsave("./fig6/avg_spectrum_28.pdf", avg_fk_28, cmap="inferno", vmin=0, vmax=1)
plt.imsave("./fig6/avg_spatial_84.pdf",  avg_sp_84, cmap="inferno", vmin=0, vmax=1)
plt.imsave("./fig6/avg_spectrum_84.pdf", avg_fk_84, cmap="inferno", vmin=0, vmax=1)
print("✓ saved: avg_spatial_28/84.png & avg_spectrum_28/84.png")

# 可视化看看
fig, axs = plt.subplots(2, 2, figsize=(6, 5))
axs[0,0].imshow(avg_sp_28, cmap="inferno", vmin=0, vmax=1); axs[0,0].set_title("28→ Spatial avg");  axs[0,0].axis("off")
axs[0,1].imshow(avg_fk_28, cmap="inferno", vmin=0, vmax=1); axs[0,1].set_title("28→ Spectrum avg"); axs[0,1].axis("off")
axs[1,0].imshow(avg_sp_84, cmap="inferno", vmin=0, vmax=1); axs[1,0].set_title("84→ Spatial avg");  axs[1,0].axis("off")
axs[1,1].imshow(avg_fk_84, cmap="inferno", vmin=0, vmax=1); axs[1,1].set_title("84→ Spectrum avg"); axs[1,1].axis("off")
plt.tight_layout(); plt.show()

