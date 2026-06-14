import matplotlib.patches as patches
import glob
import re
import seaborn as sns
import pandas as pd
import logging
import os
import random
import shutil
import torch.nn as nn
import string
from datetime import datetime
from utils.utils2 import *
import torch
import yaml
import torchvision
from model import DNN1, my_loss_function
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup
from model import optical_unit as ou
from torchvision import transforms
from utils.utils import *
import utils.model_io as mio

trans = transforms.Compose([
    transforms.Resize(100),
    transforms.ToTensor(),
])
train_dataset = torchvision.datasets.MNIST(root='./data', train=True, transform=trans, download=True)
data = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())

rand_model_dir = f"./results/0620-163639-3_model_with_different_params-8vzG"
zeros_model_dir = f"./results/0620-162917-3_model_with_different_params-gBhD"
rand_model = mio.load_model_from_results(rand_model_dir, pth_name="net_params_setting1.pth", device="cuda")
zero_model = mio.load_model_from_results(zeros_model_dir, pth_name="net_params_setting1.pth", device="cuda")
rand_model.eval()
zero_model.eval()
# ——————————————————————————————————————————————————————————
# Todo:输出每层的分布和频谱
import matplotlib as mpl
import scienceplots  # 如果已安装 scienceplots，可以套用 Nature / Science 风格
plt.style.use(['science', 'no-latex', 'nature'])
def save_phase_layers(model, save_dir="./phase_layers",
                      cmap="twilight", dpi=300, pad=0.02):

    os.makedirs(save_dir, exist_ok=True)
    for idx, m in enumerate(model.mods, start=1):
        phase = np.mod(m.mask.detach().cpu().numpy()*2*np.pi,2*np.pi)
        fig, ax = plt.subplots(figsize=(4, 4))
        im = ax.imshow(phase, cmap=cmap,vmin=0, vmax=2 * np.pi)
        ax.set_title(f"Layer {idx}", fontsize=10, pad=4)
        ax.set_axis_off()
        # cbar = fig.colorbar(im, fraction=0.046, pad=0.04)
        # cbar.set_label("Phase / rad", fontsize=8)
        # cbar.ax.tick_params(labelsize=8)
        out = os.path.join(save_dir, f"phase_layer_{idx}.pdf")
        plt.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=pad)
        plt.close(fig)
        print(f"✓ saved: {out}")

def save_standalone_colorbar(save_path="phase_colorbar.pdf",
                             cmap="twilight", width=4.0, height=0.25, dpi=300):
    """
    保存一个水平 colorbar，仅保留颜色条本体，无 tick、label、边框。
    """
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np

    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    norm = mpl.colors.Normalize(vmin=0, vmax=2 * np.pi)
    cb = mpl.colorbar.ColorbarBase(ax, cmap=cmap, norm=norm, orientation='horizontal')

    # ✅ 彻底隐藏刻度、标签、轴线
    cb.ax.get_xaxis().set_visible(False)  # 不显示横轴
    cb.ax.get_yaxis().set_visible(False)  # 不显示纵轴
    for spine in cb.ax.spines.values():
        spine.set_visible(False)

    plt.savefig(save_path, dpi=dpi, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(f"✓ saved clean horizontal colorbar: {save_path}")
def save_clean_colorbar(save_path, cmap="inferno", norm=None, orientation='horizontal',
                        width=4.0, height=0.25, dpi=300):
    import os, matplotlib as mpl, matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    if not isinstance(cmap, mpl.colors.Colormap):
        cmap = mpl.cm.get_cmap(cmap)

    cb = mpl.colorbar.ColorbarBase(ax, cmap=cmap, norm=norm, orientation=orientation)

    # 彻底隐藏所有刻度与边框
    cb.ax.get_xaxis().set_visible(False)
    cb.ax.get_yaxis().set_visible(False)
    for spine in cb.ax.spines.values():
        spine.set_visible(False)

    plt.savefig(save_path, format='pdf', bbox_inches='tight', pad_inches=0, transparent=True)
    plt.close(fig)
    print(f"✓ Saved colorbar: {save_path}")

save_phase_layers(rand_model, save_dir="./fig5/phase_layers_rand", cmap="twilight")
save_phase_layers(zero_model, save_dir="./fig5/phase_layers_zero", cmap="twilight")
save_standalone_colorbar(save_path="./fig5/phase_layers_zero/phase_colorbar.pdf", cmap="twilight")
# ——————————————————————————————————————————————————————————
# Todo:用一个样例，生成各层的输出。
sample = train_dataset[0][0].cuda()
def forward(model, x):
    x = model.input_padding(x)
    x = model.pad_prop(x, model.prop0)
    x = model.mods[0](x)
    x = model.pad_prop(x, model.prop1)
    x = model.mods[1](x)
    x = model.pad_prop(x, model.prop2)
    # x = model.mods[2](x)
    # x = model.pad_prop(x, model.prop3)
    # x = model.mods[3](x)
    # x = model.pad_prop(x, model.prop4)
    # x = model.sensor(x)
    # x = model.output_depad(x)
    # x = model.detec(x)
    if x.dim() > 2:
        x = x.squeeze()
    return x
out_rand = forward(rand_model,sample).detach().cpu()
out_zero = forward(zero_model,sample).detach().cpu()
fout_rand = ou.ft2(out_rand)
fout_zero = ou.ft2(out_zero)
I1 = out_rand.abs().numpy()**2
I2 = fout_rand.abs().numpy()**2
I3 = out_zero.abs().numpy()**2
I4 = fout_zero.abs().numpy()**2
def save_pdf_with_physical_scale(data, save_path, title="", cmap="inferno", dpi=600):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(2.5, 2.5), dpi=dpi)
    im = ax.imshow(data, cmap=cmap, origin='lower')
    # ax.set_title(title, fontsize=8)
    ax.axis('off')

    # 独立 colorbar，保留真实能量尺度
    # cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    # cbar.ax.tick_params(labelsize=6, length=0)
    # cbar.outline.set_linewidth(0.4)
    # cbar.set_label("Intensity (a.u.)", fontsize=7)

    plt.savefig(save_path, format='pdf', bbox_inches='tight')
    plt.close(fig)
    print(f"✓ Saved: {save_path}")
save_pdf_with_physical_scale(I1, "./fig5/sample/rand_spatial.pdf", title="Random Init - Spatial")
save_pdf_with_physical_scale(I2, "./fig5/sample/rand_spectrum.pdf", title="Random Init - Spectrum")
save_pdf_with_physical_scale(I3, "./fig5/sample/zero_spatial.pdf", title="Zero Init - Spatial")
save_pdf_with_physical_scale(I4, "./fig5/sample/zero_spectrum.pdf", title="Zero Init - Spectrum")
# ——————————————————————————————————————————————————————————
robust_result_dir = "D:/Optical Neural Network/6-文章/2-稳定性研究/data/fig5"

# 设置适中的增强字体风格
plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 16,
    'axes.linewidth': 1.2,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.width': 1.2,
    'ytick.major.width': 1.2,
    'lines.linewidth': 1.8,
    'lines.markersize': 6,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight'
})
cmap = "inferno"
save_clean_colorbar("./fig5/sample/intensity_colorbar.pdf", cmap=cmap,
                    orientation='horizontal', width=4.0, height=0.25, dpi=300)
output_dir = "./fig5"
os.makedirs(output_dir, exist_ok=True)

