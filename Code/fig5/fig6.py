from my_dataset.my_dataset import MyDataset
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

# ————————————————————————————————————————————————
# <editor-fold desc="分类任务28 vs 84频谱计算">
# Todo:28 vs 100 frequency contrast
# 设置样式
plt.rcParams.update({
    "font.size": 10,
    "font.family": "Arial",
    "axes.linewidth": 1,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 1,
    "ytick.major.width": 1,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "savefig.dpi": 300,
    "savefig.bbox": "tight"
})

# 创建文件夹
output_dir = "./fig6"
os.makedirs(output_dir, exist_ok=True)

# 设置随机种子
random.seed(42)
torch.manual_seed(42)

# 加载数据
trans_28 = transforms.Compose([transforms.Resize(28), transforms.ToTensor()])
trans_84 = transforms.Compose([transforms.Resize(84), transforms.ToTensor()])
dataset_28 = torchvision.datasets.MNIST(root='./data', train=True, transform=trans_28, download=True)
dataset_84 = torchvision.datasets.MNIST(root='./data', train=True, transform=trans_84, download=True)

indices_28 = random.sample(range(len(dataset_28)), 100)
indices_84 = random.sample(range(len(dataset_84)), 100)

def compute_avg_spectrum(dataset, indices, target_size=400):
    acc = np.zeros((target_size, target_size))
    for i in indices:
        img = dataset[i][0].squeeze(0).numpy()
        pad = (target_size - img.shape[0]) // 2
        img_padded = np.pad(img, ((pad, target_size - pad - img.shape[0]),
                                  (pad, target_size - pad - img.shape[1])), mode='constant')
        spectrum = np.abs(np.fft.fftshift(np.fft.fft2(img_padded)))**2
        acc += spectrum
    return acc / len(indices)

avg_spec_28 = compute_avg_spectrum(dataset_28, indices_28)
avg_spec_84 = compute_avg_spectrum(dataset_84, indices_84)

# 绘图并保存
fig, axs = plt.subplots(1, 2, figsize=(6, 3))

axs[0].imshow(np.log1p(avg_spec_28), cmap='inferno')
axs[0].set_title("28×28 Input", fontsize=10)
axs[0].axis('off')

axs[1].imshow(np.log1p(avg_spec_84), cmap='inferno')
axs[1].set_title("84×84 Input", fontsize=10)
axs[1].axis('off')

plt.suptitle("Average spatial frequency spectrum of input images", fontsize=11)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig(os.path.join(output_dir, "avg_spectrum_comparison.pdf"), format='pdf')
plt.close()
# </editor-fold>
# ————————————————————————————————————————————————
# <editor-fold desc="回归模型三个，第一层的光场图和频谱图。"
result_dir = f"D:/Optical Neural Network/1-Research/24-鲁棒性研究/code_v10.0.0/results/0620-221352-1_linear_transform_model-SIG2"
model1 = mio.load_model_from_results(result_dir, pth_name=f"net_params_setting1.pth",device='cuda')
model2 = mio.load_model_from_results(result_dir, pth_name=f"net_params_setting2.pth",device='cuda')
model3 = mio.load_model_from_results(result_dir, pth_name=f"net_params_setting3.pth",device='cuda')
def forward(model, x,):
    x = x.to('cuda')
    x = model.input_padding(x)
    x = model.pad_prop(x, model.prop0)
    x = model.mods[0](x)
    x = model.pad_prop(x, model.prop1)
    return x
data = torch.load("./data/linear_trans_dataset.pth")
train_set = MyDataset(data['train'])
sample = train_set[0][0]
out1 = forward(model1, sample).detach().cpu()
out2 = forward(model2, sample).detach().cpu()
out3 = forward(model3, sample).detach().cpu()
# 学术风格配置
plt.rcParams.update({
    "font.size": 10,
    "font.family": "Arial",
    "axes.linewidth": 1,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 1,
    "ytick.major.width": 1,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "savefig.dpi": 300,
    "savefig.bbox": "tight"
})
output_dir = "./fig6"
os.makedirs(output_dir, exist_ok=True)
# 计算频谱图函数
def compute_spectrum(field):
    field_np = field.squeeze().numpy()
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(field_np)))**2
    return np.log1p(spectrum)
# 图像数据
fields = [out1.abs()**2, out2.abs()**2, out3.abs()**2]
spectra = [compute_spectrum(out1), compute_spectrum(out2), compute_spectrum(out3)]
# 画图
fig, axs = plt.subplots(2, 3, figsize=(9, 6))  # 2 rows, 3 columns
titles = ["Model 1", "Model 2", "Model 3"]
for i in range(3):
    axs[0, i].imshow(fields[i].squeeze(), cmap='inferno')
    axs[0, i].set_title(titles[i], fontsize=10)
    axs[0, i].axis('off')

    axs[1, i].imshow(spectra[i], cmap='inferno')
    axs[1, i].axis('off')
axs[0, 0].set_ylabel("Intensity", fontsize=10)
axs[1, 0].set_ylabel("Spectrum", fontsize=10)
plt.suptitle("Optical field and spectrum after the first layer", fontsize=11)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig(os.path.join(output_dir, "field_and_spectrum_layer1.pdf"), format='pdf')
plt.show()
# </editor-fold>
# ————————————————————————————————————————————————
# <editor-fold desc="分类任务28 vs 84鲁棒性曲线">
plt.rcParams.update({
    "font.size": 10,
    "font.family": "Arial",
    "axes.linewidth": 1,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 1,
    "ytick.major.width": 1,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight"
})

# 路径
result_dir = r"D:/Optical Neural Network/6-文章/2-稳定性研究/data/fig6"
acc_path = os.path.join(result_dir, "class_28_vs_84_sx_acc.csv")
loss_path = os.path.join(result_dir, "class_28_vs_84_sx_loss.csv")

# 加载数据
acc_df = pd.read_csv(acc_path)
loss_df = pd.read_csv(loss_path)

# === 绘制 Accuracy 图 ===
plt.figure(figsize=(4, 3))
for model in acc_df['model'].unique():
    sub = acc_df[acc_df['model'] == model]
    plt.plot(sub['sx'], sub['acc'], marker='o', label=model)
plt.xlabel("Shift amount sx (pixel)")
plt.ylabel("Accuracy")
plt.title("Robustness under lateral shift")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(result_dir, "fig6_robustness_acc.pdf"), format='pdf')
plt.close()

# === 绘制 Loss 图 ===
plt.figure(figsize=(4, 3))
for model in loss_df['model'].unique():
    sub = loss_df[loss_df['model'] == model]
    plt.plot(sub['sx'], sub['loss'], marker='s', label=model)
plt.xlabel("Shift amount sx (pixel)")
plt.ylabel("Loss")
plt.title("Loss variation under lateral shift")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(result_dir, "fig6_robustness_loss.pdf"), format='pdf')
plt.close()
# </editor-fold>
# ————————————————————————————————————————————————
# <editor-fold desc="ncf相同回归模型鲁棒性曲线">
# 设置绘图风格
plt.rcParams.update({
    "font.size": 10,
    "font.family": "Arial",
    "axes.linewidth": 1,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 1,
    "ytick.major.width": 1,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight"
})

# 文件路径
result_dir = r"D:/Optical Neural Network/6-文章/2-稳定性研究/data/fig6"
csv_path = os.path.join(result_dir, "regression_same_ncf_sx_loss.csv")
# 读取数据
df = pd.read_csv(csv_path)

# 绘图
plt.figure(figsize=(4, 3))
for model in df['model'].unique():
    sub = df[df['model'] == model]
    plt.plot(sub['sx'], sub['loss'], marker='o', label=model)

plt.xlabel("Shift amount sx (pixel)")
plt.ylabel("Loss")
plt.title("Regression robustness under lateral shift at constant ncf")
plt.legend()
plt.tight_layout()

# 保存为 PDF
plt.savefig(os.path.join(result_dir, "fig_regression_same_ncf_sx_loss.pdf"), format='pdf')
plt.show()
# </editor-fold>
# ————————————————————————————————————————————————