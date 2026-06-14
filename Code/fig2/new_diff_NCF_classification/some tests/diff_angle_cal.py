# Editor: WangNing
# Date:2024/7/9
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
from model.optical_unit import *
from model.DNN1 import *
from my_dataset.my_dataset import MyDataset

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from utils.RSprop import rsProp

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = {
        "lambda": 532e-9,  # 所有单位都是m
        "distance": 1e-3,
        "seed": 555,
        "image_pixels": 200,
        "neural_pixels": 200,
        "scale_factor": 1,
        "n_pad": 0,
        "model_path": "model.pth",
    }
    config['n_pad'] = int(config["n_pad"] * config["scale_factor"])
    config["neural_pixels"] = int(config["neural_pixels"] * config["scale_factor"])  # 缩放后的SLM pixel num
    config["img_scaled_pixels"] = int(config["image_pixels"] * config["scale_factor"])  # 图像缩放后的pixel num
    config["total_cal_pixels"] = int(config["neural_pixels"] + 2 * config["n_pad"])  # 整个计算的面pixel num

    config["pixel_pitch"] = 20e-6 / config["scale_factor"]  # pixel pitch为什么要除以scale?
    # config["img_size"] = config["img_scaled_pixels"] * config["pixel_pitch"]  # 像面大小
    config["total_size"] = config["total_cal_pixels"] * config["pixel_pitch"]  # 角谱传播计算的平面大小

    # 角谱计算方法
    d = [2e-3, 5e-3, 10e-3, 80e-3]
    outp = []
    fig0, ax0 = plt.subplots(1, 4)
    for i,d_ in enumerate(d):
        config["distance"] = d_
        coor = FreDomainCoordinate(config, device)
        p = Propagator(config, device, coor)
        inp = torch.zeros(coor.pixel_num, coor.pixel_num)
        inp[100, 100] = 1
        outp.append(p.forward(inp.to(device)))
        ax0[i].plot(outp[i].abs().cpu()[100, :]**2)
        ax0[i].set_title(f'd = {d_}, pixel_pitch = {config["pixel_pitch"]}, n = {config["lambda"]*d_/config["pixel_pitch"]**2:.2f}')
    fig0.show()
    