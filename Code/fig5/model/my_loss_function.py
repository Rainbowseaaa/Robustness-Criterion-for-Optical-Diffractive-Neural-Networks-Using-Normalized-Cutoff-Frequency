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
import random

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt


class energy_efficiency(nn.Module):
    def __init__(self, alpha=1e-3):
        super(energy_efficiency, self).__init__()
        self.alpha = alpha
    def forward(self, input, output):
        """
        :param input:   输入面分布
        :param output:  探测区域光强
        :return:
        """
        in_Energy = torch.sum(input, dim=(-1, -2))
        if len(in_Energy.shape) == 2:
            in_Energy = in_Energy.squeeze()
        out_Energy = torch.amax(output, dim=(-1))
        temp = out_Energy / in_Energy
        if temp.mean() < self.alpha:
            loss = -torch.log(out_Energy / in_Energy)
        else:
            loss = 1-temp
        return loss.mean()
