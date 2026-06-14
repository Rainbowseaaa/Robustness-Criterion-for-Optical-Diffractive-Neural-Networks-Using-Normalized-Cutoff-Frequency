import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib
from torch.utils.data import DataLoader
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np


def linear_trans_matrix(x_pixels: int, y_pixels: int) -> torch.Tensor:
    # 生成线性变换矩阵
    A = torch.rand(x_pixels ** 2, y_pixels ** 2)
    return A

def permute_matrix(x_pixels: int, y_pixels: int) -> torch.Tensor:
    # 生成随机排列矩阵
    A = torch.zeros(x_pixels ** 2, y_pixels ** 2)
    ind1 = torch.randperm(x_pixels ** 2)
    ind2 = torch.randperm(y_pixels ** 2)
    A[ind1, ind2] = 1
    return A

def linear_trans_dataset(number, A: torch.tensor, x_pixels: int, y_pixels: int) -> list:
    my_dataset = []
    for i in range(number):
        inpu = torch.rand(x_pixels, y_pixels)
        inpu = inpu/inpu.mean()
        outpu = trans(A, inpu, x_pixels, y_pixels)
        outpu = outpu/outpu.sum()*inpu.sum()
        my_dataset.append([inpu, outpu])
    return my_dataset
    pass


def trans(A: torch.tensor, data: torch.tensor, x_pixels: int, y_pixels: int)->torch.tensor:
    data_ = data.view(-1)
    data_ = torch.matmul(A, data_)
    data_ = data_.view(x_pixels, y_pixels)
    return data_


def create_letter_image(l, size=8):
    bg = torch.zeros(size, size)
    if l=='h' or l=='H':
        data = bg
        data[1:7,1:3]=1
        data[3:5,1:6]=1
        data[1:7,5:7]=1
    if l == "I" or l == "i":
        data = bg
        data[1:7,3:5] = 1
        data[1:2,1:7] = 1
        data[6:7,1:7] = 1
    if l == "T" or l == "t":
        data = bg
        data[1:3, 1:7] = 1
        data[1:7, 3:5] = 1
    return data


# 示例


# 示例

if __name__ == '__main__':
    x_pixels, y_pixels = 8, 8

    A = linear_trans_matrix(x_pixels, y_pixels)
    # A = permute_matrix(x_pixels, y_pixels)
    inv_A = torch.linalg.inv(A)

    my_train_dataset = linear_trans_dataset(4000, A, x_pixels, y_pixels)
    my_test_dataset = linear_trans_dataset(1000, A, x_pixels, y_pixels)

    # torch.save({'train': my_train_dataset, 'valid': my_test_dataset}, '../data/linear_trans_dataset.pth')
