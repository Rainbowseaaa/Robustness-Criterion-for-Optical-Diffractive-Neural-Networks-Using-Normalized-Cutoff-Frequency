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
    return torch.rand(x_pixels ** 2, y_pixels ** 2)*0.2

def permute_matrix(x_pixels: int, y_pixels: int) -> torch.Tensor:
    # 生成随机排列矩阵
    A = torch.zeros(x_pixels ** 2, y_pixels ** 2)
    ind1 = torch.randperm(x_pixels ** 2)
    ind2 = torch.randperm(y_pixels ** 2)
    A[ind1, ind2] = 1
    return  A

def linear_trans_dataset(data: list, A: torch.tensor, x_pixels: int, y_pixels: int) -> list:
    my_dataset = []
    for img, _ in data:
        img = img.squeeze().squeeze()
        img_ = trans(A, img, x_pixels, y_pixels)
        my_dataset.append([img, img_])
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

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    my_transforms = transforms.Compose(
        [transforms.ToTensor(), transforms.Resize((x_pixels, y_pixels)), transforms.RandomRotation(degrees=360)])
    dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=my_transforms)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)


    # A = linear_trans_matrix(x_pixels, y_pixels)
    A = permute_matrix(x_pixels, y_pixels)
    inv_A = torch.linalg.inv(A)

    my_train_dataset = list(dataloader)[:15000]
    my_test_dataset = list(dataloader)[15000:20000]
    H = create_letter_image('h')
    I = create_letter_image('I')
    T = create_letter_image('T')
    my_little_test_dataset = [[H,'h'],
                       [I,'i'],
                       [T,'t']]

    my_train_dataset = linear_trans_dataset(my_train_dataset, A, x_pixels, y_pixels)
    my_test_dataset = linear_trans_dataset(my_test_dataset, A, x_pixels, y_pixels)
    my_little_test_dataset = linear_trans_dataset(my_little_test_dataset, A, x_pixels,
                                          y_pixels)

    torch.save({
        'A': A,
        'inv_A': inv_A,
        'train_data': my_train_dataset,
        'test_data': my_test_dataset,
        'little_test_data': my_little_test_dataset
    }, '5_permute_trans_dataset_01.pth')
