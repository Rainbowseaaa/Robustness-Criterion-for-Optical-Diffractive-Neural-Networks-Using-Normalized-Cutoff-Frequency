from sklearn.model_selection import GridSearchCV
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.transforms.functional as tf
import torchvision
from torch.utils.data import DataLoader, Subset
from torch.utils.data import Dataset
import numpy as np
import os
import matplotlib
import torch.nn.functional as F
from utils.sample_visual import several_sample_visual_for_classification
from model import optical_unit,DNN1,my_loss_function
from my_dataset.my_dataset import MyDataset
from utils.utils import *
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import GridSearchCV
def gen_coor(sps):
    c = []
    l = sps['layer_params']
    for i in range(len(l)):
        c.append(optical_unit.FreDomainCoordinate(l[i]['Ny_s'], l[i]['Ny_e'], l[i]['Nx_s'],l[i]['Nx_e'], l[i]['py'], l[i]['px'], device))
    return c
class WrappedModel(BaseEstimator, ClassifierMixin):
    def __init__(self, lr=0.001,):
        self.lr = lr
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = DNN1.Dmodel(sps, mps, self.device, coor)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.loss_fn = [nn.CrossEntropyLoss(reduction="mean")]
        self.diff_nn = DNN1.DNN(self.device, sps, mps, coor, self.model, loss_fn=self.loss_fn,
                                optimizer=self.optimizer, train_dataloader=train_dataloader,
                                val_dataloader=test_dataloader,
                                test_dataloader=test_dataloader)

    def fit(self,X,y):
        # 这里需要实现模型的训练逻辑
        self.diff_nn.train(optimizer=self.optimizer, n_epoch=5)
        return self

    def predict(self,X):
        # 这里需要实现模型的预测逻辑
        accs,predictions = self.diff_nn.predict()
        return predictions.cpu().numpy()
if __name__ == "__main__":
    # TODO:configurations
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mps = { # model parameters
        "layers_num": 4,  # hidden layer数
        "residual_num": [],  # residual layer 编号列表
        'residual_ratio': 1,  # 残差比例
        "model_path": "mask.pth",  # 模型存储路径
        "train_valid_split_ratio": 0.98,  # 训练集和验证集比例
        "dropout": 0,  # dropout比例
        "batch_size": 64,  # minibatch大小，建议2的n次方
        "epochs": 10,  # 训练轮次
        "lr": 0.001,  # 学习率
        "early_stop": 1000,  # 早停数
        "num_workers": 2,  # 推荐CPU核心数-1或-2
        "seed": 318,  # 随机数种子
        # "class_region_centers": [[0.2, 0.2], [0.5, 0.2], [0.8, 0.2]],
        "class_region_centers": [[0.3, 0.25], [0.5, 0.25], [0.7, 0.25],
                                 [0.2, 0.5], [0.4, 0.5], [0.6, 0.5], [0.8, 0.5],
                                 [0.3, 0.75], [0.5, 0.75], [0.7, 0.75]
                                 ],         # 不同类区域的中心坐标(百分比,(x,y))
        "class_region_pixels": 3  # 分类区域单边大小
    }
    scale_factor = 1  # 整体放缩因子，一般为1
    inp_params = {
            'Ny_s': int(-50*scale_factor),
            'Ny_e': int(49*scale_factor),
            'Nx_s': int(-50*scale_factor),
            'Nx_e': int(49*scale_factor),
            'px': 8e-6/scale_factor,
            'py': 8e-6/scale_factor
        }  # 输入面大小, [y,x]
    slm_params = {
            'Ny_s': int(-50*scale_factor),
            'Ny_e': int(49*scale_factor),
            'Nx_s': int(-50*scale_factor),
            'Nx_e': int(49*scale_factor),
            'px': 8e-6/scale_factor,
            'py': 8e-6/scale_factor
        }
    cam_params = {
            'Ny_s': int(-50*scale_factor),
            'Ny_e': int(49*scale_factor),
            'Nx_s': int(-50*scale_factor),
            'Nx_e': int(49*scale_factor),
            'px': 8e-6/scale_factor,
            'py': 8e-6/scale_factor
        }
    sps = {  # system parameters
        "lambda": torch.tensor(532e-9, device=device),  # 波长，单位都是m
        "distance": [10e-3,]*5,  # 层间距
        "method": ['APM',]*5,  # 传播方法 APM, SAPM, Bluestein
        "image_pixels": 50,
        "layer_params": [inp_params]+[slm_params]*mps["layers_num"]+[cam_params],
        "shiftx": [0,0,0,0,0],
        "shifty": [0,0,0,0,0],
        "discretion": False,  # 是否对slm相位离散化
        "discretion_bits": 10,  # 离散化位深
    }
    coor = gen_coor(sps)

    # TODO:print fresnel number
    Fresnel_number = 8e-6 ** 2 / (sps["distance"][0] * sps["lambda"])
    N_thre = 1 / Fresnel_number
    print(f"N_thre=n:{N_thre}")
    # TODO: coordinate


    # TODO:same seed
    # same_seed(mps["seed"])
    # TODO: Dataloader
    transform = transforms.Compose(
        [transforms.RandomResizedCrop(size=sps["image_pixels"], scale=(1, 1)),
         # transforms.RandomRotation((-5, 5)),
         transforms.ToTensor(),
         # transforms.Lambda(binarize),
         # transforms.RandomAffine(degrees=0, translate=(0.05, 0.05))
         ])
    dataset = torchvision.datasets.FashionMNIST("./data", train=True, transform=transform, download=True)
    # dataset = filter_dataset(dataset, [6])
    # train_dataset, valid_dataset = train_valid_split(dataset, mps["train_valid_split_ratio"], seed=mps['seed'])

    train_dataloader = DataLoader(dataset=dataset, batch_size=mps["batch_size"],
                                  num_workers=mps["num_workers"],
                                  shuffle=True, pin_memory=True,
                                  prefetch_factor=10, persistent_workers=True)
    # valid_dataloader = DataLoader(dataset=valid_dataset, batch_size=mps["batch_size"],
    #                               num_workers=mps["num_workers"],
    #                               shuffle=True, pin_memory=True,
    #                               prefetch_factor=10, persistent_workers=True)
    test_dataset = torchvision.datasets.FashionMNIST("./data", train=False,
                                              transform=transform, download=True)
    # test_dataset = filter_dataset(test_dataset, [9])
    test_dataloader = DataLoader(dataset=test_dataset, batch_size=mps["batch_size"],
                                 num_workers=mps["num_workers"], shuffle=False, pin_memory=True, prefetch_factor=10, persistent_workers=True)
    # TODO:Model build
    model = DNN1.Dmodel(sps, mps, device, coor)
    loss_fn = [nn.CrossEntropyLoss(reduction="mean")]
    diff_nn = DNN1.DNN(device, sps, mps, coor, model, loss_fn=loss_fn,
                  optimizer=None, train_dataloader=train_dataloader,
                  val_dataloader=test_dataloader,
                  test_dataloader=test_dataloader)


    # 定义超参数搜索空间
    param_grid = {
        'lr': [0.0001, 0.001, 0.01, 0.00001]
    }
    # 创建GridSearchCV对象
    grid_search = GridSearchCV(estimator=WrappedModel(), param_grid=param_grid, cv=3,
                               scoring='accuracy')
    grid_search.fit(dataset, dataset.targets.cpu())
    print(f"Best learning rate: {grid_search.best_params_['lr']}")