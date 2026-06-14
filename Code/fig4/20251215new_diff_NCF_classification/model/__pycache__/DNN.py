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
# from model.elements import *
from tqdm import tqdm

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt


class DNN:
    def __init__(self, device, config, model, loss_fn=None, optimizer=None, train_dataloader=None, val_dataloader=None,
                 test_dataloader=None):
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.train_loader = train_dataloader
        self.val_loader = val_dataloader
        self.test_loader = test_dataloader
        self.train_losses_epoch = []  # per epoch
        self.train_acc_epoch = []
        self.val_losses_epoch = []  # per epoch
        self.val_acc_epoch = []
        self.learning_rates = []
        self.total_epochs = 0
        self.total_steps = 0
        self.device = device
        self.config = config
        self.train_loss_step = []  # per step
        self.train_acc_step = []
        self.val_loss_step = []  # per step.
        self.val_acc_step = []
        self.detec = IntensitySumInRegions(config, device)

    def loss_cal(self, y, yhat):
        for loss_fn in self.loss_fn:
            if isinstance(loss_fn, nn.CrossEntropyLoss):
                temp = self.detec(y).squeeze()
                return loss_fn(temp, yhat)
            elif isinstance(loss_fn, nn.MSELoss):
                temp = self.detec.weights[..., yhat]
                temp = temp.unsqueeze(dim=0).permute(3, 0, 1, 2)
                return loss_fn(y, temp)
            else:
                temp = self.detec.weights[..., yhat]
                temp = temp.unsqueeze(dim=0).permute(3, 0, 1, 2)
                return loss_fn(y, temp)
    def train(self, optimizer=None, n_epoch=None, best_loss=torch.inf, best_acc=0,
              early_stop=None):
        early_stop_count = 0
        if n_epoch is None:
            n_epoch = self.config['epochs']
        if optimizer:
            self.optimizer = optimizer
        if early_stop is not None:
            self.config['early_stop'] = early_stop
        for epoch in range(n_epoch):
            train_loss_per_epoch = []
            train_acc_per_epoch = []
            self.total_epochs += 1
            self.model.train()
            train_bar = tqdm(self.train_loader, position=0, leave=True)
            for x, yhat in train_bar:  # x:[batch_size,channels,
                # height,width]
                self.total_steps += 1
                self.optimizer.zero_grad()
                x, yhat = x.to(self.device), yhat.to(self.device)
                y = self.model(x)
                loss = self.loss_cal(y, yhat)
                acc = self.accuracy_cal(y, yhat)
                loss.backward()
                self.optimizer.step()
                train_loss_per_epoch.append(loss.detach().item())
                train_acc_per_epoch.append(acc.detach().item())
                self.train_loss_step.append(loss.detach().item())
                self.train_acc_step.append(acc.detach().item())

                train_bar.set_description(f'Epoch [{epoch + 1}/{n_epoch}]')
                train_bar.set_postfix({'loss': f'{loss.detach().item():.6f}',
                                       "acc": f'{acc.detach().item()}'})
            mean_train_loss = sum(train_loss_per_epoch) / len(train_loss_per_epoch)
            mean_train_acc = sum(train_acc_per_epoch) / len(train_acc_per_epoch)
            self.train_losses_epoch.append(mean_train_loss)
            self.train_acc_epoch.append(mean_train_acc)
            if self.val_loader:
                val_loss_per_epoch = []
                val_acc_per_epoch = []
                self.model.eval()
                valid_bar = tqdm(self.val_loader, position=0, leave=True)
                for x, yhat in valid_bar:
                    x, yhat = x.to(self.device), yhat.to(self.device)
                    with torch.no_grad():
                        y = self.model(x)
                        loss = self.loss_cal(y, yhat)
                        acc = self.accuracy_cal(y, yhat)
                        val_loss_per_epoch.append(loss.detach().item())
                        val_acc_per_epoch.append(acc.detach().item())
                        self.val_loss_step.append(loss.detach().item())
                        self.val_acc_step.append(acc.detach().item())
                        valid_bar.set_description(f'Epoch [{epoch + 1}/{n_epoch}]')
                        valid_bar.set_postfix({'loss': f"{loss.detach().item()}:.6f",
                                               "acc": f"{acc.detach().item()}"})
                mean_valid_loss = sum(val_loss_per_epoch) / len(val_loss_per_epoch)
                mean_valid_acc = sum(val_acc_per_epoch) / len(val_acc_per_epoch)
                self.val_losses_epoch.append(mean_valid_loss)
                self.val_acc_epoch.append(mean_valid_acc)

            if self.val_loader:
                if mean_valid_acc > best_acc:
                    best_acc = mean_valid_acc
                    self.save_checkpoints(self.config['model_path'])  # Save your best model
                    print('Saving model with acc {:.7f}...'.format(best_acc))
                    early_stop_count = 0
                else:
                    early_stop_count += 1

                if early_stop_count >= self.config['early_stop']:
                    print('\nModel is not improving, so we halt the training session.')
                    return
            else:
                if mean_train_acc > best_acc:
                    best_acc = mean_train_acc
                    self.save_checkpoints(self.config['model_path'])  # Save your best model
                    print('Saving model with acc {:.7f}...'.format(best_acc))
                    early_stop_count = 0
                else:
                    early_stop_count += 1
                if early_stop_count >= self.config['early_stop']:
                    print('\nModel is not improving, so we halt the training session.')
                    return
            print(
                f"{epoch + 1}/{n_epoch} : mean_train_loss = "
                f"{mean_train_loss}" + " mean_train_acc = " + f"{mean_train_acc}"
                                                              f" mean_valid_loss = "
                                                              f"{mean_valid_loss}" + "mean_valid_acc = " + f"{mean_valid_acc}")

    def predict(self):
        self.model.eval()
        pred, acc = [], []
        with torch.no_grad():
            for x, yhat in self.test_loader:
                x, yhat = x.to(self.device), yhat.to(self.device)
                y = self.model(x)  # batch_size*class_num
                acc.append(self.accuracy_cal(y, yhat))
                pred.append(y.argmax(dim=1))
            acc = torch.tensor(acc)
            pred = torch.cat(pred, dim=0)
        return acc.mean(), pred

    def accuracy_cal(self, y, yhat):  # yhat为True label， y为predicted label
        # y: [batch_size,class_num], yhat: int
        y = self.detec(y).squeeze()
        y = y.argmax(dim=1)  # [batch_size, 1]
        accuracy = (y == yhat).float().mean()
        return accuracy

    def loss_visual(self):
        plt.figure("Epoch")
        plt.plot(self.train_losses_epoch)
        plt.plot(self.val_losses_epoch)
        plt.legend(['train loss VS epoch', 'valid loss VS epoch'])
        plt.xlabel('Epoch_Loss')
        plt.ylabel('Loss')
        plt.figure("Step_Loss_Train")
        plt.plot(self.train_loss_step)
        plt.legend(["train_loss VS step"])
        plt.xlabel('Step')
        plt.ylabel('Loss')

    def accuracy_visual(self):
        plt.figure("Epoch_acc")
        plt.plot(self.train_acc_epoch)
        plt.plot(self.val_acc_epoch)
        plt.legend(['train acc VS eopch', 'valid acc VS epoch'])
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.figure("Step_acc")
        plt.plot(self.train_acc_step)
        plt.plot(self.val_acc_step)
        plt.legend(["train_acc VS step", 'val_acc VS step'])
        plt.xlabel('Step')
        plt.ylabel('Accuracy')

    def save_checkpoints(self, filename):
        # 保存模型
        checkpoint = {'epoch': self.total_epochs,
                      'step': self.total_steps,
                      'model_state_dict': self.model.state_dict(),
                      'optimizer_state_dict': self.optimizer.state_dict(),
                      'train_losses_epoch': self.train_losses_epoch,
                      'train_acc_epoch': self.train_acc_epoch,
                      'val_acc_epoch': self.val_acc_epoch,
                      'val_losses_epoch': self.val_losses_epoch,
                      'train_loss_step': self.train_loss_step,
                      'val_loss_step': self.val_loss_step,
                      'optimizer': self.optimizer,
                      'train_acc_step': self.train_acc_step,
                      'val_acc_step': self.val_acc_step,
                      'config': self.config,
                      'device': self.device,
                      }

        torch.save(checkpoint, filename)
        pass

    def load_checkpoints(self, filename):
        # 加载模型
        checkpoint = torch.load(filename)
        # checkpoint2 = torch.load('saved_model/Dummy_padding.pth')
        # checkpoint['model_state_dict']['propagation.h'] = checkpoint2['model_state_dict']['propagation.h']

        # Restore state for model and optimizer
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        self.total_epochs = checkpoint['epoch']
        self.total_steps = checkpoint['step']
        self.train_losses_epoch = checkpoint['train_losses_epoch']
        self.val_losses_epoch = checkpoint['val_losses_epoch']
        self.train_acc_epoch = checkpoint['train_acc_epoch']
        self.val_acc_epoch = checkpoint['val_acc_epoch']
        self.train_loss_step = checkpoint['train_loss_step']
        self.train_acc_step = checkpoint['train_acc_step']
        self.val_loss_step = checkpoint['val_loss_step']
        self.val_acc_step = checkpoint['val_acc_step']

        self.model.train()  # always use TRAIN for resuming training
        pass


class IntensitySumInRegions(nn.Module):
    def __init__(self, config, device):
        super(IntensitySumInRegions, self).__init__()
        self.centers_ratio = config["class_region_centers"]
        self.size = config["neural_pixels"]
        self.region_pixels = config["class_region_pixels"]
        weights = []
        for center_ratio in self.centers_ratio:
            center = (int(self.size * center_ratio[0]), int(self.size * center_ratio[1]))  # (x,y)
            # gaussian_weight = self.gaussian_weight(center)
            # weights.append(gaussian_weight)
            square_weight = self.square_weight(center)
            weights.append(square_weight)
        self.weights = nn.Parameter(torch.stack(weights, dim=-1).to(device), requires_grad=False)
        pass

    def square_weight(self, center):
        square_weight = torch.zeros(self.size, self.size)
        square_weight[center[1] - self.region_pixels:center[1] + self.region_pixels,
        center[0] - self.region_pixels:center[0] + self.region_pixels] = 1
        return square_weight

    def gaussian_weight(self, center):
        x, y = torch.meshgrid(torch.arange(self.size), torch.arange(self.size), indexing="xy")
        gaussian_weight = torch.exp(-((x - center[0]) ** 2 + (y - center[1]) ** 2) / 2 / self.region_pixels ** 2)
        return gaussian_weight

    def forward(self, x):
        x = torch.unsqueeze(x, dim=-1)
        x = x.expand(*x.shape[:-1], len(self.centers_ratio))
        x = x * self.weights
        x = torch.sum(x, dim=(x.dim() - 3, x.dim() - 2))  # 返回值形状(batch_size, 10)，这里10对应10个数字，存储10个区域的加权能量和
        return x
