# Editor: WangNing
# Date:2024/7/9
# 分类任务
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
from . import my_loss_function
import random
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from .optical_unit import *

class residual_layer(nn.Module):
    def __init__(self, mod_layer, mps):
        super(residual_layer, self).__init__()
        self.f = mod_layer
        self.residual_ratio = mps['residual_ratio']

    def forward(self, x):
        return self.f(x) + self.residual_ratio * x

class Dmodel(nn.Module):
    def __init__(self, sps, mps, device, coordinate):
        super(Dmodel, self).__init__()
        self.sps = sps
        self.mps = mps
        self.names = ['mod_' + str(i + 1) for i in range(mps['layers_num'])]
        self.pad_x = int((coordinate[0].Nx - sps["image_pixels"]) // 2)
        self.pad_y = int((coordinate[0].Ny - sps["image_pixels"]) // 2)
        for i in range(mps['layers_num']):
            if i in mps['residual_num']:
                setattr(self, f'mod_{i + 1}', residual_layer(Modulator(
                    sps, coordinate.c[i+1], device), mps))
            else:
                setattr(self, f'mod_{i + 1}', Modulator(sps, coordinate[i+1], device))
        for i in range(len(sps['distance'])):
            if sps['method'][i] == 'APM':
                setattr(self, f'prop_{i}', Propagator(sps['lambda'], coordinate[i],
                                                      sps['distance'][i], device))
            elif sps['method'][i] == 'SAPM':
                # 非等间隔传播
                setattr(self, f'prop_{i}', Propagator2(sps['lambda'], coordinate[i], coordinate[i + 1],
                                                       sps['distance'][i], device))
            elif sps['method'][i] == 'Bluestein':
                setattr(self, f'prop_{i}', BluesteinPropagator(sps['lambda'],
                                                               coordinate[i],
                                                               coordinate[i + 1],
                                                               d=sps['distance'][i], device=device))
        self.sensor = sensor()
        self.layer_outputs = []
        self.handles = []
        self.dropout = ComplexDropout(p=mps['dropout'])
        self.detec = IntensitySumInRegions(coordinate, mps, device)

    def visual_mask(self):
        masks = []
        for i in range(len(self.names)):
            layer = getattr(self, self.names[i])
            if isinstance(layer, residual_layer):
                layer = getattr(layer, "f")
            mask = getattr(layer, "mask")
            mask = torch.angle(torch.exp(1j * 2 * torch.pi * torch.sigmoid(mask)))
            masks.append(mask.detach().cpu())
        return masks

        # 输出钩子函数，用于查看每一层位置处的光强

    def hook(self, module, input, output):
        self.layer_outputs.append(input[0].detach().clone())

    def hook_register(self):
        for name in self.names:
            self.handles.append(getattr(self, name).register_forward_hook(
                self.hook))
        pass
    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()
        # 清空 handles 列表，避免重复移除
        self.handles.clear()
    def padd(self, x):
        x = F.pad(x, pad=(self.pad_x, self.pad_x, self.pad_y, self.pad_y))
        return x
    def set_seed(self, seed=42):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

    def forward(self, x):
        x = self.padd(x) # 为了角谱计算精度，进行补零
        # temp = x.abs()
        # x = x/torch.mean(temp,dim=(-2,-1),keepdim=True)
        x = self.prop_0(x)
        for i in range(self.mps['layers_num']):
            x = self.dropout(x)
            x = getattr(self, f'mod_{i + 1}')(x, self.sps['shiftx'][i], self.sps['shifty'][i])
            x = getattr(self, f'prop_{i + 1}')(x)
        x = self.sensor(x)  # 计算光强
        y = self.detec(x).squeeze()
        return y, x  # 去掉channel维度


class ComplexDropout(torch.nn.Module):
    def __init__(self, p=0.5, inplace=False):
        super(ComplexDropout, self).__init__()
        self.dropout = torch.nn.Dropout(p=p, inplace=inplace)


    def forward(self, x):
        x = self.dropout(x.abs())*torch.exp(1j*x.angle())
        return x
class DNN:
    def __init__(self, device='cpu',sps=None, mps=None, coor=None,model=None, loss_fn=None,
                 optimizer=None, scheduler=None,train_dataloader=None,
                 val_dataloader=None,
                 test_dataloader=None):

        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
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
        self.coor = coor
        self.sps = sps
        self.mps = mps
        self.train_loss_step = []  # per step
        self.train_acc_step = []
        self.val_loss_step = []  # per step.
        self.val_acc_step = []
        if mps:
            self.l = nn.Linear(100,10,device=device)
    def accuracy_cal(self, y, yhat):  # yhat为True label， y为predicted label
        # y: [batch_size,class_num], yhat: int
        temp = y.argmax(dim=1)  # [batch_size, 1]
        accuracy = (temp == yhat).float().mean()
        return accuracy
    def train(self, optimizer=None, scheduler=None, n_epoch=None, best_loss=torch.inf,
              best_acc=0, early_stop=None):
        early_stop_count = 0
        if n_epoch is None:
            n_epoch = self.mps['epochs']
        if optimizer:
            self.optimizer = optimizer
        if scheduler:
            self.scheduler = scheduler
        if early_stop is not None:
            self.mps['early_stop'] = early_stop
        for epoch in range(n_epoch):
            train_loss_per_epoch = []
            train_acc_per_epoch = []
            self.total_epochs += 1
            self.model.train()
            train_bar = tqdm(self.train_loader, position=0, leave=True)
            for x, yhat in train_bar:  # x:[batch_size,channels, height,width]
                self.total_steps += 1
                self.optimizer.zero_grad()
                x, yhat = x.to(self.device), yhat.to(self.device)
                y, CCD = self.model(x)
                loss = self.loss_fn(y, yhat)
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
            mean_train_loss = sum(train_loss_per_epoch) / len(
                train_loss_per_epoch)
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
                        y, CCD = self.model(x)
                        loss = self.loss_fn(y, yhat)
                        acc = self.accuracy_cal(y, yhat)
                        val_loss_per_epoch.append(loss.detach().item())
                        val_acc_per_epoch.append(acc.detach().item())
                        self.val_loss_step.append(loss.detach().item())
                        self.val_acc_step.append(acc.detach().item())
                        valid_bar.set_description(
                            f'Epoch [{epoch + 1}/{n_epoch}]')
                        valid_bar.set_postfix(
                            {'loss': f"{loss.detach().item()}:.6f",
                             "acc": f"{acc.detach().item()}"})
                mean_valid_loss = sum(val_loss_per_epoch) / len(
                    val_loss_per_epoch)
                mean_valid_acc = sum(val_acc_per_epoch) / len(val_acc_per_epoch)
                self.val_losses_epoch.append(mean_valid_loss)
                self.val_acc_epoch.append(mean_valid_acc)
                if self.scheduler:
                    self.scheduler.step()
                    print(f'learning rate: {self.scheduler.get_last_lr()}')
            if self.val_loader:
                if mean_valid_acc > best_acc:
                    best_acc = mean_valid_acc
                    self.save_checkpoints(
                        self.mps['model_path'])  # Save your best model
                    print('Saving model with acc {:.7f}...'.format(best_acc))
                    early_stop_count = 0
                else:
                    early_stop_count += 1

                if early_stop_count >= self.mps['early_stop']:
                    print(
                        '\nModel is not improving, so we halt the training session.')
                    return
            else:
                if mean_train_acc > best_acc:
                    best_acc = mean_train_acc
                    self.save_checkpoints(
                        self.mps['model_path'])  # Save your best model
                    print('Saving model with acc {:.7f}...'.format(best_acc))
                    early_stop_count = 0
                else:
                    early_stop_count += 1
                if early_stop_count >= self.mps['early_stop']:
                    print(
                        '\nModel is not improving, so we halt the training session.')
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
                      'sps': self.sps,
                      'mps': self.mps,
                      'device': self.device,
                      'coor': self.coor,
                      }

        torch.save(checkpoint, filename)
        pass

    def load_checkpoints(self, filename):
        # 加载模型
        checkpoint = torch.load(filename, map_location=self.device, weights_only=False)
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
        self.sps = checkpoint['sps']
        self.mps = checkpoint['mps']
        self.coor = checkpoint['coor']
        self.model.train()  # always use TRAIN for resuming training
        pass



