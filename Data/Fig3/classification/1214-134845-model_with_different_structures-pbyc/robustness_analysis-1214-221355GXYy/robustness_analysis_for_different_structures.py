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
from train_with_different_params import model
import inspect

def config(result_dir, prex, shiftx=None, shifty=None, shiftz=None):
    args = {'shiftx': shiftx, 'shifty': shifty, 'shiftz': shiftz, 'model_prefix': prex}
    characters = string.ascii_letters + string.digits
    random_string = "".join(random.choice(characters) for i in range(4))
    current_time = datetime.now().strftime("%m%d-%H%M%S")
    exp_name = current_time + random_string
    eva_result_dir = f"{result_dir}/robustness_analysis-{exp_name}"
    os.makedirs(eva_result_dir, exist_ok=True)
    args["result_dir"] = eva_result_dir
    set_logger(eva_result_dir)
    if "__file__" in globals():
        current_py = os.path.abspath(__file__)
    else:
        # notebook 或交互式下的兜底
        current_py = os.path.abspath(inspect.getfile(inspect.currentframe()))
    shutil.copy(current_py, os.path.join(eva_result_dir, os.path.basename(current_py)))
    return args


def forward(model, x, shiftx=None, shifty=None):
    if shifty is None:
        shifty = [0] * 100
    if shiftx is None:
        shiftx = [0] * 100
    x = x.to(model_args['device'])
    x = model.input_padding(x)
    x = model.pad_prop(x, model.prop0)
    x = model.mods[0](x, shiftx[0], shifty[0])
    x = model.pad_prop(x, model.prop1)
    x = model.mods[1](x, shiftx[1], shifty[1])
    x = model.pad_prop(x, model.prop2)
    x = model.mods[2](x, shiftx[2], shifty[2])
    x = model.pad_prop(x, model.prop3)
    x = model.mods[3](x, shiftx[3], shifty[3])
    x = model.pad_prop(x, model.prop4)
    s = model.sensor(x)
    s = model.output_depad(s)
    x = model.detec(s)
    if x.dim() > 2:
        x = x.squeeze(1)
    return x, s


def evaluate_robustness(args, model, model_args, layer_num=[0], shiftxs=[], shiftys=[], shiftzs=[]):
    trans = transforms.Compose([
        transforms.Resize(model.param['image_res']),
        transforms.ToTensor(),
    ])
    dataset = torchvision.datasets.MNIST(root='./data', train=False, transform=trans, download=True)
    dataloader = DataLoader(dataset=dataset, batch_size=128, num_workers=2, shuffle=False, persistent_workers=True)
    cri_1 = nn.CrossEntropyLoss()
    prefix = args['model_prefix']
    with torch.no_grad():
        if len(shiftxs) != 0:
            sx_accs = []
            sx_losses = []
            for l in layer_num:
                shiftx = shiftxs[l]
                for sx in shiftx:
                    sx_layers = [0] * model.layers_num
                    # sx输入单位是待归一化的单位
                    norm_factor = model.coor[0].px
                    # norm_factor = 1
                    sx_layers[l] = sx * norm_factor  # 由sx换算到m单位np.sqrt(model.distance[0])/
                    sx_layers[l] = sx_layers[l] / model.coor[0].px  # 换算到像素单位
                    right = 0
                    losses = []
                    for x, y in dataloader:
                        x, y = x.to(model_args['device']), y.to(model_args['device'])
                        pred, image = forward(model, x, shiftx=sx_layers)
                        losses.append(cri_1(pred, y).item())
                        right += (pred.argmax(1) == y).float().sum().item()
                    sx_accs.append({'l': l, 'sx': sx.item(), 'acc': right / len(dataset), 'model': prefix})
                    sx_losses.append({'l': l, 'sx': sx.item(), 'loss': np.mean(losses), 'model': prefix})
                    logging.info(
                        f"Model: {prefix}, Layer: {l}, Shiftx: {sx}, Loss: {np.mean(losses)}, Accuracy: {right / len(dataset)}")
            pd.DataFrame(sx_accs).to_csv(f"{args['result_dir']}/sx_acc.csv", mode='a',
                                         header=not os.path.exists(f"{args['result_dir']}/sx_acc.csv"), index=False)
            pd.DataFrame(sx_losses).to_csv(f"{args['result_dir']}/sx_loss.csv", mode='a',
                                           header=not os.path.exists(f"{args['result_dir']}/sx_loss.csv"), index=False)

        if len(shiftys) != 0:
            sy_accs = []
            sy_losses = []
            for l in layer_num:
                shifty = shiftys[l]
                for sy in shifty:
                    sy_layers = [0] * model.layers_num
                    # sx输入单位是待归一化的单位
                    norm_factor = model.coor[0].py
                    # norm_factor = 1
                    sy_layers[l] = sy * norm_factor  # 由sx换算到m单位np.sqrt(model.distance[0])/
                    sy_layers[l] = sy_layers[l] / model.coor[0].py  # 换算到像素单位
                    right = 0
                    losses = []
                    for x, y in dataloader:
                        x, y = x.to(model_args['device']), y.to(model_args['device'])
                        pred, image = forward(model, x, shifty=sy_layers)
                        losses.append(cri_1(pred, y).item())
                        right += (pred.argmax(1) == y).float().sum().item()
                    sy_accs.append({'l': l, 'sy': sy.item(), 'acc': right / len(dataset), 'model': prefix})
                    sy_losses.append({'l': l, 'sy': sy.item(), 'loss': np.mean(losses), 'model': prefix})
                    logging.info(
                        f"Model: {prefix}, Layer: {l}, Shifty: {sy}, Loss: {np.mean(losses)}, Accuracy: {right / len(dataset)}")
            pd.DataFrame(sy_accs).to_csv(f"{args['result_dir']}/sy_acc.csv", mode='a',
                                         header=not os.path.exists(f"{args['result_dir']}/sy_acc.csv"), index=False)
            pd.DataFrame(sy_losses).to_csv(f"{args['result_dir']}/sy_loss.csv", mode='a',
                                           header=not os.path.exists(f"{args['result_dir']}/sy_loss.csv"), index=False)

        if len(shiftzs) != 0:
            d0 = copy.deepcopy(model.distance)
            sz_accs = []
            sz_losses = []
            for l in layer_num:
                shiftz = shiftzs[l]
                for sz in shiftz:
                    model.distance = copy.deepcopy(d0)
                    right = 0
                    losses = []
                    norm_factor_z = model.coor[0].px**2/532e-9
                    # norm_factor_z = 1
                    model.distance[l] = model.distance[l] + sz * norm_factor_z
                    model.distance[l+1] = model.distance[l+1] - sz * norm_factor_z
                    model.prop0 = ou.Propagator(model.lamb, model.coor[0], model.distance[0], model_args['device'])
                    model.prop1 = ou.Propagator(model.lamb, model.coor[1], model.distance[1], model_args['device'])
                    model.prop2 = ou.Propagator(model.lamb, model.coor[2], model.distance[2], model_args['device'])
                    model.prop3 = ou.Propagator(model.lamb, model.coor[3], model.distance[3], model_args['device'])
                    model.prop4 = ou.Propagator(model.lamb, model.coor[4], model.distance[4], model_args['device'])
                    for x, y in dataloader:
                        x, y = x.to(model_args['device']), y.to(model_args['device'])
                        pred, image = forward(model, x)
                        losses.append(cri_1(pred, y).item())
                        right += (pred.argmax(1) == y).float().sum().item()
                    sz_accs.append({'l': l, 'sz': sz.item(), 'acc': right / len(dataset), 'model': prefix})
                    sz_losses.append({'l': l, 'sz': sz.item(), 'loss': np.mean(losses), 'model': prefix})
                    logging.info(
                        f"Model: {prefix}, Layer: {l}, Shiftz: {sz}, Loss: {np.mean(losses)}, Accuracy: {right / len(dataset)}")
            pd.DataFrame(sz_accs).to_csv(f"{args['result_dir']}/sz_acc.csv", mode='a',
                                         header=not os.path.exists(f"{args['result_dir']}/sz_acc.csv"), index=False)
            pd.DataFrame(sz_losses).to_csv(f"{args['result_dir']}/sz_loss.csv", mode='a',
                                           header=not os.path.exists(f"{args['result_dir']}/sz_loss.csv"), index=False)

def visualize_shift_results(args, n_average=3, acc_filename='combined_acc_impact.png',
                            loss_filename='combined_loss_impact.png'):
    plt.rcParams.update({
        'font.size': 10,
        'font.family': 'Arial',
        'axes.linewidth': 1,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.width': 1,
        'ytick.major.width': 1,
        'lines.linewidth': 1.5,
        'lines.markersize': 6
    })

    result_dir = args['result_dir']
    directions = ['sx', 'sy', 'sz']
    available_dirs = [d for d in directions if os.path.exists(os.path.join(result_dir, f"{d}_acc.csv"))]

    if not available_dirs:
        print("No result files found.")
        return

    sample_df = pd.read_csv(os.path.join(result_dir, f"{available_dirs[0]}_acc.csv"))
    layers = sorted(sample_df['l'].unique())
    num_rows = len(available_dirs)
    num_cols = len(layers)

    # ==== 用来存所有 group 平均后的数据 ====
    acc_summary_list = []   # 用来存 acc 的 group 平均
    loss_summary_list = []  # 用来存 loss 的 group 平均

    # === ACCURACY FIG ===
    fig_acc, axes_acc = plt.subplots(num_rows, num_cols, figsize=(6 * num_cols, 4 * num_rows))
    if num_rows == 1 and num_cols == 1:
        axes_acc = np.array([[axes_acc]])
    elif num_rows == 1:
        axes_acc = np.array([axes_acc])
    elif num_cols == 1:
        axes_acc = np.array([[ax] for ax in axes_acc])

    # === LOSS FIG ===
    fig_loss, axes_loss = plt.subplots(num_rows, num_cols, figsize=(6 * num_cols, 4 * num_rows))
    if num_rows == 1 and num_cols == 1:
        axes_loss = np.array([[axes_loss]])
    elif num_rows == 1:
        axes_loss = np.array([axes_loss])
    elif num_cols == 1:
        axes_loss = np.array([[ax] for ax in axes_loss])

    for row_idx, dir in enumerate(available_dirs):
        for col_idx, l in enumerate(layers):
            acc_df = pd.read_csv(os.path.join(result_dir, f"{dir}_acc.csv"))
            loss_df = pd.read_csv(os.path.join(result_dir, f"{dir}_loss.csv"))

            acc_layer = acc_df[acc_df['l'] == l]
            loss_layer = loss_df[loss_df['l'] == l]

            # 提取所有唯一模型编号并分组
            model_list = list(dict.fromkeys(acc_layer['model']))
            # 这里假设每 n_average 个 model 是同一结构
            group_count = len(model_list) // n_average
            grouped_models = [model_list[i * n_average:(i + 1) * n_average] for i in range(group_count)]
            group_names = [f"Model-{i + 1}" for i in range(group_count)]

            ax_acc = axes_acc[row_idx, col_idx]
            ax_loss = axes_loss[row_idx, col_idx]

            for group, group_name in zip(grouped_models, group_names):
                # 取 group 中所有编号对应的数据
                acc_group_df = acc_layer[acc_layer['model'].isin(group)]
                loss_group_df = loss_layer[loss_layer['model'].isin(group)]

                # 按 shift 聚合平均（这里的 dir 是 sx/sy/sz）
                acc_mean = acc_group_df.groupby(dir, as_index=False)['acc'].mean()
                loss_mean = loss_group_df.groupby(dir, as_index=False)['loss'].mean()

                # ========= 把平均后的结果保存到列表，方便最后写 csv =========
                # acc
                acc_tmp = acc_mean.copy()
                acc_tmp.rename(columns={dir: 'shift', 'acc': 'acc_mean'}, inplace=True)
                acc_tmp['direction'] = dir   # sx/sy/sz
                acc_tmp['layer'] = l
                acc_tmp['group'] = group_name
                acc_summary_list.append(acc_tmp)

                # loss
                loss_tmp = loss_mean.copy()
                loss_tmp.rename(columns={dir: 'shift', 'loss': 'loss_mean'}, inplace=True)
                loss_tmp['direction'] = dir
                loss_tmp['layer'] = l
                loss_tmp['group'] = group_name
                loss_summary_list.append(loss_tmp)
                # =====================================================

                # Normalize acc
                acc_values = acc_mean['acc'].values
                acc_norm = acc_values #/ acc_values.max() if acc_values.max() > 0 else acc_values

                ax_acc.plot(acc_mean[dir], acc_norm, marker='o', label=group_name)
                ax_loss.plot(loss_mean[dir], loss_mean['loss'], marker='s', linestyle='--', label=group_name)

            # ACC plot settings
            ax_acc.set_ylabel("Normalized Accuracy")
            ax_acc.set_xlabel(f"{dir} (shift)")
            ax_acc.set_title(f"{dir.upper()} Shift - Layer {l}")
            ax_acc.legend(loc='upper left', fontsize=8)
            ax_acc.grid(False)

            # LOSS plot settings
            ax_loss.set_ylabel("Loss")
            ax_loss.set_xlabel(f"{dir} (shift)")
            ax_loss.set_title(f"{dir.upper()} Shift - Layer {l}")
            ax_loss.legend(loc='upper left', fontsize=8)
            ax_loss.grid(False)

    plt.tight_layout()
    acc_path = os.path.join(result_dir, acc_filename)
    fig_acc.savefig(acc_path, dpi=600, bbox_inches='tight')
    logging.info(f"Accuracy figure saved to {acc_path}")

    plt.tight_layout()
    loss_path = os.path.join(result_dir, loss_filename)
    fig_loss.savefig(loss_path, dpi=600, bbox_inches='tight')
    logging.info(f"Loss figure saved to {loss_path}")

    # ========== 最后把所有 group 平均结果写成 csv ==========
    if acc_summary_list:
        acc_summary_df = pd.concat(acc_summary_list, ignore_index=True)
        # 调整列顺序更好看一点
        acc_summary_df = acc_summary_df[['direction', 'layer', 'group', 'shift', 'acc_mean']]
        acc_csv_path = os.path.join(result_dir, 'grouped_acc_mean.csv')
        acc_summary_df.to_csv(acc_csv_path, index=False)
        logging.info(f"Grouped accuracy means saved to {acc_csv_path}")

    if loss_summary_list:
        loss_summary_df = pd.concat(loss_summary_list, ignore_index=True)
        loss_summary_df = loss_summary_df[['direction', 'layer', 'group', 'shift', 'loss_mean']]
        loss_csv_path = os.path.join(result_dir, 'grouped_loss_mean.csv')
        loss_summary_df.to_csv(loss_csv_path, index=False)
        logging.info(f"Grouped loss means saved to {loss_csv_path}")
    # =====================================================

import utils.model_io as mio
if __name__ == '__main__':
    result_dir = f"./results/1214-134845-model_with_different_structures-pbyc"
    with open(f"{result_dir}/config.yml", "r") as f:
        model_args = yaml.load(f, Loader=yaml.Loader)
    layer_num = [0,1,2,3]
    # x\y方向一起分析，z方向单独分析
    norm_factor = 8e-6
    # ncf=0.6,xy:16e-6,z:4e-3,z方向重新定。
    # ncf变化：xy:16e-6,z:0.8e-3
    length = 16e-6  # 总长度
    dx = 1e-6
    # dx = 1e-6  # 间距（自己设，比如 0.8um）
    # 计算需要的点数（含 0 和 length）
    num = int(round(length / dx)) + 1
    shift_1d = torch.arange(0, num, dtype=torch.float32) * dx / norm_factor
    shiftxs = [shift_1d for _ in range(4)] # 0: 6um, 1: 6um 2: 6um   torch.linspace(0,6e-6,7)/norm_factor,
    shiftys = []  #[torch.linspace(0,6e-6,21)/norm_factor,torch.linspace(0,6e-6,21)/norm_factor,torch.linspace(0,6e-6,21)/norm_factor]   #
    norm_factor_z = 8e-6**2/532e-9
    length = 3e-3
    dz = 0.25e-3
    # dz = 2e-4  # 间距（自己设，比如 0.8um）
    # 计算需要的点数（含 0 和 length）
    num = int(round(length / dz)) + 1
    shift_1d = torch.arange(0, num, dtype=torch.float32) * dz / norm_factor_z
    shiftzs = [shift_1d for _ in range(4)]
    # shiftzs = []

    # Create shared result folder
    args = config(result_dir, prex='combined', shiftx=shiftxs, shifty=shiftys, shiftz=shiftzs)
    for i in range(15):
        # Model 1
        net1 = mio.load_model_from_results(result_dir,f"net_params_setting{i + 1}.pth", device='cuda')
        net1.eval()
        args['model_prefix'] = f'model{i + 1}'
        evaluate_robustness(args, net1, model_args, layer_num=layer_num, shiftxs=shiftxs, shiftys=shiftys,
                            shiftzs=shiftzs)
    # Visualize combined results
    visualize_shift_results(args, acc_filename='combined_acc_impact.png', loss_filename='combined_loss_impact.png',
                            n_average=3)
    plt.show()
