import utils.model_io as mio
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
from p3_train_with_different_params import model

import logging
logging.getLogger('matplotlib.font_manager').setLevel(logging.WARNING)

# -----------------------------
# config（健壮版，按你要求的精简实现）
# -----------------------------
def config(result_dir, prex, shiftx=None, shifty=None, shiftz=None):
    import os, sys, shutil, string, random, logging, inspect
    from datetime import datetime
    args = {'shiftx': shiftx, 'shifty': shifty, 'shiftz': shiftz, 'model_prefix': prex}
    exp = datetime.now().strftime("%m%d-%H%M%S") + ''.join(random.choices(string.ascii_letters + string.digits, k=4))
    eva_dir = os.path.join(result_dir, f"robustness_analysis-{exp}")
    os.makedirs(eva_dir, exist_ok=True)
    args["result_dir"] = eva_dir
    set_logger(eva_dir)

    # 复制脚本快照（多重回退）
    src = None
    for cand in [globals().get('__file__'), sys.argv[0] if sys.argv else None, inspect.getsourcefile(lambda: 0)]:
        if cand:
            p = os.path.abspath(cand)
            if os.path.isfile(p):
                src = p; break
    if src:
        try:
            shutil.copy(src, os.path.join(eva_dir, os.path.basename(src)))
        except Exception as e:
            logging.warning(f"Skip copying script snapshot: {e}")
    else:
        logging.warning("Skip copying script snapshot: script path not found.")

    return args


# -----------------------------
# 你原来的 forward（保持不变）
# -----------------------------
def forward(model, x, shiftx=None, shifty=None):
    if shifty is None:
        shifty = [0] * 100
    if shiftx is None:
        shiftx = [0] * 100
    x = x.to('cuda')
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


# -----------------------------
# （保留）你原来的单轴评估函数
# -----------------------------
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
                    # sx输入单位是待归一化的单位（沿用你的原写法）
                    norm_factor = model.coor[0].px
                    sx_layers[l] = sx * norm_factor
                    sx_layers[l] = sx_layers[l] / model.coor[0].px
                    right = 0
                    losses = []
                    for x, y in dataloader:
                        x, y = x.to(model_args['device']), y.to(model_args['device'])
                        pred, image = forward(model, x, shiftx=sx_layers)
                        losses.append(cri_1(pred, y).item())
                        right += (pred.argmax(1) == y).float().sum().item()
                    sx_accs.append({'l': l, 'sx': sx.item() if hasattr(sx, 'item') else float(sx), 'acc': right / len(dataset), 'model': prefix})
                    sx_losses.append({'l': l, 'sx': sx.item() if hasattr(sx, 'item') else float(sx), 'loss': np.mean(losses), 'model': prefix})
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
                    norm_factor = model.coor[0].py
                    sy_layers[l] = sy * norm_factor
                    sy_layers[l] = sy_layers[l] / model.coor[0].py
                    right = 0
                    losses = []
                    for x, y in dataloader:
                        x, y = x.to(model_args['device']), y.to(model_args['device'])
                        pred, image = forward(model, x, shifty=sy_layers)
                        losses.append(cri_1(pred, y).item())
                        right += (pred.argmax(1) == y).float().sum().item()
                    sy_accs.append({'l': l, 'sy': sy.item() if hasattr(sy, 'item') else float(sy), 'acc': right / len(dataset), 'model': prefix})
                    sy_losses.append({'l': l, 'sy': sy.item() if hasattr(sy, 'item') else float(sy), 'loss': np.mean(losses), 'model': prefix})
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
                model.distance = copy.deepcopy(d0)
                for sz in shiftz:
                    right = 0
                    losses = []
                    norm_factor_z = model.coor[0].px**2
                    model.distance[l] = model.distance[l] + sz * norm_factor_z
                    model.distance[l + 1] = model.distance[l + 1] - sz * norm_factor_z
                    model.prop0 = ou.Propagator(model.lamb, model.coor[0], model.distance[0], model_args['device'])
                    model.prop1 = ou.Propagator(model.lamb, model.coor[1], model.distance[1], model_args['device'])
                    model.prop2 = ou.Propagator(model.lamb, model.coor[2], model.distance[2], model_args['device'])
                    model.prop3 = ou.Propagator(model.lamb, model.coor[3], model.distance[3], model_args['device'])
                    for x, y in dataloader:
                        x, y = x.to(model_args['device']), y.to(model_args['device'])
                        pred, image = forward(model, x)
                        losses.append(cri_1(pred, y).item())
                        right += (pred.argmax(1) == y).float().sum().item()
                    sz_accs.append({'l': l, 'sz': sz.item() if hasattr(sz, 'item') else float(sz), 'acc': right / len(dataset), 'model': prefix})
                    sz_losses.append({'l': l, 'sz': sz.item() if hasattr(sz, 'item') else float(sz), 'loss': np.mean(losses), 'model': prefix})
                    logging.info(
                        f"Model: {prefix}, Layer: {l}, Shiftz: {sz}, Loss: {np.mean(losses)}, Accuracy: {right / len(dataset)}")
            pd.DataFrame(sz_accs).to_csv(f"{args['result_dir']}/sz_acc.csv", mode='a',
                                         header=not os.path.exists(f"{args['result_dir']}/sz_acc.csv"), index=False)
            pd.DataFrame(sz_losses).to_csv(f"{args['result_dir']}/sz_loss.csv", mode='a',
                                           header=not os.path.exists(f"{args['result_dir']}/sz_loss.csv"), index=False)


# ----------------------------------------------------------
# 新增：sx 与 sz 同时扰动的“网格扫描直到阈值”评估
# ----------------------------------------------------------
def evaluate_robustness_sx_sz_grid_until_threshold(
    args,
    rand_model, rand_model_args,
    zero_model, zero_model_args,
    layer_num=[1],
    sx_step=0.1,   # sx 步长（单位同你原来传入的 “待归一化单位”）
    sz_step=0.1,   # sz 步长（单位同你原来传入的 “待归一化单位”）
    max_steps=100  # 安全上限，防止永远不到阈值
):
    """
    以 rand_model 为基准，从 (sx, sz) = (0, 0) 起，构造网格：
      sx_grid = [0, sx_step, 2*sx_step, ...]
      sz_grid = [0, sz_step, 2*sz_step, ...]
    每轮同时扩大两个方向的范围，评估网格上 rand_model 的 loss，直到
      任一点 loss > 0.9 * CRloss_base（CRloss_base=2.30258512）
    然后用同一个网格评估 zero_model。
    注：扰动施加方式完全沿用你原始代码（xy: mul px 再除 px；z: distance[l]+=sz*px^2, distance[l+1]-=…，并重建prop0..prop3）。
    """
    CRloss_base = 2.30258512
    loss_threshold = 0.9 * CRloss_base

    # Data
    trans = transforms.Compose([
        transforms.Resize(rand_model.param['image_res']),
        transforms.ToTensor(),
    ])
    dataset = torchvision.datasets.MNIST(root='./data', train=False, transform=trans, download=True)
    dataloader = DataLoader(dataset=dataset, batch_size=128, num_workers=2, shuffle=False, persistent_workers=True)
    criterion = nn.CrossEntropyLoss()

    # CSV 目标文件
    acc_csv_path  = os.path.join(args['result_dir'], "sxsz_acc.csv")
    loss_csv_path = os.path.join(args['result_dir'], "sxsz_loss.csv")

    # 工具：评估单个模型在 (sx, sz) 上的表现（单层 l 的联合扰动）
    def eval_one_point(target_model, target_model_args, l, sx_value, sz_value):
        """
        sx_value, sz_value：均为你原来“待归一化”的单位；xy 与 z 的换算沿用原逻辑。
        """
        with torch.no_grad():
            # ---- xy: 构造 shiftx 层向量（沿用你的逻辑：乘 px 再除 px）
            sx_layers = [0] * target_model.layers_num
            norm_factor_xy = target_model.coor[0].px
            sx_layers[l] = (sx_value * norm_factor_xy) / target_model.coor[0].px  # 实际上等于 sx_value，本意是沿用你的施加方式

            # ---- z: 修改距离并重建部分传播子（沿用你的逻辑）
            d0 = copy.deepcopy(target_model.distance)
            norm_factor_z = target_model.coor[0].px**2
            target_model.distance[l]     = target_model.distance[l]     + sz_value * norm_factor_z
            target_model.distance[l + 1] = target_model.distance[l + 1] - sz_value * norm_factor_z
            target_model.prop0 = ou.Propagator(target_model.lamb, target_model.coor[0], target_model.distance[0], target_model_args['device'])
            target_model.prop1 = ou.Propagator(target_model.lamb, target_model.coor[1], target_model.distance[1], target_model_args['device'])
            target_model.prop2 = ou.Propagator(target_model.lamb, target_model.coor[2], target_model.distance[2], target_model_args['device'])
            target_model.prop3 = ou.Propagator(target_model.lamb, target_model.coor[3], target_model.distance[3], target_model_args['device'])

            # ---- 跑一遍测试集
            total_correct = 0
            losses = []
            for x, y in dataloader:
                x, y = x.to(target_model_args['device']), y.to(target_model_args['device'])
                pred, _ = forward(target_model, x, shiftx=sx_layers)
                loss_val = criterion(pred, y).item()
                losses.append(loss_val)
                total_correct += (pred.argmax(1) == y).float().sum().item()

            # ---- 还原距离
            target_model.distance = d0
            target_model.prop0 = ou.Propagator(target_model.lamb, target_model.coor[0], target_model.distance[0], target_model_args['device'])
            target_model.prop1 = ou.Propagator(target_model.lamb, target_model.coor[1], target_model.distance[1], target_model_args['device'])
            target_model.prop2 = ou.Propagator(target_model.lamb, target_model.coor[2], target_model.distance[2], target_model_args['device'])
            target_model.prop3 = ou.Propagator(target_model.lamb, target_model.coor[3], target_model.distance[3], target_model_args['device'])

            acc = total_correct / len(dataset)
            loss_mean = float(np.mean(losses))
            return acc, loss_mean

    # ========== 1) 用 rand_model 扩张网格直到越过阈值 ==========
    visited = set()  # 记录已评估点（避免重复）
    sx_list = [0.0]
    sz_list = [0.0]
    exceed = False

    for l in layer_num:
        steps = 0
        rand_records_acc = []
        rand_records_loss = []
        while True:
            # 当前网格上所有组合
            current_points = []
            for sx in sx_list:
                for sz in sz_list:
                    key = (round(float(sx), 12), round(float(sz), 12))
                    if key not in visited:
                        current_points.append((sx, sz))
                        visited.add(key)

            # 评估当前新增的点
            for sx, sz in current_points:
                acc, loss_val = eval_one_point(rand_model, rand_model_args, l, float(sx), float(sz))
                rand_records_acc.append({'l': l, 'sx': float(sx), 'sz': float(sz), 'acc': acc, 'model': 'rand_model'})
                rand_records_loss.append({'l': l, 'sx': float(sx), 'sz': float(sz), 'loss': loss_val, 'model': 'rand_model'})
                logging.info(f"[rand_model] Layer {l} | sx={sx}, sz={sz} -> loss={loss_val:.6f}, acc={acc:.6f}")

            # 判断是否已经有点超过阈值
            if any(r['loss'] > loss_threshold for r in rand_records_loss):
                exceed = True
                break

            # 安全上限
            steps += 1
            if steps >= max_steps:
                logging.warning(f"[rand_model] 未在 max_steps={max_steps} 内超过阈值（{loss_threshold:.6f}），使用当前网格终止。")
                break

            # 同步扩展网格（保持是“同时扰动”的方形网格；步长可不同）
            next_sx = (len(sx_list)) * sx_step
            next_sz = (len(sz_list)) * sz_step
            sx_list.append(next_sx)
            sz_list.append(next_sz)

        # 将 rand_model 结果写入 CSV
        if len(rand_records_acc) > 0:
            pd.DataFrame(rand_records_acc).to_csv(acc_csv_path, mode='a',
                header=not os.path.exists(acc_csv_path), index=False)
        if len(rand_records_loss) > 0:
            pd.DataFrame(rand_records_loss).to_csv(loss_csv_path, mode='a',
                header=not os.path.exists(loss_csv_path), index=False)

        # ========== 2) 在同一网格上评估 zero_model ==========
        zero_records_acc = []
        zero_records_loss = []
        # 逐点扫描
        for sx in sx_list:
            for sz in sz_list:
                acc, loss_val = eval_one_point(zero_model, zero_model_args, l, float(sx), float(sz))
                zero_records_acc.append({'l': l, 'sx': float(sx), 'sz': float(sz), 'acc': acc, 'model': 'zero_model'})
                zero_records_loss.append({'l': l, 'sx': float(sx), 'sz': float(sz), 'loss': loss_val, 'model': 'zero_model'})
                logging.info(f"[zero_model] Layer {l} | sx={sx}, sz={sz} -> loss={loss_val:.6f}, acc={acc:.6f}")

        if len(zero_records_acc) > 0:
            pd.DataFrame(zero_records_acc).to_csv(acc_csv_path, mode='a',
                header=not os.path.exists(acc_csv_path), index=False)
        if len(zero_records_loss) > 0:
            pd.DataFrame(zero_records_loss).to_csv(loss_csv_path, mode='a',
                header=not os.path.exists(loss_csv_path), index=False)

        # 每个 l 独立重置（如果需要多层）
        visited.clear()
        sx_list = [0.0]
        sz_list = [0.0]


# -----------------------------
# 画图函数（保留你的）
# -----------------------------
import scienceplots
def visualize_shift_results(args, n_average=3, acc_filename='combined_acc_impact.png',
                            loss_filename='combined_loss_impact.png'):
    plt.style.use(['science', 'no-latex','nature'])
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

                # Normalize acc
                acc_values = acc_mean['acc'].values
                acc_norm = acc_values / acc_values.max() if acc_values.max() > 0 else acc_values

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

def visualize_sxsz_surface_loss(args, l=1, cr_base=2.30258512,
                                elev=25, azim=225, cmap_name='RdBu_r',
                                alpha_surface=0.90, y_scale_power=None):
    import os, pandas as pd, numpy as np, matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    import matplotlib.ticker as mticker

    # ---------- 读数据 ----------
    csv_path = os.path.join(args['result_dir'], "sxsz_loss.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"找不到 {csv_path}")
    df = pd.read_csv(csv_path)
    df = df[df["l"] == l].copy()

    def make_grid(sub):
        base = sub[(sub['sx'] == 0) & (sub['sz'] == 0)]['loss']
        if base.empty:
            sx0 = sub.loc[sub['sx'].abs().idxmin(), 'sx']
            sz0 = sub.loc[sub['sz'].abs().idxmin(), 'sz']
            base = sub[(sub['sx'] == sx0) & (sub['sz'] == sz0)]['loss']
        base = float(base.mean()) if not base.empty else float(sub['loss'].mean())
        g = (sub.pivot_table(index="sz", columns="sx", values="loss", aggfunc="mean")
               .sort_index().sort_index(axis=1))
        X, Y = np.meshgrid(g.columns.values, g.index.values)
        Z = (g.values - base) / cr_base
        return X, Y, Z

    d_rand = df[df["model"] == "rand_model"]
    d_zero = df[df["model"] == "zero_model"]
    if d_rand.empty and d_zero.empty:
        raise RuntimeError("没有可用的数据。")

    grids = {}
    if not d_rand.empty: grids['rand'] = make_grid(d_rand)
    if not d_zero.empty: grids['zero'] = make_grid(d_zero)

    # ---------- 统一着色 ----------
    cmap = plt.get_cmap(cmap_name)  # 0 附近偏蓝
    allZ = np.concatenate([grids[k][2].ravel() for k in grids])
    vmin = 0.0
    vmax_raw = float(np.nanmax(allZ)) if np.isfinite(np.nanmax(allZ)) else 1.0
    vmax = vmax_raw if vmax_raw > vmin else (vmin + 1e-12)
    norm = Normalize(vmin=vmin, vmax=vmax)

    # ---------- Δz/p² 轴缩放：把 10^k 放到 label ----------
    # 选择缩放幂次：让缩放后的 ymax 落在 3~80 区间，优先常见量级
    Xref, Yref, _ = next(iter(grids.values()))
    y_raw_max = float(np.nanmax(Yref))
    if y_scale_power is None:
        if y_raw_max > 0:
            for k in [9, 8, 7, 6, 5, 4, 3]:
                if 3.0 <= (y_raw_max / (10.0**k)) <= 80.0:
                    y_scale_power = k
                    break
            if y_scale_power is None:
                y_scale_power = int(np.floor(np.log10(y_raw_max)))
        else:
            y_scale_power = 0
    scale = (10.0 ** y_scale_power) if y_scale_power != 0 else 1.0

    # 对每个网格的 Y 做缩放（单位变化），颜色值不受影响
    for k in list(grids.keys()):
        X, Y, Z = grids[k]
        grids[k] = (X, Y/scale, Z)

    # ---------- 画布 ----------
    fig = plt.figure(figsize=(6.2, 4.2))
    ax = fig.add_subplot(111, projection="3d")

    # 背景透明 & 关坐标网格
    try:
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.pane.set_facecolor((1,1,1,0)); a.pane.set_edgecolor((1,1,1,0))
        fig.patch.set_alpha(0); ax.patch.set_alpha(0)
    except Exception: pass
    ax.grid(False)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        try: a._axinfo['grid']['linewidth'] = 0
        except Exception: pass

    # 视角 & 轴比例
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1, 1, 0.75))

    # 曲面（同一 facecolors，无网格线）
    def draw_surface(X, Y, Z):
        ax.plot_surface(X, Y, Z, facecolors=cmap(norm(Z)),
                        rstride=1, cstride=1, linewidth=0.0, edgecolor='none',
                        antialiased=True, shade=False, alpha=alpha_surface)

    # 先画较低的面，减少遮挡
    for _, (X, Y, Z) in sorted(grids.items(), key=lambda kv: np.nanmedian(kv[1][2])):
        draw_surface(X, Y, Z)

    # ---------- 轴/刻度 ----------
    label_fs = 16
    tick_fs  = 12
    ax.set_xlabel("Δx/p", fontsize=label_fs, labelpad=5)
    ax.xaxis.set_rotate_label(False)  # 关掉自动旋转（保险起见）
    ax.xaxis.label.set_rotation(25)  # 25° 随便调，正负控制方向
    # y 轴标签带上 ×10^k（MathText 上标）
    y_label = r"$\Delta z/p^2$" if y_scale_power == 0 else rf"$\Delta z/p^2\;(\times 10^{{{y_scale_power}}})$"
    ax.set_ylabel(y_label, fontsize=label_fs, labelpad=5)

    try: ax.zaxis.set_rotate_label(False)
    except Exception: pass
    ax.set_zlabel("Loss", fontsize=label_fs, labelpad=0, rotation=90)

    ax.tick_params(axis='both', which='major', pad=1, labelsize=tick_fs)
    ax.tick_params(axis='z',    which='major', pad=1, labelsize=tick_fs)

    # 用定位器/格式器给“整刻度”（≤3个），并翻转 y 轴
    Xref, Yref, _ = next(iter(grids.values()))  # 已缩放后的 Yref
    xmin, xmax = float(np.nanmin(Xref)), float(np.nanmax(Xref))
    ymin, ymax = float(np.nanmin(Yref)), float(np.nanmax(Yref))
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymax, ymin)  # 翻转
    ax.set_zlim(vmin, vmax)

    nice_steps = [1, 2, 2.5, 5, 10]
    ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=3, steps=nice_steps, min_n_ticks=2))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=3, steps=nice_steps, min_n_ticks=2))
    ax.zaxis.set_major_locator(mticker.MaxNLocator(nbins=3, steps=nice_steps, min_n_ticks=2))

    def _fmt_neat(v, pos):
        s = f"{v:.2f}".rstrip('0').rstrip('.')
        return s if s != "-0" else "0"
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_neat))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_neat))
    ax.zaxis.set_major_formatter(mticker.FuncFormatter(_fmt_neat))

    # 保存 PDF（透明背景）
    out = f'sxsz_loss_surface_l{l}.pdf'
    plt.savefig(out, dpi=600, transparent=True, bbox_inches='tight', pad_inches=0.3)
    return fig, ax





# -----------------------------
# 入口（示例）
# -----------------------------
if __name__ == '__main__':
    # ==== 你自己的模型路径 ====
    rand_model_dir  = f"./results/0620-163639-3_model_with_different_params-8vzG"  # 示例：随机模型
    zeros_model_dir = f"./results/0620-162917-3_model_with_different_params-gBhD"  # 示例：零初始化模型

    # ==== 加载 rand_model ====
    rand_model = mio.load_model_from_results(rand_model_dir, pth_name="net_params_setting1.pth", device="cuda")
    rand_model.eval()
    with open(f"{rand_model_dir}/config.yml", "r") as f:
        rand_model_args = yaml.load(f, Loader=yaml.Loader)

    # ==== 加载 zero_model ====
    zero_model = mio.load_model_from_results(zeros_model_dir, pth_name="net_params_setting1.pth", device="cuda")
    zero_model.eval()
    with open(f"{zeros_model_dir}/config.yml", "r") as f:
        zero_model_args = yaml.load(f, Loader=yaml.Loader)

    # ==== 配置输出目录（随便选一个作为父目录即可）====
    args = config(rand_model_dir, prex='combined')  # 传入 prex 作为 model_prefix
    args['model_prefix'] = 'combined'

    # ==== 联合网格扫描的设置 ====
    layer_num = [1]     # 例如只评估第 1 层
    sx_step   = 0.025    # 由你设定的 sx 间隔（单位沿用你“待归一化”的单位）
    sz_step   = 0.25e6    # 由你设定的 sz 间隔（可与 sx_step 不同）
    max_steps = 200      # 安全上限，可调

    # ==== 执行：以 rand_model 扩张网格直到过阈值，随后 zero_model 用同一网格评估 ====
    # evaluate_robustness_sx_sz_grid_until_threshold(
    #     args=args,
    #     rand_model=rand_model, rand_model_args=rand_model_args,
    #     zero_model=zero_model, zero_model_args=zero_model_args,
    #     layer_num=layer_num,
    #     sx_step=sx_step, sz_step=sz_step,
    #     max_steps=max_steps
    # )
    args['result_dir'] = f"{rand_model_dir}/robustness_analysis-1028-215818vco1"
    # 提示：网格结果在 {args['result_dir']}/sxsz_acc.csv 与 sxsz_loss.csv
    fig, ax = visualize_sxsz_surface_loss(args, l=1)