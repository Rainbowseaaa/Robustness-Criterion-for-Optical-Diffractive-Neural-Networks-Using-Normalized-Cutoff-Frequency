import copy
import shutil
import torch.nn as nn
import string
from datetime import datetime
import torch
import yaml
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import logging
from torch.utils.data import DataLoader
from utils.utils2 import set_logger
from model import optical_unit as ou
from my_dataset.my_dataset import MyDataset
import random

def config(result_dir, prex, shiftx=None, shifty=None, shiftz=None):
    args = {'shiftx': shiftx, 'shifty': shifty, 'shiftz': shiftz, 'model_prefix': prex}
    characters = string.ascii_letters + string.digits
    random_string = "".join(random.choice(characters) for i in range(4))
    current_time = datetime.now().strftime("%m%d-%H%M%S")
    eva_result_dir = f"{result_dir}/robustness_analysis-{current_time}-{random_string}"
    os.makedirs(eva_result_dir, exist_ok=True)
    args["result_dir"] = eva_result_dir
    set_logger(eva_result_dir)
    shutil.copy("p6_robustness_analysis.py", f"{eva_result_dir}/p6_robustness_analysis.py")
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
    x = model.sensor(x)
    x = model.output_depad(x) / model.t
    if x.dim() > 2:
        x = x.squeeze()
    return x

def evaluate_robustness(args, model, model_args, dataloader, layer_num=[0], shiftx=[], shifty=[], shiftz=[]):
    cri_1 = nn.MSELoss()
    prefix = args['model_prefix']
    with torch.no_grad():
        if len(shiftx) != 0:
            sx_losses = []
            for l in layer_num:
                for sx in shiftx:
                    sx_layers = [0] * model.layers_num
                    norm_factor = model.coor[0].px
                    sx_layers[l] = sx * norm_factor # 由sx换算到m单位np.sqrt(model.distance[0])/
                    sx_layers[l] = sx_layers[l]/model.coor[0].px   # 换算到像素单位
                    losses = []
                    for x, y in dataloader:
                        x, y = x.to(model_args['device']), y.to(model_args['device'])
                        pred = forward(model, x, shiftx=sx_layers)
                        losses.append(cri_1(pred, y).item())
                    mean_loss = np.mean(losses)
                    sx_losses.append({'l': l, 'sx': sx.item(), 'loss': mean_loss, 'model': prefix})
                    logging.info(f"Model: {prefix}, Layer: {l}, Shiftx: {sx}, Loss: {mean_loss}")
            pd.DataFrame(sx_losses).to_csv(f"{args['result_dir']}/sx_loss.csv", mode='a', header=not os.path.exists(f"{args['result_dir']}/sx_loss.csv"), index=False)

        if len(shifty) != 0:
            sy_losses = []
            for l in layer_num:
                for sy in shifty:
                    sy_layers = [0] * model.layers_num
                    norm_factor = model.coor[0].px
                    sy_layers[l] = sy * norm_factor  # 由sx换算到m单位np.sqrt(model.distance[0])/
                    sy_layers[l] = sy_layers[l] / model.coor[0].py  # 换算到像素单位
                    losses = []
                    for x, y in dataloader:
                        x, y = x.to(model_args['device']), y.to(model_args['device'])
                        pred = forward(model, x, shifty=sy_layers)
                        losses.append(cri_1(pred, y).item())
                    mean_loss = np.mean(losses)
                    sy_losses.append({'l': l, 'sy': sy.item(), 'loss': mean_loss, 'model': prefix})
                    logging.info(f"Model: {prefix}, Layer: {l}, Shifty: {sy}, Loss: {mean_loss}")
            pd.DataFrame(sy_losses).to_csv(f"{args['result_dir']}/sy_loss.csv", mode='a', header=not os.path.exists(f"{args['result_dir']}/sy_loss.csv"), index=False)

        if len(shiftz) != 0:
            d0 = copy.deepcopy(model.distance)
            sz_losses = []
            for l in layer_num:
                for sz in shiftz:
                    model.distance = copy.deepcopy(d0)
                    model.distance[l] = model.distance[l] + sz * model.coor[0].px **2
                    model.distance[l + 1] = model.distance[l + 1] - sz * model.coor[0].px ** 2
                    model.prop1 = ou.Propagator(model.lamb, model.coor[1], model.distance[1], model_args['device'])
                    model.prop2 = ou.Propagator(model.lamb, model.coor[2], model.distance[2], model_args['device'])
                    model.prop3 = ou.Propagator(model.lamb, model.coor[3], model.distance[3], model_args['device'])
                    model.prop4 = ou.Propagator(model.lamb, model.coor[4], model.distance[4], model_args['device'])
                    losses = []
                    for x, y in dataloader:
                        x, y = x.to(model_args['device']), y.to(model_args['device'])
                        pred = forward(model, x)
                        losses.append(cri_1(pred, y).item())
                    mean_loss = np.mean(losses)
                    sz_losses.append({'l': l, 'sz': sz.item(), 'loss': mean_loss, 'model': prefix})
                    logging.info(f"Model: {prefix}, Layer: {l}, Shiftz: {sz}, Loss: {mean_loss}")
            pd.DataFrame(sz_losses).to_csv(f"{args['result_dir']}/sz_loss.csv", mode='a', header=not os.path.exists(f"{args['result_dir']}/sz_loss.csv"), index=False)

def visualize_shift_results(args, n_average=1):
    """
    绘制各层在不同位移扰动下的平均 loss 曲线。
    按 n_average 对模型做分组并取平均。

    Parameters
    ----------
    args : dict
        必须包含键 'result_dir'，指向 CSV 文件所在目录。
    n_average : int, optional
        每多少个模型分为一组求均值，默认 1 表示不分组。
    """
    import os
    import math
    import pandas as pd
    import matplotlib.pyplot as plt
    import logging

    # 若外部未配置日志，这里给一个最简单的配置
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    result_dir = args["result_dir"]
    shift_axes = ["sx", "sy", "sz"]  # 对应 CSV 前缀

    # 找到目录下真实存在的文件
    valid_axes = [ax for ax in shift_axes
                  if os.path.exists(os.path.join(result_dir, f"{ax}_loss.csv"))]

    if not valid_axes:
        logging.warning("No result files found in %s", result_dir)
        return

    for ax in valid_axes:
        # 读入数据
        df = pd.read_csv(os.path.join(result_dir, f"{ax}_loss.csv"))

        # === 建立模型到“组”映射 ===
        model_order = list(dict.fromkeys(df["model"]))        # 保持出现顺序
        group_cnt = math.ceil(len(model_order) / n_average)   # 不丢弃任何模型
        groups = [model_order[i * n_average:(i + 1) * n_average]
                  for i in range(group_cnt)]

        model2group = {}
        for idx, grp in enumerate(groups, start=1):
            for m in grp:
                model2group[m] = f"Model-{idx}"
        df["model_group"] = df["model"].map(model2group)

        # === 逐层绘图 ===
        layers = sorted(df["l"].unique())
        plt.figure(figsize=(6 * len(layers), 4))

        for i, layer in enumerate(layers, start=1):
            plt.subplot(1, len(layers), i)

            for g_name in sorted(set(model2group.values()),
                                 key=lambda x: int(x.split("-")[1])):
                sub = df[(df["l"] == layer) & (df["model_group"] == g_name)]
                if sub.empty:
                    continue

                mean_loss = sub.groupby(ax)["loss"].mean().sort_index()

                # 计算相对基线
                if 0 in mean_loss.index:
                    baseline = mean_loss.loc[0]
                    rel_loss = mean_loss - baseline
                else:
                    rel_loss = mean_loss  # 若无 0 shift，只画绝对值并在标题注明
                    logging.warning("Layer %s %s: no zero-shift baseline found – plotting absolute loss",
                                    layer, ax)

                plt.plot(mean_loss.index, rel_loss, marker="o", label=g_name)

            plt.xlabel(f"{ax} shift (pixels)")
            ylabel = "ΔLoss (vs. 0-shift)" if 0 in mean_loss.index else "Loss"
            plt.ylabel(ylabel)
            plt.title(f"Layer {layer} · {ax.upper()} shift")
            plt.grid(True)
            plt.legend(fontsize=8)

        plt.tight_layout()
        out_png = os.path.join(result_dir, f"{ax}_loss_plot.png")
        plt.savefig(out_png, dpi=600)
        logging.info("Saved %s", out_png)



import utils.model_io as mio
if __name__ == '__main__':
    result_dir = f"./results/1029-114636-1_linear_transform_model-rIAu"   # ncf=0.6
    n=15
    with open(f"{result_dir}/config.yml", "r") as f:
        model_args = yaml.load(f, Loader=yaml.Loader)
    layer_num = [0,1,2,3]
    norm_factor = 8e-6
    shiftx = torch.linspace(0,16e-6,21)/norm_factor
    shifty = shiftx
    shiftz = torch.linspace(0,2e-3,21)/8e-6**2

    args = config(result_dir, prex='combined', shiftx=shiftx, shifty=shifty, shiftz=shiftz)

    data = torch.load("./data/linear_trans_dataset.pth")
    train_set = MyDataset(data['train'])
    valid_set = MyDataset(data["valid"])
    valid_dataloader = DataLoader(dataset=valid_set, batch_size=128,
                                  num_workers=4, shuffle=True, prefetch_factor=10, persistent_workers=True)

    for i in range(n):
        net = mio.load_model_from_results(result_dir, pth_name=f"net_params_setting{i+1}.pth", device="cuda")
        net.eval()
        args['model_prefix'] = f'model{i+1}'
        evaluate_robustness(args, net, model_args, valid_dataloader, layer_num=layer_num, shiftx=shiftx, shifty=shifty, shiftz=shiftz)

    visualize_shift_results(args,3)
