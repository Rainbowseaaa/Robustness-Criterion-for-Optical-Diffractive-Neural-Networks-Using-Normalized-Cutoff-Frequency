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
from train_with_different_params_with_trainableT import model
import inspect
def config(result_dir, prex, shiftx=None, shifty=None, shiftz=None):
    args = {'shiftx': shiftx, 'shifty': shifty, 'shiftz': shiftz, 'model_prefix': prex}
    characters = string.ascii_letters + string.digits
    random_string = "".join(random.choice(characters) for i in range(4))
    current_time = datetime.now().strftime("%m%d-%H%M%S")
    eva_result_dir = f"{result_dir}/robustness_analysis-{current_time}-{random_string}"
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
    x = model.sensor(x)
    x = model.output_depad(x) / model.t
    if x.dim() > 2:
        x = x.squeeze()
    return x
def loss_I_proj(Id, Ip, eps=1e-8):
    power_p = (Ip ** 2).mean(dim=(-1, -2), keepdim=True)
    Ip_norm = Ip / (power_p.sqrt() + eps)
    num = (Ip_norm * Id).mean(dim=(-1, -2), keepdim=True)
    den = (Id ** 2).mean(dim=(-1, -2), keepdim=True) + eps
    sigma = num / den
    Id_aligned = sigma * Id
    loss = (Ip_norm - Id_aligned).pow(2).mean()
    return loss
def batch_pearson_corr(pred: torch.Tensor,
                       target: torch.Tensor,
                       eps: float = 1e-8) -> torch.Tensor:
    """
    按 batch 计算 Pearson 相关系数：
    每个样本一条 PCC，然后在 batch 维上取平均，返回一个标量 tensor。

    pred, target: 形状 [B, ...]，其余维度会被展平。
    """
    # 展平到 [B, N]
    pred_flat   = pred.reshape(pred.size(0), -1)
    target_flat = target.reshape(target.size(0), -1)

    # 按样本（行）去均值
    pred_mean   = pred_flat.mean(dim=1, keepdim=True)
    target_mean = target_flat.mean(dim=1, keepdim=True)

    pred_centered   = pred_flat   - pred_mean
    target_centered = target_flat - target_mean

    # 分子：逐样本协方差（缺少 1/(N-1) 常数，但相关系数里会被约掉）
    cov = (pred_centered * target_centered).sum(dim=1)        # [B]

    # 分母：逐样本标准差乘积
    pred_std   = pred_centered.norm(dim=1)                    # [B]
    target_std = target_centered.norm(dim=1)                  # [B]

    pcc_each = cov / (pred_std * target_std + eps)            # [B]

    # 返回 batch 内平均 PCC（标量 tensor）
    return pcc_each.mean()
def evaluate_robustness(args, model, model_args, dataloader,
                        layer_num=[0], shiftxs=[], shiftys=[], shiftzs=[]):
    import os
    import copy
    import logging
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import pandas as pd

    cri_mse = nn.MSELoss()
    prefix = args['model_prefix']
    device = model_args['device']

    # 小工具：把 shift 值统一转成 python float
    def _to_float(v):
        if isinstance(v, torch.Tensor):
            return float(v.item())
        return float(v)

    with torch.no_grad():
        # ========= X 方向 =========
        if len(shiftxs) != 0:
            sx_mse_records = []   # 存 MSE
            sx_cos_records = []   # 存 cosine similarity
            for l in layer_num:
                shiftx = shiftxs[l]
                for sx in shiftx:
                    sx_layers = [0] * model.layers_num
                    norm_factor = model.coor[0].px
                    # norm_factor = 1
                    sx_layers[l] = sx * norm_factor          # 由 sx 换算到 m 单位
                    sx_layers[l] = sx_layers[l] / model.coor[0].px  # 换算到像素单位
                    mse_list = []
                    cos_list = []
                    for x, y in dataloader:
                        x = x.to(device)
                        y = y.to(device)
                        pred = forward(model, x, shiftx=sx_layers)
                        # MSE
                        mse_val = cri_mse(pred, y).item()
                        mse_list.append(mse_val)

                        # cosine similarity：按样本展平后求 cos，再取 batch 平均
                        pred_flat = pred.reshape(pred.size(0), -1)
                        y_flat = y.reshape(y.size(0), -1)
                        cos_val = F.cosine_similarity(pred_flat, y_flat, dim=1).mean().item()
                        # cos_val = batch_pearson_corr(pred, y).item()  # tensor 标量
                        cos_list.append(cos_val)

                    mean_mse = float(np.mean(mse_list))
                    mean_cos = float(np.mean(cos_list))
                    sx_val = _to_float(sx)

                    sx_mse_records.append({
                        'l': l,
                        'sx': sx_val,
                        'mse': mean_mse,
                        'model': prefix
                    })
                    sx_cos_records.append({
                        'l': l,
                        'sx': sx_val,
                        'cos': mean_cos,
                        'model': prefix
                    })

                    logging.info(
                        f"Model: {prefix}, Layer: {l}, Shiftx: {sx_val}, "
                        f"MSE: {mean_mse:.6e}, Cos: {mean_cos:.6f}"
                    )

            # 分别写入两个文件：sx_mse.csv 和 sx_cos.csv
            mse_path = os.path.join(args['result_dir'], 'sx_mse.csv')
            cos_path = os.path.join(args['result_dir'], 'sx_cos.csv')
            pd.DataFrame(sx_mse_records).to_csv(
                mse_path, mode='a', header=not os.path.exists(mse_path), index=False
            )
            pd.DataFrame(sx_cos_records).to_csv(
                cos_path, mode='a', header=not os.path.exists(cos_path), index=False
            )

        # ========= Y 方向 =========
        if len(shiftys) != 0:
            sy_mse_records = []
            sy_cos_records = []
            for l in layer_num:
                shifty = shiftys[l]
                for sy in shifty:
                    sy_layers = [0] * model.layers_num
                    norm_factor = model.coor[0].px
                    # norm_factor = 1
                    sy_layers[l] = sy * norm_factor          # 由 sy 换算到 m 单位
                    sy_layers[l] = sy_layers[l] / model.coor[0].py  # 换算到像素单位

                    mse_list = []
                    cos_list = []

                    for x, y in dataloader:
                        x = x.to(device)
                        y = y.to(device)

                        pred = forward(model, x, shifty=sy_layers)

                        mse_val = cri_mse(pred, y).item()
                        mse_list.append(mse_val)

                        pred_flat = pred.reshape(pred.size(0), -1)
                        y_flat = y.reshape(y.size(0), -1)
                        cos_val = F.cosine_similarity(pred_flat, y_flat, dim=1).mean().item()
                        # cos_val = batch_pearson_corr(pred, y).item()  # tensor 标量
                        cos_list.append(cos_val)

                    mean_mse = float(np.mean(mse_list))
                    mean_cos = float(np.mean(cos_list))
                    sy_val = _to_float(sy)

                    sy_mse_records.append({
                        'l': l,
                        'sy': sy_val,
                        'mse': mean_mse,
                        'model': prefix
                    })
                    sy_cos_records.append({
                        'l': l,
                        'sy': sy_val,
                        'cos': mean_cos,
                        'model': prefix
                    })

                    logging.info(
                        f"Model: {prefix}, Layer: {l}, Shifty: {sy_val}, "
                        f"MSE: {mean_mse:.6e}, Cos: {mean_cos:.6f}"
                    )

            mse_path = os.path.join(args['result_dir'], 'sy_mse.csv')
            cos_path = os.path.join(args['result_dir'], 'sy_cos.csv')
            pd.DataFrame(sy_mse_records).to_csv(
                mse_path, mode='a', header=not os.path.exists(mse_path), index=False
            )
            pd.DataFrame(sy_cos_records).to_csv(
                cos_path, mode='a', header=not os.path.exists(cos_path), index=False
            )

        # ========= Z 方向 =========
        if len(shiftzs) != 0:
            d0 = copy.deepcopy(model.distance)
            sz_mse_records = []
            sz_cos_records = []
            for l in layer_num:
                shiftz = shiftzs[l]
                for sz in shiftz:
                    model.distance = copy.deepcopy(d0)
                    norm_factor_z = model.coor[0].px**2/532e-9
                    # norm_factor_z = 1
                    model.distance[l]     = model.distance[l]     + sz * norm_factor_z
                    model.distance[l + 1] = model.distance[l + 1] - sz * norm_factor_z
                    # 更新传播算子
                    model.prop1 = ou.Propagator(model.lamb, model.coor[1], model.distance[1], device)
                    model.prop2 = ou.Propagator(model.lamb, model.coor[2], model.distance[2], device)
                    model.prop3 = ou.Propagator(model.lamb, model.coor[3], model.distance[3], device)
                    model.prop4 = ou.Propagator(model.lamb, model.coor[4], model.distance[4], device)

                    mse_list = []
                    cos_list = []

                    for x, y in dataloader:
                        x = x.to(device)
                        y = y.to(device)

                        pred = forward(model, x)

                        mse_val = cri_mse(pred, y).item()
                        mse_list.append(mse_val)

                        pred_flat = pred.reshape(pred.size(0), -1)
                        y_flat = y.reshape(y.size(0), -1)
                        cos_val = F.cosine_similarity(pred_flat, y_flat, dim=1).mean().item()
                        # cos_val = batch_pearson_corr(pred, y).item()  # tensor 标量
                        cos_list.append(cos_val)

                    mean_mse = float(np.mean(mse_list))
                    mean_cos = float(np.mean(cos_list))
                    sz_val = _to_float(sz)

                    sz_mse_records.append({
                        'l': l,
                        'sz': sz_val,
                        'mse': mean_mse,
                        'model': prefix
                    })
                    sz_cos_records.append({
                        'l': l,
                        'sz': sz_val,
                        'cos': mean_cos,
                        'model': prefix
                    })

                    logging.info(
                        f"Model: {prefix}, Layer: {l}, Shiftz: {sz_val}, "
                        f"MSE: {mean_mse:.6e}, Cos: {mean_cos:.6f}"
                    )

            mse_path = os.path.join(args['result_dir'], 'sz_mse.csv')
            cos_path = os.path.join(args['result_dir'], 'sz_cos.csv')
            pd.DataFrame(sz_mse_records).to_csv(
                mse_path, mode='a', header=not os.path.exists(mse_path), index=False
            )
            pd.DataFrame(sz_cos_records).to_csv(
                cos_path, mode='a', header=not os.path.exists(cos_path), index=False
            )

def visualize_shift_mse_results(args, n_average=1):
    """
    绘制各层在不同位移扰动下的平均 MSE 曲线。
    按 n_average 对模型做分组并取平均，并将分组平均结果保存为 CSV。

    读取文件：
        sx_mse.csv, sy_mse.csv, sz_mse.csv

    输出：
        sx_mse_plot.png, sy_mse_plot.png, sz_mse_plot.png
        sx_mse_grouped.csv, sy_mse_grouped.csv, sz_mse_grouped.csv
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

    # 找到目录下真实存在的 MSE 文件
    valid_axes = [
        ax for ax in shift_axes
        if os.path.exists(os.path.join(result_dir, f"{ax}_mse.csv"))
    ]

    if not valid_axes:
        logging.warning("No MSE result files found in %s", result_dir)
        return

    for ax in valid_axes:
        # 读入数据，例如 sx_mse.csv
        df_path = os.path.join(result_dir, f"{ax}_mse.csv")
        df = pd.read_csv(df_path)

        # === 建立模型到“组”映射 ===
        model_order = list(dict.fromkeys(df["model"]))        # 保持出现顺序
        group_cnt = math.ceil(len(model_order) / n_average)   # 不丢弃任何模型
        groups = [
            model_order[i * n_average:(i + 1) * n_average]
            for i in range(group_cnt)
        ]

        model2group = {}
        for idx, grp in enumerate(groups, start=1):
            for m in grp:
                model2group[m] = f"Model-{idx}"
        df["model_group"] = df["model"].map(model2group)

        # === 用来收集“分组平均后的数据”，后面写 CSV ===
        summary_list = []

        # === 逐层绘图 ===
        layers = sorted(df["l"].unique())
        plt.figure(figsize=(6 * len(layers), 4))

        for i, layer in enumerate(layers, start=1):
            plt.subplot(1, len(layers), i)
            has_zero_shift = False  # 这一层里是否存在 0-shift

            for g_name in sorted(
                set(model2group.values()),
                key=lambda x: int(x.split("-")[1])
            ):
                sub = df[(df["l"] == layer) & (df["model_group"] == g_name)]
                if sub.empty:
                    continue

                # 按 shift 聚合求平均 MSE
                mean_mse = sub.groupby(ax)["mse"].mean().sort_index()

                # 计算相对基线 ΔMSE
                if 0 in mean_mse.index:
                    baseline = mean_mse.loc[0]
                    delta_mse = mean_mse - baseline
                    has_zero_shift = True
                else:
                    delta_mse = mean_mse  # 若无 0 shift，只画绝对值并在标题注明
                    logging.warning(
                        "Layer %s %s (MSE): no zero-shift baseline found – plotting absolute MSE",
                        layer, ax
                    )

                # ==== 把平均结果存入 summary_list，用于后面输出 CSV ====
                tmp = pd.DataFrame({
                    "shift": mean_mse.index,
                    "mse_mean": mean_mse.values,
                    "delta_mse": delta_mse.values,
                })
                tmp["direction"] = ax           # sx / sy / sz
                tmp["layer"] = layer
                tmp["group"] = g_name           # Model-1, Model-2, ...
                summary_list.append(tmp)
                # ====================================================

                # 画图用 ΔMSE（如果没有 0-shift，则是绝对 MSE）
                plt.plot(mean_mse.index, delta_mse, marker="o", label=g_name)

            plt.xlabel(f"{ax} shift (pixels)")
            ylabel = "ΔMSE (vs. 0-shift)" if has_zero_shift else "MSE"
            plt.ylabel(ylabel)
            plt.title(f"Layer {layer} · {ax.upper()} shift (MSE)")
            plt.grid(True)
            plt.legend(fontsize=8)

        plt.tight_layout()
        out_png = os.path.join(result_dir, f"{ax}_mse_plot.png")
        plt.savefig(out_png, dpi=600)
        logging.info("Saved %s", out_png)

        # === 写出该方向(ax)的分组平均 MSE 结果到 CSV ===
        if summary_list:
            summary_df = pd.concat(summary_list, ignore_index=True)
            # 调整一下列顺序方便观察
            summary_df = summary_df[
                ["direction", "layer", "group", "shift", "mse_mean", "delta_mse"]
            ]
            out_csv = os.path.join(result_dir, f"{ax}_mse_grouped.csv")
            summary_df.to_csv(out_csv, index=False)
            logging.info("Saved grouped MSE means to %s", out_csv)
def visualize_shift_cos_results(args, n_average=1):
    """
    绘制各层在不同位移扰动下的平均余弦相似度曲线。
    按 n_average 对模型做分组并取平均，并将分组平均结果保存为 CSV。

    读取文件：
        sx_cos.csv, sy_cos.csv, sz_cos.csv

    输出：
        sx_cos_plot.png, sy_cos_plot.png, sz_cos_plot.png
        sx_cos_grouped.csv, sy_cos_grouped.csv, sz_cos_grouped.csv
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

    # 找到目录下真实存在的 Cosine 文件
    valid_axes = [
        ax for ax in shift_axes
        if os.path.exists(os.path.join(result_dir, f"{ax}_cos.csv"))
    ]

    if not valid_axes:
        logging.warning("No cosine similarity result files found in %s", result_dir)
        return

    for ax in valid_axes:
        # 读入数据，例如 sx_cos.csv
        df_path = os.path.join(result_dir, f"{ax}_cos.csv")
        df = pd.read_csv(df_path)

        # === 建立模型到“组”映射 ===
        model_order = list(dict.fromkeys(df["model"]))        # 保持出现顺序
        group_cnt = math.ceil(len(model_order) / n_average)   # 不丢弃任何模型
        groups = [
            model_order[i * n_average:(i + 1) * n_average]
            for i in range(group_cnt)
        ]

        model2group = {}
        for idx, grp in enumerate(groups, start=1):
            for m in grp:
                model2group[m] = f"Model-{idx}"
        df["model_group"] = df["model"].map(model2group)

        # === 用来收集“分组平均后的数据”，后面写 CSV ===
        summary_list = []

        # === 逐层绘图 ===
        layers = sorted(df["l"].unique())
        plt.figure(figsize=(6 * len(layers), 4))

        for i, layer in enumerate(layers, start=1):
            plt.subplot(1, len(layers), i)
            has_zero_shift = False  # 这一层里是否存在 0-shift

            for g_name in sorted(
                set(model2group.values()),
                key=lambda x: int(x.split("-")[1])
            ):
                sub = df[(df["l"] == layer) & (df["model_group"] == g_name)]
                if sub.empty:
                    continue

                # 按 shift 聚合求平均 cosine similarity
                mean_cos = sub.groupby(ax)["cos"].mean().sort_index()

                # 相对基线：Δcos = cos - cos(shift=0)
                if 0 in mean_cos.index:
                    baseline = mean_cos.loc[0]
                    delta_cos = mean_cos - baseline
                    has_zero_shift = True
                else:
                    delta_cos = mean_cos  # 若无 0 shift，就画绝对值
                    logging.warning(
                        "Layer %s %s (Cos): no zero-shift baseline found – plotting absolute cosine",
                        layer, ax
                    )

                # ==== 把平均结果存入 summary_list，用于后面输出 CSV ====
                tmp = pd.DataFrame({
                    "shift": mean_cos.index,
                    "cos_mean": mean_cos.values,
                    "delta_cos": delta_cos.values,
                })
                tmp["direction"] = ax           # sx / sy / sz
                tmp["layer"] = layer
                tmp["group"] = g_name           # Model-1, Model-2, ...
                summary_list.append(tmp)
                # ====================================================

                # 画图：Δcos（若无 0-shift，则为绝对 cos）
                plt.plot(mean_cos.index, delta_cos, marker="o", label=g_name)

            plt.xlabel(f"{ax} shift (pixels)")
            ylabel = "ΔCosine (vs. 0-shift)" if has_zero_shift else "Cosine similarity"
            plt.ylabel(ylabel)
            plt.title(f"Layer {layer} · {ax.upper()} shift (Cosine)")
            plt.grid(True)
            plt.legend(fontsize=8)

        plt.tight_layout()
        out_png = os.path.join(result_dir, f"{ax}_cos_plot.png")
        plt.savefig(out_png, dpi=600)
        logging.info("Saved %s", out_png)

        # === 写出该方向(ax)的分组平均 Cosine 结果到 CSV ===
        if summary_list:
            summary_df = pd.concat(summary_list, ignore_index=True)
            summary_df = summary_df[
                ["direction", "layer", "group", "shift", "cos_mean", "delta_cos"]
            ]
            out_csv = os.path.join(result_dir, f"{ax}_cos_grouped.csv")
            summary_df.to_csv(out_csv, index=False)
            logging.info("Saved grouped cosine means to %s", out_csv)


import utils.model_io as mio
if __name__ == '__main__':
    result_dir = f"./results/1215-013649-1_linear_transform_model-YwfQ"   # ncf=0.6
    with open(f"{result_dir}/config.yml", "r") as f:
        model_args = yaml.load(f, Loader=yaml.Loader)
    layer_num = [0,1,2,3]
    # x\y方向一起分析，z方向单独分析
    norm_factor = 8e-6
    # ncf=0.6,xy:16e-6,z:4e-3,z方向重新定。
    # ncf变化：xy:16e-6,z:0.8e-3
    length = 12e-6  # 总长度
    dx = 1e-6
    # dx = 1e-6  # 间距（自己设，比如 0.8um）
    # 计算需要的点数（含 0 和 length）
    num = int(round(length / dx)) + 1
    shift_1d = torch.arange(0, num, dtype=torch.float32) * dx / norm_factor
    shiftxs = [shift_1d for _ in range(4)]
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

    args = config(result_dir, prex='combined', shiftx=shiftxs, shifty=shiftys, shiftz=shiftzs)

    data = torch.load("./data/linear_trans_dataset.pth")
    train_set = MyDataset(data['train'])
    valid_set = MyDataset(data["valid"])
    valid_dataloader = DataLoader(dataset=valid_set, batch_size=128,
                                  num_workers=4, shuffle=True, prefetch_factor=10, persistent_workers=True)

    for i in range(15):
        net = mio.load_model_from_results(result_dir,f"net_params_setting{i + 1}.pth", device='cuda')
        net.eval()
        args['model_prefix'] = f'model{i+1}'
        evaluate_robustness(args, net, model_args, valid_dataloader, layer_num=layer_num, shiftxs=shiftxs, shiftys=shiftys, shiftzs=shiftzs)

    visualize_shift_mse_results(args,3)
    # visualize_shift_cos_results(args,3)
