import matplotlib.patches as patches
import glob
import re
import seaborn as sns
import pandas as pd
import logging
import os
import random
import shutil
import torch.nn as nn
import string
from datetime import datetime
from utils.utils2 import *
import torch
import yaml
import torchvision
from model import DNN1, my_loss_function
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup
from model import optical_unit as ou
from torchvision import transforms
from utils.utils import *
import utils.model_io as mio

def make_config(path):
    args = {
        "DEBUG": True,
        "seed": None,
        "EXP_NAME": "3_model_with_different_params",

        "===Model===": None,
        "network": {'lr': 1e-3, 'pretrained': False},
        "train": {'batch_size': 128, 'epochs': 10, 'lr': 1e-3, },
    }
    os.makedirs('configs', exist_ok=True)
    with open(f'configs/{path}', 'w') as file:
        yaml.dump(args, file)
    print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}---Config file created successfully.")


def config():
    """Config file for training."""
    # Config file
    with open("configs/3_train_with_different_params.yml") as f:
        args = yaml.load(f, Loader=yaml.FullLoader)
    # ==> Result folder
    characters = string.ascii_letters + string.digits
    random_string = "".join(random.choice(characters) for i in range(4))
    current_time = datetime.now().strftime("%m%d-%H%M%S")
    exp_name = current_time + '-' + args["EXP_NAME"] + '-' + random_string
    result_dir = f"./results/{exp_name}"
    os.makedirs(result_dir, exist_ok=True)
    args["result_dir"] = result_dir

    if args["seed"] is None:
        seed = random.randint(0, 100)
        args["seed"] = seed
    set_seed(args["seed"])

    # ==> Log
    set_logger(result_dir)
    logging.info(f"EXP: {args['EXP_NAME']}")
    if not args["DEBUG"]:
        raise Exception("Add your wandb logging config here.")
    # ==> Device
    if torch.cuda.is_available():
        args["device"] = torch.device("cuda")
        args["num_gpus"] = torch.cuda.device_count()
        logging.info(f"Using {args['num_gpus']} {torch.cuda.get_device_name(0)} GPU(s)")
    else:
        args["device"] = torch.device("cpu")
        logging.info("Using CPU")
    # ==> Save config and original code
    with open(f"{result_dir}/config.yml", "w") as f:
        yaml.dump(args, f)
    shutil.copy("p3_train_with_different_params.py", f"{result_dir}/p3_train_with_different_params.py")
    return args


class model(nn.Module):
    def __init__(self, param, device='cuda'):
        # ncf = NP^2/(d lambda)
        super(model, self).__init__()
        self.params_setting_number = param['number']
        self.param = param
        self.lamb = 532e-9
        px = param['px']
        self.N_mod = param['N_mod']  # 调制层大小
        d = param['d']
        self.layers_num = 4
        self.ncf = self.N_mod * px ** 2 / self.lamb / d
        # todo:print fresnel number
        Fresnel_number = px ** 2 / (d * self.lamb)
        Connections = 1 / Fresnel_number
        logging.info(f"Connections per pixel is {Connections} pixels, NCF={self.ncf}")
        # 坐标系大小
        self.p = int(Connections//2)
        self.N = self.N_mod + self.p * 2
        self.distance = [d] * 5
        self.layer_params = {
            'Ny_s': int(-self.N // 2),
            'Ny_e': int(self.N // 2 - 1),
            'Nx_s': int(-self.N // 2),
            'Nx_e': int(self.N // 2 - 1),
            'px': px,
            'py': px
        }  # 输入面大小, [y,x]

        self.shiftx = [0, ] * 100
        self.shifty = [0, ] * 100
        self.class_region_centers = [[0.3, 0.25], [0.5, 0.25], [0.7, 0.25],
                                     [0.2, 0.5], [0.4, 0.5], [0.6, 0.5], [0.8, 0.5],
                                     [0.3, 0.75], [0.5, 0.75], [0.7, 0.75]
                                     ]
        self.class_region_pixels = param['crp']
        # todo: coordinate
        self.coor = []
        for i in range(self.layers_num + 2):
            self.coor.append(ou.FreDomainCoordinate(self.layer_params['Ny_s'], self.layer_params['Ny_e'],
                                                    self.layer_params['Nx_s'], self.layer_params['Nx_e'],
                                                    self.layer_params['py'], self.layer_params['px'], device))

        self.mods = nn.ModuleList([
            ou.Modulator(Ny=self.N_mod, Nx=self.N_mod)
            for _ in range(self.layers_num)  # mod1 ~ mod5 对应 coor[1] ~ coor[5]
        ])
        # if ncf > 0.6:
        self.prop0 = ou.Propagator(self.lamb, self.coor[0], self.distance[0], device)
        self.prop1 = ou.Propagator(self.lamb, self.coor[1], self.distance[1], device)
        self.prop2 = ou.Propagator(self.lamb, self.coor[2], self.distance[2], device)
        self.prop3 = ou.Propagator(self.lamb, self.coor[3], self.distance[3], device)
        self.prop4 = ou.Propagator(self.lamb, self.coor[4], self.distance[4], device)
        # else:
        #     self.prop0 = ou.BluesteinPropagator(self.lamb,self.coor[0],self.coor[1],self.distance[0],args['device'])
        #     self.prop1 = ou.BluesteinPropagator(self.lamb,self.coor[1],self.coor[2],self.distance[1],args['device'])
        #     self.prop2 = ou.BluesteinPropagator(self.lamb,self.coor[2],self.coor[3],self.distance[2],args['device'])
        #     self.prop3 = ou.BluesteinPropagator(self.lamb,self.coor[3],self.coor[4],self.distance[3],args['device'])
        self.sensor = ou.sensor()
        self.sensor_N = param['sensor_N']
        self.detec = ou.IntensitySumInRegions(self.sensor_N, self.class_region_centers, self.class_region_pixels)
        logging.info(f"Optical model build successfully")

    def input_padding(self, x):
        p = (self.N_mod - x.shape[-1]) // 2
        x = F.pad(x, (p, p, p, p), "constant", 0.)
        return x

    def pad(self, x):
        x = F.pad(x, (self.p, self.p, self.p, self.p))
        return x

    def depad(self, x):
        if self.p == 0:
            return x
        x = x[..., self.p:-self.p, self.p:-self.p]
        return x

    def output_depad(self, x):
        p = (x.shape[-1] - self.sensor_N) // 2
        if p == 0:
            return x
        x = x[..., p:-p, p:-p]
        return x

    def pad_prop(self, x, prop):
        x = self.pad(x)
        x = prop(x)
        x = self.depad(x)
        return x

    def forward(self, x):
        x = self.input_padding(x)
        x = self.pad_prop(x, self.prop0)
        x = self.mods[0](x)
        x = self.pad_prop(x, self.prop1)
        x = self.mods[1](x)
        x = self.pad_prop(x, self.prop2)
        x = self.mods[2](x)
        x = self.pad_prop(x, self.prop3)
        x = self.mods[3](x)
        x = self.pad_prop(x, self.prop4)
        s = self.sensor(x)
        s = self.output_depad(s)
        x = self.detec(s)
        if x.dim() > 2:
            x = x.squeeze()
        return x, s

    def test_show(self):
        sample = torch.zeros(self.N_mod, self.N_mod).to(args['device'])
        sample[0, 0] = 1
        sample = self.pad(sample)
        sample = self.prop0(sample)
        fig, ax = plt.subplots(1, 2)
        img_abs = ax[0].imshow(sample.abs().detach().cpu().numpy())
        img_phase = ax[1].imshow(sample.angle().detach().cpu().numpy())
        # 加方框：光学调制层范围
        p_start = self.p
        p_end = sample.shape[-1] - self.p  # 注意这里取 shape 的最后一维
        # 在左图（abs图）加框
        rect = patches.Rectangle(
            (p_start, p_start),  # 左上角坐标
            p_end - p_start,  # 宽度
            p_end - p_start,  # 高度
            linewidth=2,
            edgecolor='red',
            facecolor='none'
        )
        ax[0].add_patch(rect)
        ax[0].set_title("Amplitude")
        ax[1].set_title("Phase")
        fig.suptitle(f"distance = {self.distance[0]}")
        return fig


def D2NN_train(model, args):
    device = args["device"]
    result_dir = args["result_dir"]

    # ==>Dataset:
    trans = transforms.Compose([
        transforms.Resize(model.param['image_res']),
        transforms.ToTensor(),
    ])
    train_dataset = torchvision.datasets.MNIST(root='./data', train=True, transform=trans, download=True)
    train_dataset, valid_dataset = train_valid_split(train_dataset, train_ratio=0.8, seed=args["seed"])

    train_dataloader = DataLoader(dataset=train_dataset, batch_size=args['train']["batch_size"],
                                  num_workers=4,
                                  shuffle=True, prefetch_factor=10, persistent_workers=True)
    valid_dataloader = DataLoader(dataset=valid_dataset, batch_size=args['train']["batch_size"],
                                  num_workers=4,
                                  shuffle=True, prefetch_factor=10, persistent_workers=True)
    # ==> network optimizer
    batchs = len(train_dataloader)
    epochs = args["train"]["epochs"]
    optimizer = torch.optim.Adam(model.parameters(), lr=args['train']["lr"])
    net_sche = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs * batchs, eta_min=0, last_epoch=-1
    )
    # ==> Criterion
    cri_1 = nn.CrossEntropyLoss()
    # ==> Training
    log_data = []
    for epoch in range(args["train"]["epochs"]):
        # ==> Train 1 epoch
        model.train()
        model.discretion_bits = None
        tra_losses = []
        tra_accs = []
        train_bar = tqdm(train_dataloader, position=0, leave=True)
        for batch_idx, (x, y) in enumerate(train_bar):
            x, y = x.to(device), y.to(device)
            pred, image = model(x)
            loss = cri_1(pred, y)
            acc = (pred.argmax(1) == y).float().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tra_losses.append(loss.item())
            tra_accs.append(acc.item())
            # 添加数据到 log_data 列表
            log_data.append({
                'Epoch': epoch,
                'Batch': batch_idx,
                'Type': 'Train',
                'Loss': loss.item(),
                'Accuracy': acc.item()
            })
            train_bar.set_postfix({'loss': f'{loss.detach().item():.4f}',
                                   "acc": f'{acc.detach().item():.4f}'})
        # ==> Evaluate
        model.eval()
        val_losses = []
        val_accs = []
        val_bar = tqdm(valid_dataloader, position=0, leave=True)
        for batch_idx, (x, y) in enumerate(val_bar):
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                pred, image = model(x)
                loss = cri_1(pred, y)
                acc = (pred.argmax(1) == y).float().mean()
                val_losses.append(loss.item())
                val_accs.append(acc.item())
                log_data.append({
                    'Epoch': epoch,
                    'Batch': batch_idx,
                    'Type': 'Valid',
                    'Loss': loss.item(),
                    'Accuracy': acc.item()
                })
                val_bar.set_postfix(
                    {'loss': f"{loss.detach().item():.4f}",
                     "acc": f"{acc.detach().item():.4f}"})
        logging.info(f"Epoch{epoch + 1} finishs.")
        logging.info(
            f"Epoch [{epoch + 1}/{args['train']['epochs']}], "
            f"Mean train loss [{np.mean(tra_losses):.4f}],"
            f"Mean train accuracies [{np.mean(tra_accs):.4f}]"
            f"Mean valid loss [{np.mean(val_losses):.4f}]"
            f"Mean valid accuracies [{np.mean(val_accs):.4f}] "
        )
    # ==> save model
    model.discretion_bits = None
    mio.save_model_state(model, f"{result_dir}/net_params_setting{model.params_setting_number}.pth", model_args=model.param)
    # torch.save(model, f"{result_dir}/net_params_setting{model.params_setting_number}.pth")
    #  ==> save mask
    fig, ax = plt.subplots(figsize=(12, 5), nrows=1, ncols=len(model.mods))
    for i, m in enumerate(model.mods):
        mask = m.mod_phase.angle().cpu().detach()
        ax[i].imshow(mask)
    plt.tight_layout()
    plt.savefig(f"{result_dir}/mask_model_params_setting{model.params_setting_number}.png")
    plt.close()
    # ==> save log
    df = pd.DataFrame(log_data, )
    df.to_csv(f'{result_dir}/log_model_params_setting{model.params_setting_number}.csv')
    pass


def plot_param_valid_summary(results_dir='./results'):
    log_files = glob(f'{results_dir}/**/log_model_params_setting*.csv', recursive=True)

    data_summary = {
        'ParamSetting': [],
        'Best_Valid_Loss': [],
        'Best_Valid_Acc': []
    }

    def extract_param_number(filename):
        match = re.search(r'log_model_params_setting(\d+)\.csv', filename)
        if match:
            return int(match.group(1))
        return None

    for log_file in log_files:
        df = pd.read_csv(log_file)
        param_number = extract_param_number(log_file)
        if param_number is None:
            continue

        valid_df = df[df['Type'] == 'Valid']

        if valid_df.empty:
            continue

        epoch_summary = valid_df.groupby('Epoch').agg({
            'Loss': 'mean',
            'Accuracy': 'mean'
        }).reset_index()

        best_epoch_row = epoch_summary.loc[epoch_summary['Accuracy'].idxmax()]
        best_loss = best_epoch_row['Loss']
        best_acc = best_epoch_row['Accuracy']

        data_summary['ParamSetting'].append(param_number)
        data_summary['Best_Valid_Loss'].append(best_loss)
        data_summary['Best_Valid_Acc'].append(best_acc)

    summary_df = pd.DataFrame(data_summary).sort_values(by='ParamSetting')

    # 绘制 Loss 曲线
    plt.figure(figsize=(10, 6))
    plt.plot(summary_df['ParamSetting'], summary_df['Best_Valid_Loss'], marker='o', label='Best Valid Loss (per epoch)')
    plt.xlabel('Parameter Setting Number')
    plt.ylabel('Loss')
    plt.title('Best Validation Loss (Epoch-level) vs Param Setting')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{results_dir}/best_loss_param_summary.png")
    plt.show()

    # 绘制 Accuracy 曲线
    plt.figure(figsize=(10, 6))
    plt.plot(summary_df['ParamSetting'], summary_df['Best_Valid_Acc'], marker='o',
             label='Best Valid Accuracy (per epoch)')
    plt.xlabel('Parameter Setting Number')
    plt.ylabel('Accuracy')
    plt.title('Best Validation Accuracy (Epoch-level) vs Param Setting')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{results_dir}/best_acc_param_summary.png")
    plt.show()

    return summary_df


def plot_param_train_summary(results_dir='./results'):
    log_files = glob(f'{results_dir}/**/log_model_params_setting*.csv', recursive=True)

    data_summary = {
        'ParamSetting': [],
        'Train_Loss': [],
        'Train_Acc': []
    }

    def extract_param_number(filename):
        match = re.search(r'log_model_params_setting(\d+)\.csv', filename)
        if match:
            return int(match.group(1))
        return None

    for log_file in log_files:
        df = pd.read_csv(log_file)
        param_number = extract_param_number(log_file)
        if param_number is None:
            continue

        last_epoch = df['Epoch'].max()
        last_train = df[(df['Epoch'] == last_epoch) & (df['Type'] == 'Train')]

        if last_train.empty:
            continue

        train_loss = last_train['Loss'].mean()
        train_acc = last_train['Accuracy'].mean()

        data_summary['ParamSetting'].append(param_number)
        data_summary['Train_Loss'].append(train_loss)
        data_summary['Train_Acc'].append(train_acc)

    summary_df = pd.DataFrame(data_summary).sort_values(by='ParamSetting')

    # 绘制 Loss 曲线
    plt.figure(figsize=(10, 6))
    plt.plot(summary_df['ParamSetting'], summary_df['Train_Loss'], marker='o', label='Train Loss')
    plt.xlabel('Parameter Setting Number')
    plt.ylabel('Loss')
    plt.title('Train Loss vs Param Setting')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{results_dir}/train_loss_param_summary.png")
    plt.show()

    # 绘制 Accuracy 曲线
    plt.figure(figsize=(10, 6))
    plt.plot(summary_df['ParamSetting'], summary_df['Train_Acc'], marker='o', label='Train Accuracy')
    plt.xlabel('Parameter Setting Number')
    plt.ylabel('Accuracy')
    plt.title('Train Accuracy vs Param Setting')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{results_dir}/train_acc_param_summary.png")
    plt.show()

    return summary_df


if __name__ == '__main__':
    config_path = '3_train_with_different_params.yml'
    make_config(config_path)
    args = config()
    # args['result_dir'] = './results/0524-210452-model with different ncf-kG3j'

    params = [  # 调制层大小
        # {'number': 1, "px": 8e-6, "N_mod": 400, "d": 36e-3, "crp": 4, "image_res": [28,28], "sensor_N": 100},
        # {'number': 2, "px": 8e-6, "N_mod": 400, "d": 36e-3, "crp": 4, "image_res": [56,56], "sensor_N": 100},
        # {'number': 3, "px": 8e-6, "N_mod": 400, "d": 36e-3, "crp": 4, "image_res": [84,84], "sensor_N": 100},

        # {'number': 1, "px": 8e-6, "N_mod": 100, "d": 12.02e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},

        # {'number': 1, "px": 8e-6, "N_mod": 100, "d": 60.075e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        # {'number': 2, "px": 8e-6, "N_mod": 100, "d": 60.075e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        # {'number': 3, "px": 8e-6, "N_mod": 100, "d": 60.075e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        #
        # {'number': 4, "px": 8e-6, "N_mod": 100, "d": 30.03e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        # {'number': 5, "px": 8e-6, "N_mod": 100, "d": 30.03e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        # {'number': 6, "px": 8e-6, "N_mod": 100, "d": 30.03e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        #
        # {'number': 7, "px": 8e-6, "N_mod": 100, "d": 20.02e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        # {'number': 8, "px": 8e-6, "N_mod": 100, "d": 20.02e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        # {'number': 9, "px": 8e-6, "N_mod": 100, "d": 20.02e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        #
        # {'number': 10, "px": 8e-6, "N_mod": 100, "d": 15.015e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        # {'number': 11, "px": 8e-6, "N_mod": 100, "d": 15.015e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        # {'number': 12, "px": 8e-6, "N_mod": 100, "d": 15.015e-3, "crp": 4, "image_res": [100, 100],"sensor_N": 100},
        #
        # {'number': 13, "px": 8e-6, "N_mod": 100, "d": 12.02e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        # {'number': 14, "px": 8e-6, "N_mod": 100, "d": 12.02e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        # {'number': 15, "px": 8e-6, "N_mod": 100, "d": 12.02e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        #
        # {'number': 16, "px": 8e-6, "N_mod": 100, "d": 10.01e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        # {'number': 17, "px": 8e-6, "N_mod": 100, "d": 10.01e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        # {'number': 18, "px": 8e-6, "N_mod": 100, "d": 10.01e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        #
        # {'number': 19, "px": 8e-6, "N_mod": 100, "d": 8.582e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        # {'number': 20, "px": 8e-6, "N_mod": 100, "d": 8.582e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        # {'number': 21, "px": 8e-6, "N_mod": 100, "d": 8.582e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        #
        # {'number': 22, "px": 8e-6, "N_mod": 100, "d": 7.51e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        # {'number': 23, "px": 8e-6, "N_mod": 100, "d": 7.51e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        # {'number': 24, "px": 8e-6, "N_mod": 100, "d": 7.51e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        #
        # {'number': 25, "px": 8e-6, "N_mod": 100, "d": 6.675e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        # {'number': 26, "px": 8e-6, "N_mod": 100, "d": 6.675e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        # {'number': 27, "px": 8e-6, "N_mod": 100, "d": 6.675e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        #
        # {'number': 28, "px": 8e-6, "N_mod": 100, "d": 6.01e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        # {'number': 29, "px": 8e-6, "N_mod": 100, "d": 6.01e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100},
        # {'number': 30, "px": 8e-6, "N_mod": 100, "d": 6.01e-3, "crp": 4, "image_res": [100, 100], "sensor_N": 100}

        {'number': 1, "px": 6e-6, "N_mod": 100, "d": 11.278e-3, "crp": 4, 'image_res': [100, 100],'sensor_N':100},
        {'number': 2, "px": 6e-6, "N_mod": 100, "d": 11.278e-3, "crp": 4, 'image_res': [100, 100], 'sensor_N': 100},
        {'number': 3, "px": 6e-6, "N_mod": 100, "d": 11.278e-3, "crp": 4, 'image_res': [100, 100], 'sensor_N': 100},

        {'number': 4, "px": 8e-6, "N_mod": 200, "d": 40.1e-3, "crp": 4, 'image_res': [200, 200],'sensor_N':100},
        {'number': 5, "px": 8e-6, "N_mod": 200, "d": 40.1e-3, "crp": 4, 'image_res': [200, 200], 'sensor_N': 100},
        {'number': 6, "px": 8e-6, "N_mod": 200, "d": 40.1e-3, "crp": 4, 'image_res': [200, 200], 'sensor_N': 100},

        {'number': 7, "px": 10e-6, "N_mod": 150, "d": 46.99e-3, "crp": 4, 'image_res': [150, 150], 'sensor_N': 100},
        {'number': 8, "px": 10e-6, "N_mod": 150, "d": 46.99e-3, "crp": 4, 'image_res': [150, 150], 'sensor_N': 100},
        {'number': 9, "px": 10e-6, "N_mod": 150, "d": 46.99e-3, "crp": 4, 'image_res': [150, 150], 'sensor_N': 100},

        {'number': 10, "px": 12e-6, "N_mod": 130, "d": 58.65e-3, "crp": 4, 'image_res': [130, 130], 'sensor_N': 100},
        {'number': 11, "px": 12e-6, "N_mod": 130, "d": 58.65e-3, "crp": 4, 'image_res': [130, 130], 'sensor_N': 100},
        {'number': 12, "px": 12e-6, "N_mod": 130, "d": 58.65e-3, "crp": 4, 'image_res': [130, 130], 'sensor_N': 100},

        {'number': 13, "px": 14e-6, "N_mod": 120, "d": 73.68e-3, "crp": 4, 'image_res': [120, 120], 'sensor_N': 100},
        {'number': 14, "px": 14e-6, "N_mod": 120, "d": 73.68e-3, "crp": 4, 'image_res': [120, 120], 'sensor_N': 100},
        {'number': 15, "px": 14e-6, "N_mod": 120, "d": 73.68e-3, "crp": 4, 'image_res': [120, 120], 'sensor_N': 100},
    ]
    logging.info(f"params list is [{params}]")
    for param in params:
        D2NN_model = model(param).to(args['device'])
        fig = D2NN_model.test_show()
        plt.savefig(f"{args['result_dir']}/sample_param{param['number']}.png")
        plt.close()
    for param in params:
        D2NN_model = model(param).to(args['device'])
        if args["network"]["pretrained"]:
            D2NN_model.load_state_dict(torch.load(args["network"]["pretrained"]))
        logging.info(f"Start training with param={param}")
        D2NN_train(D2NN_model, args)
    plot_param_train_summary(args['result_dir'])
    plot_param_valid_summary(args['result_dir'])
