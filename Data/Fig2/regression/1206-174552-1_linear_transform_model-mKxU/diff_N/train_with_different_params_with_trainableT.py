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
from my_dataset.my_dataset import MyDataset
from utils import model_io as mio
import inspect
def make_config(path):
    args = {
        "DEBUG": True,
        "seed": None,
        "EXP_NAME": "1_linear_transform_model",

        "===Model===": None,
        "network": {'lr': 1e-3, 'pretrained': False},
        "train": {'batch_size': 128, 'epochs': 100, 'lr': 1e-3, 'patience':5, 'min_delta':2e-5,},
    }
    os.makedirs('configs', exist_ok=True)
    with open(f'configs/{path}', 'w') as file:
        yaml.dump(args, file)
    print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}---Config file created successfully.")
def config():
    """Config file for training."""
    # Config file
    with open("configs/model_with_different_structures.yml") as f:
        args = yaml.load(f, Loader=yaml.FullLoader)
    # ==> Result folder
    characters = string.ascii_letters + string.digits
    random_string = "".join(random.choice(characters) for _ in range(4))
    current_time = datetime.now().strftime("%m%d-%H%M%S")
    exp_name = current_time + "-" + args["EXP_NAME"] + "-" + random_string
    result_dir = f"./results/{exp_name}"
    os.makedirs(result_dir, exist_ok=True)
    args["result_dir"] = result_dir
    # ==> Seed
    if args.get("seed") is None:
        seed = random.randint(0, 100)
        args["seed"] = seed
    set_seed(args["seed"])
    # ==> Log
    set_logger(result_dir)
    logging.info(f"EXP: {args['EXP_NAME']}")
    # if not args["DEBUG"]:
    #     raise Exception("Add your wandb logging config here.")
    # ==> Device
    if torch.cuda.is_available():
        args["device"] = torch.device("cuda")
        args["num_gpus"] = torch.cuda.device_count()
        logging.info(f"Using {args['num_gpus']} {torch.cuda.get_device_name(0)} GPU(s)")
    else:
        args["device"] = torch.device("cpu")
        logging.info("Using CPU")
    # ==> Save config
    with open(f"{result_dir}/config.yml", "w") as f:
        yaml.dump(args, f)
    # ==> Copy current .py file
    # 优先用 __file__，没有就用 inspect
    if "__file__" in globals():
        current_py = os.path.abspath(__file__)
    else:
        # notebook 或交互式下的兜底
        current_py = os.path.abspath(inspect.getfile(inspect.currentframe()))
    shutil.copy(current_py, os.path.join(result_dir, os.path.basename(current_py)))

    return args

class model(nn.Module):
    def __init__(self, param, device='cuda'):
        # ncf = NP^2/(d lambda)
        super(model, self).__init__()
        self.param = param
        self.params_setting_number = param['number']
        self.lamb = 532e-9
        px = param['px']
        self.N_mod = param['N_mod']  # 调制层大小
        d = param['d']
        self.layers_num = 4
        self.ncf = (self.N_mod * px ** 2 / self.lamb / d)/(1+(self.N_mod * px ** 2 / self.lamb / d))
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
        self.class_region_pixels = 3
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
        self.prop4 = ou.Propagator(self.lamb, self.coor[3], self.distance[4], device)
        self.sensor = ou.sensor()
        self.sensor_N = 8
        self.t = nn.Parameter(torch.tensor(1.,requires_grad=True,dtype=torch.float32))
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
        x = self.sensor(x)
        x = self.output_depad(x)/self.t
        if x.dim() > 2:
            x = x.squeeze()
        return x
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
    data = torch.load("./data/linear_trans_dataset.pth")
    train_set = MyDataset(data['train'])
    valid_set = MyDataset(data["valid"])
    train_dataloader = DataLoader(dataset=train_set, batch_size=args['train']["batch_size"],
                                  num_workers=4, shuffle=True, prefetch_factor=10, persistent_workers=True)
    valid_dataloader = DataLoader(dataset=valid_set, batch_size=args['train']["batch_size"],
                                  num_workers=4, shuffle=True, prefetch_factor=10, persistent_workers=True)
    # ==> network optimizer
    batchs = len(train_dataloader)
    epochs = args["train"]["epochs"]
    optimizer = torch.optim.Adam(model.parameters(), lr=args['train']["lr"])
    net_sche = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs * batchs, eta_min=0, last_epoch=-1
    )
    # ==> Criterion
    cri_1 = nn.MSELoss()
    # ==> Training
    log_data = []
    patience = args['train']['patience']
    min_delta = args['train']['min_delta']  # 可以调整：表示多小的改善算显著
    best_val_loss = float('inf')
    patience_counter = 0
    for epoch in range(args["train"]["epochs"]):
        # ==> Train 1 epoch
        model.train()
        model.discretion_bits = None
        tra_losses = []
        train_bar = tqdm(train_dataloader, position=0, leave=True)
        for batch_idx, (x, y) in enumerate(train_bar):
            x, y = x.to(device), y.to(device)
            yhat = model(x)
            loss = cri_1(yhat, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tra_losses.append(loss.item())
            # 添加数据到 log_data 列表
            log_data.append({
                'Epoch': epoch,
                'Batch': batch_idx,
                'Type': 'Train',
                'Loss': loss.item(),
            })
            train_bar.set_postfix({'loss': f'{loss.detach().item():.4f}'})
        # ==> Evaluate
        model.eval()
        val_losses = []
        val_bar = tqdm(valid_dataloader, position=0, leave=True)
        for batch_idx, (x, y) in enumerate(val_bar):
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                yhat = model(x)
                loss = cri_1(yhat, y)
                val_losses.append(loss.item())
                log_data.append({
                    'Epoch': epoch,
                    'Batch': batch_idx,
                    'Type': 'Valid',
                    'Loss': loss.item(),

                })
                val_bar.set_postfix(
                    {'loss': f"{loss.detach().item():.4f}"})
        mean_train_loss = np.mean(tra_losses)
        mean_val_loss = np.mean(val_losses)
        logging.info(f"Epoch{epoch + 1} finishs.")
        logging.info(
            f"Epoch [{epoch + 1}/{args['train']['epochs']}], "
            f"Mean train loss [{mean_train_loss:.4f}],"
            f"Mean valid loss [{mean_val_loss:.4f}]"
        )
        # ==> Early stopping check
        if best_val_loss - mean_val_loss > min_delta:
            best_val_loss = mean_val_loss
            patience_counter = 0  # reset counter
        else:
            patience_counter += 1
            logging.info(f"No improvement, patience counter: {patience_counter}/{patience}")
            if patience_counter >= patience:
                logging.info(f"Early stopping at epoch {epoch + 1}")
                break
    # ==> save model
    model.discretion_bits = None
    mio.save_model_state(model, f"{result_dir}/net_params_setting{model.params_setting_number}.pth",
                         model_args=model.param)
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
if __name__ == '__main__':
    config_path = '1_linear_transform_model.yml'
    make_config(config_path)
    args = config()
    params = [  # 调制层大小
        {'number': 1, "px": 8e-6, "N_mod": 100, "d": 30e-3, },
        {'number': 2, "px": 8e-6, "N_mod": 100, "d": 30e-3, },
        {'number': 3, "px": 8e-6, "N_mod": 100, "d": 30e-3, },

        {'number': 4, "px": 6e-6, "N_mod": 100, "d": 30e-3, },
        {'number': 5, "px": 6e-6, "N_mod": 100, "d": 30e-3, },
        {'number': 6, "px": 6e-6, "N_mod": 100, "d": 30e-3, },

        {'number': 7, "px": 12e-6, "N_mod": 100, "d": 30e-3},
        {'number': 8, "px": 12e-6, "N_mod": 100, "d": 30e-3},
        {'number': 9, "px": 12e-6, "N_mod": 100, "d": 30e-3},

        {'number': 10, "px": 8e-6, "N_mod": 50, "d": 30e-3, },
        {'number': 11, "px": 8e-6, "N_mod": 50, "d": 30e-3, },
        {'number': 12, "px": 8e-6, "N_mod": 50, "d": 30e-3, },

        {'number': 13, "px": 8e-6, "N_mod": 200, "d": 30e-3},
        {'number': 14, "px": 8e-6, "N_mod": 200, "d": 30e-3},
        {'number': 15, "px": 8e-6, "N_mod": 200, "d": 30e-3},

        {'number': 16, "px": 8e-6, "N_mod": 100, "d": 10e-3},
        {'number': 17, "px": 8e-6, "N_mod": 100, "d": 10e-3},
        {'number': 18, "px": 8e-6, "N_mod": 100, "d": 10e-3},

        {'number': 19, "px": 8e-6, "N_mod": 100, "d": 50e-3, },
        {'number': 20, "px": 8e-6, "N_mod": 100, "d": 50e-3},
        {'number': 21, "px": 8e-6, "N_mod": 100, "d": 50e-3},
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
