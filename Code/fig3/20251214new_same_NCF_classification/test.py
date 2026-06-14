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


result_dir = f"E:\WN\DL\\24-鲁棒性研究\code_v9.0.0\\results\\0719-220233-3_model_with_different_params-Hq0T"
Dmodel = mio.load_model_from_results(result_dir,"net_params_setting1.pth", device='cuda')
i=0
for m in Dmodel.mods:
    i+=1
    fig, ax = plt.subplots()
    # 去掉图像四周的边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    # 去掉刻度线
    ax.tick_params(axis='both', which='both', length=0)  # 设置刻度线长度为0
    # 如果你还想要去掉刻度标签
    ax.set_xticks([])
    ax.set_yticks([])
    ax.imshow(np.mod(m.mask.cpu().detach()*2*torch.pi,2*torch.pi), cmap='coolwarm')
    plt.tight_layout()
    plt.savefig(f"mask{i}.png", bbox_inches='tight', pad_inches=0, dpi=300)
    plt.show()