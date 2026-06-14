import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage import measure  # 提供 marching_cubes 实现
from matplotlib.animation import FuncAnimation
def same_seed(seed):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_valid_split(dataset, train_ratio=0.8, seed=5201314):
    # 数据集分割为训练集和验证集
    dataset_size = len(dataset)
    train_size = int(dataset_size * train_ratio)
    valid_size = dataset_size - train_size
    train_dataset, valid_dataset = torch.utils.data.random_split(dataset, [train_size, valid_size],
                                                                 generator=torch.Generator().manual_seed(seed))
    return train_dataset, valid_dataset

def binarize(image):
    return (image > 0.5).float()  # 将像素值大于0.5的设为1，其余设为0
def filter_dataset(dataset, classes):
    indices = [i for i, (x, y) in enumerate(dataset) if y in classes]
    return Subset(dataset, indices)
def center_crop(tensor, crop_size):
    # 计算中心位置
    height, width = tensor.shape
    if crop_size > min(height, width):
        Warning("Crop size cannot be larger than the input tensor size.")
        return tensor
    top = (height - crop_size) // 2
    left = (width - crop_size) // 2
    # 进行切片操作
    cropped_tensor = tensor[top:top + crop_size, left:left + crop_size]
    return cropped_tensor
def convert_to_DMDsize(img, DMD_size=(1080, 1920)):    # 补零适应DMD显示区域
    img_size = img.shape    # (H, W)
    left = (DMD_size[1] - img_size[1]) // 2
    right = DMD_size[1] - img_size[1] - left
    top = (DMD_size[0] - img_size[0]) // 2
    bottom = DMD_size[0] - img_size[0] - top
    img = torch.nn.functional.pad(img, (left, right, top, bottom), mode="constant", value=0)
    return img
def center_zeros(tensor, crop_size, ):
    # 计算中心位置
    tensor_ = torch.zeros_like(tensor)
    height, width = tensor.shape
    top = (height - crop_size) // 2
    left = (width - crop_size) // 2
    # 进行切片操作
    tensor_[top:top + crop_size, left:left + crop_size] = tensor[top:top + crop_size, left:left + crop_size]
    return tensor_
def FWHM(y):
    """
    计算一维信号的半高全宽（含亚像素插值）

    参数:
        y (array): 一维强度数组

    返回:
        float: 半高全宽对应的精确像素数（含小数）
    """
    if not isinstance(y, np.ndarray) or len(y.shape) != 1:
        raise ValueError("输入需为一维numpy数组")

    # 生成隐含的x轴坐标
    x = np.arange(len(y))

    # 寻找最大值位置
    max_idx = np.argmax(y)
    max_val = y[max_idx]
    half_max = max_val / 2

    # 查找左侧交界点
    left_idx = max_idx
    while left_idx > 0 and y[left_idx] > half_max:
        left_idx -= 1

    # 查找右侧交界点
    right_idx = max_idx
    while right_idx < len(y) - 1 and y[right_idx] > half_max:
        right_idx += 1

    # 亚像素插值
    def interpolate(i1, i2):
        """线性插值计算精确交点"""
        if y[i2] == y[i1]:  # 防止除以零
            return x[i1]
        w = (half_max - y[i1]) / (y[i2] - y[i1])
        return x[i1] + w * (x[i2] - x[i1])

    # 计算精确交点
    x_left = interpolate(left_idx, left_idx + 1)
    x_right = interpolate(right_idx - 1, right_idx)

    return abs(x_right - x_left)

def show_3D_isosurface(value):
    size = value.shape[0]
    x, y, z = np.mgrid[:size, :size, :size]
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"}, figsize=[8, 8])
    ax.set_xlabel('X'), ax.set_ylabel('Y'), ax.set_zlabel('Z')
    # 等值面绘制
    verts, faces, _, _ = measure.marching_cubes(value, level=value.max() * 0.5)
    mesh = Poly3DCollection(verts[faces], alpha=0.5)
    mesh.set_facecolor(plt.cm.viridis(0.5))
    ax.add_collection3d(mesh)
    # 设置坐标轴范围
    ax.set_xlim(0, size), ax.set_ylim(0, size), ax.set_zlim(0, size)
    plt.tight_layout()
    plt.show()
    return
def show_3D_target(value, threshold=0.1):
    size = value.shape[0]
    xs, ys, zs = np.meshgrid(
        np.arange(size),  # x轴坐标
        np.arange(size),  # y轴坐标
        np.arange(size),  # z轴坐标
        indexing='xy'  # 确保索引顺序一致
    )
    value = value/value.max()
    loc = value.flatten() > threshold
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"},figsize=[7, 7])
    ax.set_xlabel('X Axis')
    ax.set_ylabel('Y Axis')
    ax.set_zlabel('Z Axis')
    # 强制设置坐标轴范围为 0 到 19
    ax.set_xlim([0, size - 1])
    ax.set_ylim([0, size - 1])
    ax.set_zlim([0, size - 1])
    # 或强制统一 z-order（替代方案）
    scatter = ax.scatter(
        xs.flatten()[loc],
        ys.flatten()[loc],
        zs.flatten()[loc],
        c=value.flatten()[loc],
        cmap='viridis',
        zorder=1,  # 统一渲染层级
        s=50
    )
    # 添加颜色条
    fig.colorbar(scatter, shrink=0.5, aspect=5)
    plt.show()
    return
def show_3D_projections(value):
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))

    # X-Y 平面最大值投影
    axs[0].imshow(np.max(value, axis=2), cmap='viridis')
    axs[0].set_title("X-Y Projection")

    # X-Z 平面最大值投影
    axs[1].imshow(np.max(value, axis=1), cmap='viridis')
    axs[1].set_title("X-Z Projection")

    # Y-Z 平面最大值投影
    axs[2].imshow(np.max(value, axis=0), cmap='viridis')
    axs[2].set_title("Y-Z Projection")

    plt.tight_layout()
    plt.show()


def animate_3D_slices(value):
    fig, ax = plt.subplots()
    def update(frame):
        ax.clear()
        ax.imshow(value[:, :, frame], cmap='viridis', vmax = value.max())
        ax.set_title(f"Slice {frame}")

    ani = FuncAnimation(
        fig, update,
        frames=value.shape[2],
        interval=500,
        blit=False  # 关键改动：禁用 blit
    )
    plt.show()
    return ani
def shift_tensor_fft(x, shiftx=0.0, shifty=0.0):
    """
    使用傅里叶变换在横向和纵向上进行亚像素偏移。

    参数:
    x (torch.Tensor): 输入 tensor，假设为 2D，float 类型。
    shiftx (float): 横向偏移（像素），正值右移，负值左移。
    shifty (float): 纵向偏移（像素），正值下移，负值上移。

    返回:
    torch.Tensor: 偏移后的 tensor。
    """
    if x.ndim != 2:
        raise ValueError("只支持 2D tensor。")
    H, W = x.shape
    # 生成频率坐标
    fy = torch.fft.fftfreq(H, d=1.0).to(x.device).unsqueeze(1)  # [H, 1]
    fx = torch.fft.fftfreq(W, d=1.0).to(x.device).unsqueeze(0)  # [1, W]
    # 计算相位因子
    phase_shift = torch.exp(-2j * torch.pi * (fx * shiftx + fy * shifty))  # [H, W]
    # FFT、乘相位、逆FFT
    X_fft = torch.fft.fft2(x)
    X_fft_shifted = X_fft * phase_shift
    x_shifted = torch.fft.ifft2(X_fft_shifted).real  # 取实部
    return x_shifted