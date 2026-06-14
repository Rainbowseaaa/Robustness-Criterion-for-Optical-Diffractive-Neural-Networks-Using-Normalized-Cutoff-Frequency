import torch
from torch.utils import data
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt


def logic_3operations_dataset_build(size: tuple) -> list:
    """
    size: (width, height)
    :param size:
    :return:
    """
    w = size[0]
    h = size[1]
    base = torch.zeros(h, w)
    F_region_l = (0, int(0.5 * h), 0, int(w / 3))  # (y1,y2,x1,x2)
    T_region_l = (int(0.5 * h), h, 0, int(w / 3))  # (y1,y2,x1,x2)
    Not_region = (0, int(h / 3), int(w / 3), int(2 * w / 3))
    Or_region = (int(h / 3), int(2 * h / 3), int(w / 3), int(2 * w / 3))
    And_region = (int(2 * h / 3), h, int(w / 3), int(2 * w / 3))
    F_region_r = (0, int(0.5 * h), int(2 * w / 3), w)  # (y1,y2,x1,x2)
    T_region_r = (int(0.5 * h), h, int(2 * w / 3), w)  # (y1,y2,x1,x2)

    F_or_T = [F_region_l, Or_region, T_region_r]
    T_or_F = [T_region_l, Or_region, F_region_r]
    F_and_T = [F_region_l, And_region, T_region_r]
    T_and_F = [T_region_l, And_region, F_region_r]
    F_and_F = [F_region_l, And_region, F_region_r]
    T_and_T = [T_region_l, And_region, T_region_r]
    F_not = [F_region_l, Not_region]
    T_not = [T_region_l, Not_region]
    not_F = [F_region_r, Not_region]
    not_T = [T_region_r, Not_region]

    dataset = [
        (mask_gen(w, h, F_or_T), 1),
        (mask_gen(w, h, T_or_F), 1),
        (mask_gen(w, h, F_and_T), 0),
        (mask_gen(w, h, T_and_F), 0),
        (mask_gen(w, h, F_and_F), 0),
        (mask_gen(w, h, T_and_T), 1),
        (mask_gen(w, h, F_not), 1),
        (mask_gen(w, h, T_not), 0),
        (mask_gen(w, h, not_F), 1),
        (mask_gen(w, h, not_T), 0),
    ]
    return dataset


def mask_gen(width: int, height: int, regions: list) -> torch.Tensor:
    # regions: tuple list,[region1 ,region2, region3]
    # region1: tuple, (y1,y2,x1,x2)
    mask = torch.zeros(height, width)
    for region in regions:
        mask[region[0]:region[1], region[2]:region[3]] = 1
    return mask


def result_mat(size: tuple, l: int) -> list:
    """
    size: (width, height)
    :param size:
    :param l:区域大小
    :return:
    """
    w = size[0]
    h = size[1]
    T_region = (int(h/2)-l, int(h/2)+l, int(w/3)-l, int(w/3)+l)  # (y1,y2,x1,x2)
    F_region = (int(h/2)-l, int(h/2)+l, int(2*w/3)-l, int(2*w/3)+l)  # (y1,y2,x1,x2)
    T_mask = mask_gen(w, h, [T_region])
    F_mask = mask_gen(w, h, [F_region])
    return [F_mask, T_mask]

if __name__ == "__main__":
    size = (42, 42)
    dataset = logic_3operations_dataset_build(size)
    result_mask = result_mat(size, 2)
    fig, ax = plt.subplots(2, 5)
    for i, mask in enumerate(dataset):
        ax[i // 5, i % 5].imshow(mask[0].numpy(), cmap='gray')
        ax[i // 5, i % 5].set_title(str(mask[1]))

    fig.tight_layout()
    fig.show()

    fig2, ax2 = plt.subplots(1,2)
    ax2[0].imshow(result_mask[0].numpy(), cmap='gray')
    ax2[1].imshow(result_mask[1].numpy(), cmap='gray')
    fig2.tight_layout()
    fig2.show()
    torch.save(dataset, 'logic_dataset.pth')
    torch.save(result_mask, 'result_mask.pth')