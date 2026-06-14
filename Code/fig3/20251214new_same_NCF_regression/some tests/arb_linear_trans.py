import torch
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np


def linear_trans_matrix(size: int) -> torch.tensor:
    return torch.randn(size**2, size**2)

if __name__ == '__main__':
    size = 4
    A = linear_trans_matrix(size)
    A_ = torch.linalg.inv(A)

    img = torch.randn(size, size)
    img_ = img.reshape(-1,1)
    outp = torch.matmul(A, img_)
    img_t = torch.matmul(A_, outp)
    fig, ax = plt.subplots(1, 3)
    ax[0].imshow(img)
    ax[1].imshow(outp.reshape(size, size))
    ax[2].imshow(img_t.reshape(size, size))
    plt.show()

