import matplotlib
matplotlib.use('TkAgg')
from scipy.special import gamma
import numpy as np
import matplotlib.pyplot as plt
import torch
def zernike_polynomial(n, m, r, theta):
    n, m = torch.tensor(n), torch.tensor(m)
    R_m__n = 0
    for s in range(0, (n - abs(m)) // 2 + 1):
        R_m__n += (-1) ** s * (
                    gamma(n - s + 1) / (gamma(s + 1) * gamma((n + m) // 2 - s + 1) * gamma((n - m) / 2 - s + 1))) * (
                      r) ** (n - 2 * s)
    G__m = np.cos(m * theta) if m >= 0 else np.sin(-m * theta)
    # R_m__n = torch.where((r) <= 1 , R_m__n, 0 )  # 如果需要圆形Aberration，则需要将r<=1的项置0
    Z_m__n = ((torch.sqrt(2 * (n + 1)) * R_m__n * G__m) if m != 0 else torch.sqrt((n + 1)) * R_m__n)
    return Z_m__n
def parity(number):
    if number%2 == 0:
        p = True
    else:
        p = False
    return p
def indexes(jfin):
    n_gra = np.zeros(jfin + 100)
    m_azi = np.zeros(jfin + 100)
    n = 1
    j = 0
    while j <= jfin:
        for mm in range(n + 1):
            j = int(((n * (n + 1)) / 2) + mm + 1)
            if parity(n) != parity(mm):
                m = mm + 1
            else:
                m = mm
            n_gra[j - 1] = n
            m_azi[j - 1] = m
        n = n + 1
    ngra = n_gra[jfin - 1]
    mazi = m_azi[jfin - 1]
    n = int(ngra)
    m = int(mazi)
    if parity(jfin)==False:
        m = -m
    return n, m
def ANSItoNOLL(index):
    Noll = np.array([1, 3, 2, 5, 4, 6, 9, 7, 8, 10, 15, 13, 11, 12, 14, 21, 19, 17, 16, 18, 20, 27, 25, 23, 22, 24, 26, 28, 35, 33, 31, 29, 30, 32, 34, 36, 45, 43, 41, 39, 37, 38, 40, 42, 44, 55, 53, 51, 49, 47, 46, 48, 50, 52, 54, 65, 63, 61, 59, 57, 56, 58, 60, 62, 64, 66, 77, 75, 73, 71, 69, 67, 68, 70, 72, 74, 76, 78, 91, 89, 87, 85, 83, 81, 79, 80, 82, 84, 86, 88, 90, 105, 103, 101, 99, 97, 95, 93, 92, 94, 96, 98, 100, 102, 104, 119, 117, 115, 113, 111, 109, 107, 106, 108, 110, 112, 114, 116, 118, 120])
    return Noll[index]
def m_zern(j_expand, r, theta):
    zpj = []
    for j in range(j_expand):
        if j==0 or j==1:
            continue
        n,m = indexes(j)
        zpj.append(zernike_polynomial(n, m, r, theta))
    return torch.stack(zpj,dim=-1)
if __name__ == "__main__":
    x = torch.linspace(-1,1,100)
    y = x
    xx,yy = torch.meshgrid(x,y,indexing='xy')
    r = torch.sqrt(xx**2+yy**2)
    theta = torch.atan2(yy,xx)
    jfin = 10
    coef = torch.rand(10, requires_grad=True)

    ngra, mazi = indexes(jfin)
    zpj = m_zern(jfin, r, theta)
    zp = torch.sum(coef*zpj, dim=-1)
    plt.figure()
    plt.imshow(zp.detach())
    plt.show()

