# repetition Perfect Laguerre–Gauss beams
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import genlaguerre
from matplotlib.animation import FuncAnimation


def LG_beam(r, phi, w0, ls, p, normalization21=True):
    LGs = np.zeros(r.shape, dtype=complex)
    for l in ls:
        N = p + (np.abs(l) + 1) / 2
        wkt = w0 / 2 / np.sqrt(2 * N)
        laguerre_poly = genlaguerre(p, np.abs(l))(2 * r**2 / wkt**2)
        amplitude = (np.sqrt(2)*r/wkt)**(np.abs(l))*laguerre_poly*np.exp(-r**2/wkt**2)
        phase = np.exp(-1j * l * phi)
        LG = amplitude * phase
        if normalization21:
            LG = LG/np.max(np.abs(LG))
        LGs += LG
    return LGs
if __name__ == "__main__":
    # 基础参数
    wavelength = 532e-9  # 波长 (m)
    k = 2 * np.pi / wavelength
    w0 = 1e-3  # 束腰 (m)
    l = [5]  # OAM 指数
    p = 11  # 径向模数
    N = 800  # 网格大小
    grid_size = 2e-3  # 空间范围 (m)
    dx = (2 * grid_size) / N
    zR = np.pi * w0 ** 2 / wavelength
    # 坐标网格
    x = np.linspace(-grid_size, grid_size, N)
    X, Y = np.meshgrid(x, x)
    r = np.sqrt(X ** 2 + Y ** 2)
    phi = np.arctan2(Y, X)
    # 频率坐标
    dfx = 1 / grid_size
    fx = np.linspace(-1 / dx / 2, 1 / dx / 2, N)
    fx, fy = np.meshgrid(fx, fx)
    FSQ = fx ** 2 + fy ** 2
    # LG
    LG = LG_beam(r, phi, w0, l, p, True)
    # 设置传播距离列表
    z_list = np.linspace(0, 0, 1)  # 从 0 到 0.5 m，分 60 帧
    intensity = np.abs(LG) ** 2
    intensity = intensity / np.max(intensity)
    # 创建动画
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(intensity, extent=[-grid_size * 1e3, grid_size * 1e3, -grid_size * 1e3, grid_size * 1e3],
                   cmap='inferno')
    ax.set_xlabel('x (mm)')
    ax.set_ylabel('y (mm)')
    ax.set_title('LG Beam Intensity Propagation')
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Intensity')
    def update(frame):
        z = z_list[frame]
        H = np.exp(1j * 2 * np.pi * z * np.sqrt(1 / wavelength ** 2 - FSQ))
        spectrum = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(LG)))
        Uz_f = spectrum * H
        Uz = np.fft.ifftshift(np.fft.ifft2(np.fft.ifftshift(Uz_f)))
        intensity = np.abs(Uz) ** 2
        intensity = intensity / np.max(intensity)
        im.set_data(intensity)
        ax.set_title(f'LG Beam Intensity at z = {z:.3f} m')
        return [im]
    ani = FuncAnimation(fig, update, frames=len(z_list), interval=100, blit=False)
    plt.show()
