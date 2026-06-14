import numpy as np
import matplotlib.pyplot as plt
from scipy.special import genlaguerre
import tkinter as tk
from matplotlib.animation import FuncAnimation

def w_z(z, w0, zR):
    return w0 * np.sqrt(1 + (z / zR) ** 2)

def R_z(z, zR):
    return np.inf if z == 0 else np.abs(z) * (1 + (zR / z) ** 2)

def gouy_z(z, zR):
    return np.arctan(z / zR)

def LG_beam(r, phi, wavelength, w0, zR, z, ls, ps, normalization21=True):
    wz = w_z(z, w0, zR)
    Rz = R_z(z, zR)
    gouy = gouy_z(z, zR)
    norm = 1 / wz
    LGs = np.zeros(r.shape, dtype=complex)
    for i, l in enumerate(ls):
        if len(ps) != len(ls):
            raise ValueError("p and l must have same length!")
        p = ps[i]
        laguerre_poly = genlaguerre(p, np.abs(l))(2 * r ** 2 / wz ** 2)
        amplitude = (np.sqrt(2) * r / wz) ** np.abs(l) * laguerre_poly * np.exp(-r ** 2 / wz ** 2)
        phase = np.exp(-1j * l * phi) * np.exp(-1j * 2 * np.pi / wavelength * r ** 2 / (2 * Rz)) * np.exp(1j * (2 * p + abs(l) + 1) * gouy)
        LG = norm * amplitude * phase
        if normalization21:
            LG = LG / np.max(np.abs(LG))
        LGs += LG
    return LGs

def calculate_rms_radius(intensity, r):
    r_flat = r.flatten()
    inten_flat = intensity.flatten()
    return np.sqrt(np.sum(r_flat ** 2 * inten_flat) / np.sum(inten_flat))

def calculate_main_ring_radius(intensity, r):
    N = r.shape[0]
    x = r[N//2, :]
    radial_profile = intensity.mean(axis=0)
    center = N // 2
    prof = radial_profile[center:]
    xprof = x[center:]
    main_idx = np.argmax(prof)
    return xprof[main_idx]


def simulate_and_animate(l_values, p_values, wavelength, w0, N, pixel_size, z_gen, z_start, z_end, num_frames):
    grid_size = N * pixel_size / 2
    x = np.linspace(-grid_size, grid_size, N)
    X, Y = np.meshgrid(x, x)
    r = np.sqrt(X ** 2 + Y ** 2)
    phi = np.arctan2(Y, X)
    zR = np.pi * w0 ** 2 / wavelength

    LG = LG_beam(r, phi, wavelength, w0, zR, z_gen, l_values, p_values)

    fx = np.linspace(-1 / (2 * pixel_size), 1 / (2 * pixel_size), N)
    FX, FY = np.meshgrid(fx, fx)
    FSQ = FX ** 2 + FY ** 2

    z_list = np.linspace(z_start, z_end, num_frames)
    all_z = []
    rms_radii = []
    main_radii = []

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))

    im = ax1.imshow(np.abs(LG) ** 2, extent=[-grid_size * 1e3, grid_size * 1e3, -grid_size * 1e3, grid_size * 1e3], cmap='inferno')
    ax1.set_xlabel('x (mm)')
    ax1.set_ylabel('y (mm)')
    cbar = plt.colorbar(im, ax=ax1)
    cbar.set_label('Intensity')
    ax1.set_title('LG Beam Intensity')

    line_rms, = ax2.plot([], [], 'b-')
    ax2.set_xlim(z_start, z_end)
    ax2.set_xlabel('z (m)')
    ax2.set_ylabel('RMS Radius (m)')
    ax2.set_title('RMS Radius vs z')

    line_main, = ax3.plot([], [], 'g-')
    ax3.set_xlim(z_start, z_end)
    ax3.set_xlabel('z (m)')
    ax3.set_ylabel('Main Ring Radius (m)')
    ax3.set_title('Main Ring Radius vs z')

    def update(frame):
        z = z_list[frame]
        H = np.exp(1j * 2 * np.pi * z * np.sqrt(1 / wavelength ** 2 - FSQ))
        spectrum = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(LG)))
        Uz_f = spectrum * H
        Uz = np.fft.ifftshift(np.fft.ifft2(np.fft.ifftshift(Uz_f)))
        intensity = np.abs(Uz) ** 2
        intensity /= np.max(intensity)
        im.set_data(intensity)
        im.set_clim(0, 1)
        ax1.set_title(f'LG Beam Intensity at z = {z:.4f} m')

        rms_radius = calculate_rms_radius(intensity, r)
        main_radius = calculate_main_ring_radius(intensity, r)

        all_z.append(z)
        rms_radii.append(rms_radius)
        main_radii.append(main_radius)

        line_rms.set_data(all_z, rms_radii)
        line_main.set_data(all_z, main_radii)

        ax2.set_ylim(0, max(rms_radii) * 1.2)
        ax3.set_ylim(0, max(main_radii) * 1.2)

        return [im, line_rms, line_main]

    global animation_reference
    animation_reference = FuncAnimation(fig, update, frames=num_frames, interval=100, blit=False, repeat=False)
    plt.show()

def run_ui():
    root = tk.Tk()
    root.title("LG Beam Simulation with RMS and Main Ring Tracking")

    tk.Label(root, text="l values (comma)").grid(row=0, column=0)
    l_entry = tk.Entry(root)
    l_entry.insert(0, "1")
    l_entry.grid(row=0, column=1)

    tk.Label(root, text="p values (comma)").grid(row=1, column=0)
    p_entry = tk.Entry(root)
    p_entry.insert(0, "0")
    p_entry.grid(row=1, column=1)

    tk.Label(root, text="Wavelength (m)").grid(row=2, column=0)
    wl_entry = tk.Entry(root)
    wl_entry.insert(0, "532e-9")
    wl_entry.grid(row=2, column=1)

    tk.Label(root, text="Beam waist w0 (m)").grid(row=3, column=0)
    w0_entry = tk.Entry(root)
    w0_entry.insert(0, "1e-3")
    w0_entry.grid(row=3, column=1)

    tk.Label(root, text="Grid size N").grid(row=4, column=0)
    N_entry = tk.Entry(root)
    N_entry.insert(0, "512")
    N_entry.grid(row=4, column=1)

    tk.Label(root, text="Pixel size (m)").grid(row=5, column=0)
    px_entry = tk.Entry(root)
    px_entry.insert(0, "1e-4")
    px_entry.grid(row=5, column=1)

    tk.Label(root, text="Generation z (m)").grid(row=6, column=0)
    zgen_entry = tk.Entry(root)
    zgen_entry.insert(0, "0")
    zgen_entry.grid(row=6, column=1)

    tk.Label(root, text="z1 start (m)").grid(row=7, column=0)
    z1_entry = tk.Entry(root)
    z1_entry.insert(0, "0")
    z1_entry.grid(row=7, column=1)

    tk.Label(root, text="z2 end (m)").grid(row=8, column=0)
    z2_entry = tk.Entry(root)
    z2_entry.insert(0, "10")
    z2_entry.grid(row=8, column=1)

    tk.Label(root, text="Number of frames").grid(row=9, column=0)
    frames_entry = tk.Entry(root)
    frames_entry.insert(0, "30")
    frames_entry.grid(row=9, column=1)

    def on_run():
        l_values = [float(val.strip()) for val in l_entry.get().split(',')]
        p_values = [int(val.strip()) for val in p_entry.get().split(',')]
        wavelength = float(eval(wl_entry.get()))
        w0 = float(eval(w0_entry.get()))
        N = int(N_entry.get())
        pixel_size = float(eval(px_entry.get()))
        z_gen = float(eval(zgen_entry.get()))
        z1 = float(eval(z1_entry.get()))
        z2 = float(eval(z2_entry.get()))
        frames = int(frames_entry.get())

        simulate_and_animate(l_values, p_values, wavelength, w0, N, pixel_size, z_gen, z1, z2, frames)

    run_button = tk.Button(root, text="Run Simulation", command=on_run)
    run_button.grid(row=10, column=0, columnspan=2)
    root.mainloop()
def cal_p(l, MIPV2):
    p = np.round((0.5 * np.abs(l) + 1) ** 2 / (2 * MIPV2) - 0.5 * (np.abs(l) + 1))
    return p

def cal_MIPV(l, p):
    MIPV2 = (np.abs(l) + 2) ** 2 / (4 * (np.abs(l) + 2 * p + 1))
    return MIPV2
if __name__ == "__main__":
    run_ui()


