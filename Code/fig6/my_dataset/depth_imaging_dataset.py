import torch,torchvision,torchaudio
import numpy as np
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import model.optical_unit as ou

if __name__=='__main__':
    # build dataset
    # input:a list of particle sample's complex-amp.
    # zi point --------------diffraction------------------>input plane
    # target:corresponding x and y point in camera plane
    device = 'cpu'
    input_params = {
        'Ny_s': int(-400),
        'Ny_e': int(399),
        'Nx_s': int(-400),
        'Nx_e': int(399),
        'px': 8e-6,
        'py': 8e-6,
    }  # 输入面大小, [y,x]
    lamb = 532e-9   # 波长
    coor = ou.FreDomainCoordinate(**input_params, device=device)
    mid_index = coor.Nx//2
    particle = torch.zeros_like(coor.x)
    particle[coor.r<=12e-6] = 1
    # z axis 0~10mm  ===> x axis 0~1600um(-200~200pixels)
    z_range = 50e-3
    dataset = []
    N = 5000
    pixel_range = 100
    inp_pixels = 256
    for i in range(N):
        z = torch.rand([])*z_range
        prop = ou.Propagator(lamb, device, coor, z)
        input_plane_complex_amp = prop(particle)
        # target=z*1e3
        target = torch.zeros_like(particle)
        target[(coor.r>=z*8e-3-8e-6)&(coor.r<=z*8e-3+8e-6)]=1
        target = target[mid_index-pixel_range//2:mid_index+pixel_range//2,mid_index-pixel_range//2:mid_index+pixel_range//2]
        # ind = int((z-(z_range/2))/z_range*pixel_range)
        # target[mid_index:mid_index+10, mid_index+ind]=1
        # target = target[mid_index:mid_index+10,mid_index-pixel_range//2:mid_index+pixel_range//2]
        # plt.figure()
        # plt.imshow(target.abs().cpu().detach().squeeze().squeeze())
        # plt.show()
        inp = input_plane_complex_amp[mid_index-inp_pixels:mid_index+inp_pixels, mid_index-inp_pixels:mid_index+inp_pixels]
        dataset.append([inp, target])
        pass
    train_dataset = dataset[:int(0.8*N)]
    valid_dataset = dataset[int(0.8*N):]
    torch.save({'train':train_dataset,'valid':valid_dataset}, 'data/depth_imaging_dataset.pth')
