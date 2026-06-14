from torch.utils.data import Dataset


class MyDataset(Dataset):
    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform
        # if self.transform:
        #     for i in range(len(self.dataset)):
        #         self.dataset[i][0] = self.transform(self.dataset[i][0])
    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        if self.transform:
            sample = self.transform(self.dataset[idx][0])
        else:
            sample = self.dataset[idx][0]
        label = self.dataset[idx][1]
        return sample, label
