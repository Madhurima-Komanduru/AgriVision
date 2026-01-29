import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

class CottonDataset(Dataset):
    def __init__(self, root_dir, csv_file, transform=None):
        self.root_dir = root_dir
        self.labels = pd.read_csv(csv_file)
        self.transform = transform

        self.image_paths = []
        self.phase_labels = []

        self.phase_map = {
            "phase1_vegetative": 0,
            "phase2_flowering": 1,
            "phase3_bursting": 2,
            "phase4_harvest": 3
        }

        for phase in os.listdir(root_dir):
            for img in os.listdir(os.path.join(root_dir, phase)):
                self.image_paths.append(os.path.join(root_dir, phase, img))
                self.phase_labels.append(self.phase_map[phase])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")

        img_name = os.path.basename(img_path)
        health_label = int(self.labels[self.labels.image_name == img_name]["is_damaged"].values[0])

        if self.transform:
            image = self.transform(image)

        return image, self.phase_labels[idx], health_label
