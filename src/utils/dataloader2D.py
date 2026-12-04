import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import pydicom
from torchvision import transforms
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='pydicom.pixels.decoders.base')

class Dataset_2D(Dataset):

    def __init__(self, data_root, data_path, load_labels=True, transform_w=None, transform_str=None, window_center=40, window_width=400, image_size=224):
        self.data_root = data_root
        self.data_path = data_path
        self.load_labels = load_labels
        self.transform_w = transform_w
        self.transform_str = transform_str
        self.window_center = window_center
        self.window_width = window_width
        self.image_size = image_size
        self.base_transform = transforms.Compose([transforms.Resize(image_size), transforms.CenterCrop(image_size), transforms.ToTensor()])
        self.samples = self._make_dataset(data_path)
        if load_labels:
            labels = [label for _, label in self.samples]
            unique_labels = set(labels)

    def _make_dataset(self, data_list_path):
        if not os.path.exists(data_list_path):
            raise FileNotFoundError(f'❌ Data list file not found: {data_list_path}')
        samples = []
        with open(data_list_path, 'r', encoding='utf-8-sig') as f:
            lines = f.readlines()
        for line in lines:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if self.load_labels:
                if len(parts) != 2:
                    raise ValueError(f"❌ Invalid format in labeled mode: '{line}'\n   Expected: 'path label', got {len(parts)} parts")
                img_path, label = (parts[0], int(parts[1]))
            else:
                img_path = parts[0]
                label = -1
            samples.append((img_path, label))
        return samples

    def _load_image(self, path):
        full_path = os.path.join(self.data_root, path)
        if not os.path.exists(full_path):
            raise FileNotFoundError(f'❌ Image not found: {full_path}')
        _, ext = os.path.splitext(path.lower())
        if ext == '.dcm':
            return self._load_dicom(full_path)
        else:
            with open(full_path, 'rb') as f:
                img = Image.open(f).convert('RGB')
            return img

    def _load_dicom(self, dicom_path):
        try:
            dcm = pydicom.dcmread(dicom_path)
            img_array = dcm.pixel_array.astype(np.float32)
            if len(img_array.shape) == 3:
                photometric = getattr(dcm, 'PhotometricInterpretation', '')
                if 'RGB' in photometric or img_array.shape[0] == 3:
                    if img_array.shape[0] == 3:
                        img_array = np.transpose(img_array, (1, 2, 0))
                elif img_array.shape[0] <= 4:
                    img_array = img_array[0]
            if len(img_array.shape) == 2:
                if hasattr(dcm, 'WindowCenter') and hasattr(dcm, 'WindowWidth'):
                    wc = dcm.WindowCenter
                    ww = dcm.WindowWidth
                    if isinstance(wc, pydicom.multival.MultiValue):
                        wc = float(wc[0])
                    if isinstance(ww, pydicom.multival.MultiValue):
                        ww = float(ww[0])
                else:
                    wc = (img_array.max() + img_array.min()) / 2
                    ww = img_array.max() - img_array.min()
                lower = wc - ww / 2
                upper = wc + ww / 2
                img_array = np.clip(img_array, lower, upper)
                img_array = ((img_array - lower) / (upper - lower) * 255.0).astype(np.uint8)
                img_array = np.stack([img_array] * 3, axis=-1)
            else:
                img_array = np.clip(img_array, 0, 255).astype(np.uint8)
            return Image.fromarray(img_array)
        except Exception as e:
            raise RuntimeError(f'❌ Failed to load DICOM file {dicom_path}: {str(e)}')

    def __getitem__(self, index):
        output = {}
        img_path, label = self.samples[index]
        img = self._load_image(img_path)
        img_base = self.base_transform(img)
        if self.transform_w is not None:
            img_pil = transforms.ToPILImage()(img_base)
            img_1 = self.transform_w(img_pil)
            if not isinstance(img_1, torch.Tensor):
                img_1 = transforms.ToTensor()(img_1)
        else:
            img_1 = img_base
        output['img_1'] = img_1
        if self.transform_str is not None:
            img_pil = transforms.ToPILImage()(img_base)
            img_2 = self.transform_str(img_pil)
            if not isinstance(img_2, torch.Tensor):
                img_2 = transforms.ToTensor()(img_2)
        else:
            img_2 = img_1
        output['img_2'] = img_2
        if self.load_labels and label != -1:
            output['target'] = torch.LongTensor([label]).squeeze()
            output['has_label'] = True
        else:
            output['target'] = torch.LongTensor([-1]).squeeze()
            output['has_label'] = False
        output['path'] = img_path
        output['idx'] = index
        return output

    def __len__(self):
        return len(self.samples)

def build_dataloader(data_root, data_path, batch_size=16, load_labels=True, transform_w=None, transform_str=None, shuffle=True, num_workers=0, drop_last=False, image_size=224, **kwargs):
    from torch.utils.data import DataLoader
    dataset = Dataset_2D(data_root=data_root, data_path=data_path, load_labels=load_labels, transform_w=transform_w, transform_str=transform_str, image_size=image_size, **kwargs)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, drop_last=drop_last, pin_memory=True)
    return (dataset, dataloader)
