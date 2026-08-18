import os
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class HistogramEqualization:
    """Custom transform for histogram equalization (Input Enrichment)."""
    def __call__(self, img):
        return ImageOps.equalize(img)

class FER2013Dataset(Dataset):
    def __init__(self, img_dir, csv_path, transform=None, max_per_class=None):
        self.img_dir = img_dir
        self.csv_path = csv_path
        self.transform = transform
        self.samples = []
        self.max_per_class = max_per_class
        
        # FER2013Plus 8 valid emotion classes (0-7)
        self.classes = ['neutral', 'happiness', 'surprise', 'sadness', 'anger', 'disgust', 'fear', 'contempt']
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        self.idx_to_class = {idx: cls_name for idx, cls_name in enumerate(self.classes)}
        self._prepare_dataset()

    def _prepare_dataset(self):
        import csv
        class_counts = {idx: 0 for idx in range(8)}
        
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"Label CSV file not found: {self.csv_path}")
            
        with open(self.csv_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or len(row) < 12:
                    continue
                filename = row[0]
                # Votes are from column index 2 to 11
                try:
                    votes = [float(v) for v in row[2:12]]
                except ValueError:
                    continue
                
                # Compute dominant emotion using majority voting
                dominant_idx = votes.index(max(votes))
                
                # If dominant emotion is unknown (8) or NF (9), discard
                if dominant_idx >= 8:
                    continue
                
                # Apply per-class limit if specified
                if self.max_per_class is not None and class_counts[dominant_idx] >= self.max_per_class:
                    continue
                
                img_path = os.path.join(self.img_dir, filename)
                if os.path.exists(img_path):
                    self.samples.append((img_path, dominant_idx))
                    class_counts[dominant_idx] += 1

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert('L')  # FER2013 is grayscale
        if self.transform:
            img = self.transform(img)
        return img, label

# Data transforms (including histogram equalization and augmentation)
train_transform = transforms.Compose([
    HistogramEqualization(),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

test_transform = transforms.Compose([
    HistogramEqualization(),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

# Dataset and DataLoader setup
def get_dataloaders(train_img_dir, train_csv, test_img_dir, test_csv, batch_size=64, num_workers=2, max_train_per_class=None, max_test_per_class=None):
    train_dataset = FER2013Dataset(train_img_dir, train_csv, transform=train_transform, max_per_class=max_train_per_class)
    test_dataset = FER2013Dataset(test_img_dir, test_csv, transform=test_transform, max_per_class=max_test_per_class)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader, train_dataset.idx_to_class 