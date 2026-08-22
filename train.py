import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np

from core.deep_model import MesoInception4

class DeepfakeFolderDataset(Dataset):
    """
    PyTorch Dataset wrapper for directory structured as:
    dataset_dir/
       real/
          img1.jpg, img2.jpg...
       fake/
          img3.jpg, img4.jpg...
    """
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.samples = []

        real_dir = os.path.join(data_dir, 'real')
        fake_dir = os.path.join(data_dir, 'fake')

        if os.path.exists(real_dir):
            for fname in os.listdir(real_dir):
                if fname.lower().endswith(('png', 'jpg', 'jpeg', 'webp')):
                    self.samples.append((os.path.join(real_dir, fname), 0)) # Class 0: Real

        if os.path.exists(fake_dir):
            for fname in os.listdir(fake_dir):
                if fname.lower().endswith(('png', 'jpg', 'jpeg', 'webp')):
                    self.samples.append((os.path.join(fake_dir, fname), 1)) # Class 1: Fake

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')

        if self.transform:
            img = self.transform(img)

        return img, label


def create_synthetic_calibration_dataset(target_dir):
    """
    Generates calibration image samples if user does not have an existing dataset.
    """
    print("[*] Generating synthetic calibration samples for model initialization...")
    real_dir = os.path.join(target_dir, 'real')
    fake_dir = os.path.join(target_dir, 'fake')
    os.makedirs(real_dir, exist_ok=True)
    os.makedirs(fake_dir, exist_ok=True)

    # Generate synthetic noise and gradient pattern images for calibration
    np.random.seed(42)
    for i in range(20):
        # Smooth natural-like gradient
        real_arr = np.uint8(np.sin(np.linspace(0, 5, 256 * 256 * 3)).reshape(256, 256, 3) * 127 + 128)
        Image.fromarray(real_arr).save(os.path.join(real_dir, f'calib_real_{i}.jpg'))

        # High frequency noise grid
        fake_arr = np.uint8(np.random.randint(0, 255, (256, 256, 3)))
        Image.fromarray(fake_arr).save(os.path.join(fake_dir, f'calib_fake_{i}.jpg'))


def train(data_dir, output_weights="models/deepfake_mesonet.pth", epochs=5, batch_size=8, lr=1e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Training PyTorch MesoInception4 Model on device: {device}")

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = DeepfakeFolderDataset(data_dir, transform=transform)
    if len(dataset) == 0:
        print("[!] No images found in dataset directory. Generating calibration dataset...")
        create_synthetic_calibration_dataset(data_dir)
        dataset = DeepfakeFolderDataset(data_dir, transform=transform)

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = MesoInception4(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    os.makedirs(os.path.dirname(output_weights), exist_ok=True)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_loss = running_loss / total
        epoch_acc = 100.0 * correct / total
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.2f}%")

    torch.save(model.state_dict(), output_weights)
    print(f"[+] Model weights saved successfully to: {output_weights}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train MesoInception4 PyTorch Model for Deepfake Detection")
    parser.add_argument('--dataset', type=str, default='dataset', help="Path to dataset directory containing real/ and fake/ subfolders")
    parser.add_argument('--weights', type=str, default='models/deepfake_mesonet.pth', help="Path to save trained PyTorch weights")
    parser.add_argument('--epochs', type=int, default=5, help="Number of training epochs")
    parser.add_argument('--batch-size', type=int, default=8, help="Batch size for training")
    parser.add_argument('--lr', type=float, default=1e-4, help="Learning rate")

    args = parser.parse_args()
    train(args.dataset, args.weights, args.epochs, args.batch_size, args.lr)
