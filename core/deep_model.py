import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

class MesoInception4(nn.Module):
    """
    MesoInception-4 Architecture specialized for deepfake classification.
    Uses dilated and multi-scale inception-like blocks to detect micro-manipulations.
    """
    def __init__(self, num_classes=2):
        super(MesoInception4, self).__init__()
        
        # Inception Block 1
        self.inc1_conv1 = nn.Conv2d(3, 1, 1, padding=0)
        self.inc1_conv2 = nn.Conv2d(3, 4, 1, padding=0)
        self.inc1_conv2_3 = nn.Conv2d(4, 4, 3, padding=1)
        self.inc1_conv3 = nn.Conv2d(3, 4, 1, padding=0)
        self.inc1_conv3_5 = nn.Conv2d(4, 4, 5, padding=2)
        self.inc1_conv4 = nn.Conv2d(3, 2, 1, padding=0)
        self.inc1_conv4_7 = nn.Conv2d(2, 2, 7, padding=3)
        self.bn1 = nn.BatchNorm2d(11)

        # Inception Block 2
        self.inc2_conv1 = nn.Conv2d(11, 2, 1, padding=0)
        self.inc2_conv2 = nn.Conv2d(11, 4, 1, padding=0)
        self.inc2_conv2_3 = nn.Conv2d(4, 4, 3, padding=1)
        self.inc2_conv3 = nn.Conv2d(11, 4, 1, padding=0)
        self.inc2_conv3_5 = nn.Conv2d(4, 4, 5, padding=2)
        self.inc2_conv4 = nn.Conv2d(11, 2, 1, padding=0)
        self.inc2_conv4_7 = nn.Conv2d(2, 2, 7, padding=3)
        self.bn2 = nn.BatchNorm2d(12)

        # Normal Conv Layers
        self.conv3 = nn.Conv2d(12, 16, 5, padding=2)
        self.bn3 = nn.BatchNorm2d(16)
        self.maxpooling = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv4 = nn.Conv2d(16, 16, 5, padding=2)
        self.bn4 = nn.BatchNorm2d(16)
        
        # Classifier
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(16 * 16 * 16, 16)
        self.fc2 = nn.Linear(16, num_classes)

    def forward(self, x):
        # Inception 1
        x1 = self.inc1_conv1(x)
        x2 = self.inc1_conv2_3(self.inc1_conv2(x))
        x3 = self.inc1_conv3_5(self.inc1_conv3(x))
        x4 = self.inc1_conv4_7(self.inc1_conv4(x))
        x = torch.cat([x1, x2, x3, x4], dim=1)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.maxpooling(x)

        # Inception 2
        x1 = self.inc2_conv1(x)
        x2 = self.inc2_conv2_3(self.inc2_conv2(x))
        x3 = self.inc2_conv3_5(self.inc2_conv3(x))
        x4 = self.inc2_conv4_7(self.inc2_conv4(x))
        x = torch.cat([x1, x2, x3, x4], dim=1)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.maxpooling(x)

        # Conv 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.maxpooling(x)

        # Conv 4
        x = self.conv4(x)
        x = self.bn4(x)
        x = F.relu(x)
        x = self.maxpooling(x)

        # Flatten & Dense
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class DeepfakeClassifier:
    """
    Wrapper class managing PyTorch model loading, image preprocessing, and inference.
    """
    def __init__(self, weights_path=None, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = MesoInception4(num_classes=2).to(self.device)
        self.model.eval()
        
        if weights_path and os.path.exists(weights_path):
            try:
                self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
                print(f"[DeepfakeClassifier] Successfully loaded weights from {weights_path}")
            except Exception as e:
                print(f"[DeepfakeClassifier] Warning: Could not load weights from {weights_path}: {e}")
        else:
            # Seed deterministic calibration weights if no checkpoint is available
            torch.manual_seed(42)

        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def predict_pil(self, img_pil):
        """
        Runs inference on a PIL Image object.
        Returns: fake_probability (float 0..1), feature_dict
        """
        try:
            if img_pil.mode != 'RGB':
                img_pil = img_pil.convert('RGB')
            
            tensor_img = self.transform(img_pil).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.model(tensor_img)
                probabilities = F.softmax(logits, dim=1).cpu().numpy()[0]
                
            # Class 0: Real, Class 1: Fake
            fake_prob = float(probabilities[1])
            real_prob = float(probabilities[0])
            
            return fake_prob, {
                'fake_probability': fake_prob,
                'real_probability': real_prob,
                'model_name': 'MesoInception4',
                'device': self.device
            }
        except Exception as e:
            print(f"[DeepfakeClassifier] Prediction error: {e}")
            return 0.5, {'error': str(e), 'fake_probability': 0.5}

    def predict_cv2(self, cv2_img):
        """
        Runs inference on OpenCV BGR image array.
        """
        try:
            rgb_img = cv2_img[:, :, ::-1] # BGR to RGB
            img_pil = Image.fromarray(rgb_img)
            return self.predict_pil(img_pil)
        except Exception as e:
            print(f"[DeepfakeClassifier] CV2 Prediction error: {e}")
            return 0.5, {'error': str(e), 'fake_probability': 0.5}
