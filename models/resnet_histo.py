import torch
import torch.nn as nn
from torchvision.models import resnet50

class ResNetHistoClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super(ResNetHistoClassifier, self).__init__()
        self.model = resnet50(pretrained=True)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes) # Binary: Benign vs Malignant

    def forward(self, x):
        return self.model(x)