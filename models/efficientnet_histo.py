import torch
import torch.nn as nn
from torchvision.models import efficientnet_b3

class EfficientNetHistoClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super(EfficientNetHistoClassifier, self).__init__()
        self.model = efficientnet_b3(pretrained=True)
        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)