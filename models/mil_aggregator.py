import torch
import torch.nn as nn

class AttentionMIL(nn.Module):
    """
    Multiple Instance Learning (MIL) model.
    Aggregates slide-level pathology diagnostics from multiple 256x256 tissue patch tiles.
    """
    def __init__(self, feature_dim=2048, hidden_dim=256, num_classes=2):
        super(AttentionMIL, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        # Shape of x: [Num_Tiles, Feature_Dim]
        weights = torch.softmax(self.attention(x), dim=0) # Attention weights over tiles
        slide_feature = torch.sum(x * weights, dim=0, keepdim=True) # Weight summation
        return self.classifier(slide_feature), weights