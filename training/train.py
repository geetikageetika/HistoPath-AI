import torch
import torch.nn as nn
from resnet_histo import ResNetHistoClassifier

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ResNetHistoClassifier().to(device)
    
    # 8 random histopathology tiles: batch=4, channels=3, size=224x224
    X = torch.randn(8, 3, 224, 224).to(device)
    y = torch.randint(0, 2, (8,)).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    
    model.train()
    optimizer.zero_grad()
    out = model(X)
    loss = criterion(out, y)
    loss.backward()
    optimizer.step()
    print(f"HistoPath model training loss: {loss.item():.4f}")

if __name__ == "__main__":
    train()