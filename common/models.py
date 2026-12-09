"""Network definitions used from Lab 3 onwards."""
import torch.nn as nn


class MLPModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.net = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.net(self.flatten(x))


class CNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.flatten = nn.Flatten()
        self.classifier = nn.Linear(32 * 7 * 7, 10)

    def forward(self, x):
        return self.classifier(self.flatten(self.features(x)))


class AttentionModel(nn.Module):
    """16 patches of 7x7, two Transformer encoder layers, mean pooling (no positional encoding, as in the manual)."""

    def __init__(self):
        super().__init__()
        self.patch_linear = nn.Linear(49, 64)
        layer = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        b = x.shape[0]
        x = x.unfold(2, 7, 7).unfold(3, 7, 7).permute(0, 2, 3, 1, 4, 5).reshape(b, 16, 49)
        return self.fc(self.transformer(self.patch_linear(x)).mean(dim=1))


class FlexCNN(nn.Module):
    """Two conv layers + one hidden dense layer. Widths are free, so filters can really be removed."""

    def __init__(self, c1=32, c2=64, hidden=320):
        super().__init__()
        self.widths = (c1, c2, hidden)
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(c2 * 49, hidden)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        return self.fc2(self.relu3(self.fc1(self.flatten(x))))

    def macs(self):
        c1, c2, h = self.widths
        return 9 * c1 * 784 + 9 * c1 * c2 * 196 + c2 * 49 * h + h * 10


MODELS = {"mlp": MLPModel, "cnn": CNNModel, "attention": AttentionModel}
