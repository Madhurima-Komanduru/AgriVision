import torch
import torch.nn as nn
from torchvision import models

class AgriVisionNet(nn.Module):
    def __init__(self, num_phases=4):
        super().__init__()

        self.backbone = models.resnet50(pretrained=True)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        # Phase classification
        self.phase_head = nn.Linear(in_features, num_phases)

        # Health classification
        self.health_head = nn.Linear(in_features, 1)

    def forward(self, x):
        features = self.backbone(x)
        phase_logits = self.phase_head(features)
        health_logits = self.health_head(features)

        return phase_logits, health_logits
