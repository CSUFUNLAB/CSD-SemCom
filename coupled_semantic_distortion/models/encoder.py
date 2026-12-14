import torch
from torch import nn
from torch.nn import functional as F


class SemanticEncoder(nn.Module):
    def __init__(
        self,
        semantic_dim: int = 64,
        hidden_dim: int = 128,
        variational: bool = True,
        backbone: str = "small_cnn",
        pretrained: bool = False,
    ):
        super().__init__()
        self.variational = variational
        self.backbone = backbone
        if backbone == "small_cnn":
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 96, kernel_size=3, padding=1),
                nn.BatchNorm2d(96),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
            )
            feature_dim = 96
        elif backbone == "resnet18":
            from torchvision.models import ResNet18_Weights, resnet18

            weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            network = resnet18(weights=weights)
            feature_dim = network.fc.in_features
            network.fc = nn.Identity()
            self.features = network
        else:
            raise ValueError(f"Unknown semantic encoder backbone: {backbone}")
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.mu = nn.Linear(hidden_dim, semantic_dim)
        self.logvar = nn.Linear(hidden_dim, semantic_dim) if variational else None

    def forward(
        self,
        x: torch.Tensor,
        sample: bool = True,
        latent_standard_noise: torch.Tensor | None = None,
    ):
        h = self.fc(self.features(x))
        mu = self.mu(h)
        if not self.variational:
            return mu, mu, None
        logvar = self.logvar(h).clamp(min=-8.0, max=8.0)
        if sample and (self.training or latent_standard_noise is not None):
            if latent_standard_noise is None:
                eps = torch.randn_like(mu)
            else:
                if latent_standard_noise.shape != mu.shape:
                    raise ValueError(
                        "latent_standard_noise must match latent shape: "
                        f"noise={tuple(latent_standard_noise.shape)}, latent={tuple(mu.shape)}"
                    )
                eps = latent_standard_noise.to(device=mu.device, dtype=mu.dtype)
            z = mu + eps * torch.exp(0.5 * logvar)
        else:
            z = mu
        return z, mu, logvar
