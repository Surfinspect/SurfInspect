"""Convolutional autoencoder and reconstruction helper (PLAN.md 2.1/2.2).

The bottleneck is a spatial feature map with ``latent_dim`` channels at
``H/16 x W/16`` (16x16 for 256px tiles). ``encode`` returns its flattened
vector; the config's ``latent_dim`` therefore sizes the bottleneck channels.
The decoder ends in ``Sigmoid`` because inputs are normalized to ``[0, 1]``.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvAutoencoder(nn.Module):
    """Symmetric stride-2 conv / ConvTranspose autoencoder for grayscale tiles."""

    def __init__(self, in_channels: int = 1, base_channels: int = 32, latent_dim: int = 256):
        super().__init__()
        if in_channels <= 0 or base_channels <= 0 or latent_dim <= 0:
            raise ValueError("in_channels, base_channels and latent_dim must be positive")

        c1 = int(base_channels)
        c2 = c1 * 2
        c3 = c1 * 4
        c4 = int(latent_dim)

        self.in_channels = in_channels
        self.base_channels = c1
        self.latent_dim = c4

        self.encoder = nn.Sequential(
            self._down_block(in_channels, c1),
            self._down_block(c1, c2),
            self._down_block(c2, c3),
            self._down_block(c3, c4),
        )
        self.decoder = nn.Sequential(
            self._up_block(c4, c3),
            self._up_block(c3, c2),
            self._up_block(c2, c1),
            self._up_block(c1, in_channels, activate=False),
            nn.Sigmoid(),
        )

    @staticmethod
    def _down_block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    @staticmethod
    def _up_block(
        in_channels: int, out_channels: int, *, activate: bool = True
    ) -> nn.Sequential:
        layers: list[nn.Module] = [
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            )
        ]
        if activate:
            layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return the flattened latent vector ``[B, latent_dim * H/16 * W/16]``."""
        return self.encoder(x).flatten(1)


def reconstruct(
    model: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(x_hat, error_map)`` with per-pixel squared error ``[B,1,H,W]``."""
    x_hat = model(x)
    error = (x_hat - x) ** 2
    if error.dim() == 4 and error.shape[1] > 1:
        error = error.mean(dim=1, keepdim=True)
    return x_hat, error


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
