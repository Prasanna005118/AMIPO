
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None


# ---------------------------------------------------------------------
# Gradient reversal
# ---------------------------------------------------------------------

if torch is not None:

    class _GradientReverse(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, strength):
            ctx.strength = float(strength)
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad):
            return -ctx.strength * grad, None

else:

    class _GradientReverse:
        @staticmethod
        def apply(*args, **kwargs):
            raise ImportError("PyTorch is required for adversarial protectors.")


# ---------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------

def _require_torch():
    if torch is None:
        raise ImportError("PyTorch is required for adversarial protectors.")


def _encode_labels(values):
    values = np.asarray(values).astype(str).reshape(-1)

    if len(values) == 0:
        raise ValueError("Labels cannot be empty.")

    classes, encoded = np.unique(values, return_inverse=True)

    if len(classes) < 2:
        raise ValueError(
            "Adversarial training requires at least two classes."
        )

    return encoded.astype(np.int64), classes


def _validate_labels(features, utility_labels, identity_labels):
    uy, utility_classes = _encode_labels(utility_labels)
    iy, identity_classes = _encode_labels(identity_labels)

    n = len(features)

    if len(uy) != n or len(iy) != n:
        raise ValueError(
            "Feature and label lengths differ: "
            f"features={n}, utility={len(uy)}, identity={len(iy)}"
        )

    return uy, utility_classes, iy, identity_classes


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

@dataclass
class AdversarialConfig:
    input_dim: int
    representation_dim: int = 32
    hidden_dim: int = 128
    lambda_identity: float = 1.0
    epochs: int = 30
    batch_size: int = 256
    learning_rate: float = 1e-3
    seed: int = 42
    device: str = "cpu"


# ---------------------------------------------------------------------
# Single-vector multiclass adversarial encoder
# Used by the cross-platform protector.
# ---------------------------------------------------------------------

class MulticlassAdversarialEncoder:
    """
    Encoder with:
      - Utility classification head.
      - Multiclass identity adversary.
      - Gradient reversal for identity suppression.

    fit(X, utility_labels, identity_labels)
    transform(X)
    """

    def __init__(self, config: AdversarialConfig):
        _require_torch()

        if config.input_dim < 1:
            raise ValueError("input_dim must be positive.")

        if config.representation_dim < 1 or config.hidden_dim < 2:
            raise ValueError("Invalid network dimensions.")

        if config.epochs < 1 or config.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive.")

        self.config = config

        torch.manual_seed(config.seed)

        self.device = torch.device(config.device)

        h = config.hidden_dim
        r = config.representation_dim

        self.encoder = nn.Sequential(
            nn.Linear(config.input_dim, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Linear(h, r),
            nn.LayerNorm(r),
        ).to(self.device)

        self.fitted = False

    def fit(self, X, utility_labels, identity_labels):
        X = np.asarray(X, dtype=np.float32)

        if X.ndim != 2 or X.shape[1] != self.config.input_dim:
            raise ValueError(
                f"Expected X shape (n, {self.config.input_dim}); "
                f"got {X.shape}"
            )

        if not np.isfinite(X).all():
            raise ValueError("Input contains NaN or infinity.")

        uy, self.utility_classes_, iy, self.identity_classes_ = (
            _validate_labels(X, utility_labels, identity_labels)
        )

        self.utility_head = nn.Linear(
            self.config.representation_dim,
            len(self.utility_classes_)
        ).to(self.device)

        self.identity_head = nn.Sequential(
            nn.Linear(
                self.config.representation_dim,
                self.config.hidden_dim // 2
            ),
            nn.GELU(),
            nn.Linear(
                self.config.hidden_dim // 2,
                len(self.identity_classes_)
            )
        ).to(self.device)

        xt = torch.as_tensor(
            X,
            dtype=torch.float32,
            device=self.device
        )

        ut = torch.as_tensor(
            uy,
            dtype=torch.long,
            device=self.device
        )

        it = torch.as_tensor(
            iy,
            dtype=torch.long,
            device=self.device
        )

        params = (
            list(self.encoder.parameters())
            + list(self.utility_head.parameters())
            + list(self.identity_head.parameters())
        )

        optimizer = torch.optim.Adam(
            params,
            lr=self.config.learning_rate
        )

        n = len(X)

        self.encoder.train()
        self.utility_head.train()
        self.identity_head.train()

        for _ in range(self.config.epochs):

            order = torch.randperm(n, device=self.device)

            for indices in order.split(self.config.batch_size):

                xb = xt[indices]
                ub = ut[indices]
                ib = it[indices]

                z = self.encoder(xb)

                utility_logits = self.utility_head(z)

                identity_logits = self.identity_head(
                    _GradientReverse.apply(
                        z,
                        self.config.lambda_identity
                    )
                )

                utility_loss = F.cross_entropy(
                    utility_logits,
                    ub
                )

                identity_loss = F.cross_entropy(
                    identity_logits,
                    ib
                )

                loss = utility_loss + identity_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        self.fitted = True
        return self

    def transform(self, X):
        if not self.fitted:
            raise RuntimeError("Call fit before transform.")

        X = np.asarray(X, dtype=np.float32)

        if X.ndim != 2 or X.shape[1] != self.config.input_dim:
            raise ValueError(
                f"Expected X shape (n, {self.config.input_dim}); "
                f"got {X.shape}"
            )

        if not np.isfinite(X).all():
            raise ValueError("Input contains NaN or infinity.")

        self.encoder.eval()

        with torch.no_grad():
            xt = torch.as_tensor(
                X,
                dtype=torch.float32,
                device=self.device
            )

            z = self.encoder(xt)

        return z.cpu().numpy()


# ---------------------------------------------------------------------
# Multimodal adversarial encoder
# Used by the multimodal protector.
# ---------------------------------------------------------------------

class MultimodalAdversarialEncoder:
    """
    Separate modality encoders with mask-aware fusion.

    Each modality:
        Input -> Linear -> LayerNorm -> GELU -> Linear -> LayerNorm

    Fusion:
        Concatenated modality representations and availability masks
        -> Linear -> LayerNorm -> GELU -> Linear -> LayerNorm

    Training objectives:
        1. Preserve utility information.
        2. Suppress identity information using gradient reversal.

    fit(modalities, masks, utility_labels, identity_labels)
    transform(modalities, masks)
    """

    def __init__(
        self,
        modality_dims: Mapping[str, int],
        config: AdversarialConfig
    ):
        _require_torch()

        if not modality_dims:
            raise ValueError("No modalities configured.")

        if config.representation_dim < 1 or config.hidden_dim < 2:
            raise ValueError("Invalid network dimensions.")

        if config.epochs < 1 or config.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive.")

        for name, dim in modality_dims.items():
            if int(dim) < 1:
                raise ValueError(
                    f"Invalid dimension for modality {name}: {dim}"
                )

        self.names = list(modality_dims)
        self.modality_dims = {
            name: int(dim)
            for name, dim in modality_dims.items()
        }

        self.config = config

        torch.manual_seed(config.seed)

        self.device = torch.device(config.device)

        h = config.hidden_dim
        r = config.representation_dim

        # Independent encoder for every modality.
        self.encoders = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(dim, h),
                nn.LayerNorm(h),
                nn.GELU(),
                nn.Linear(h, r),
                nn.LayerNorm(r),
            )
            for name, dim in self.modality_dims.items()
        }).to(self.device)

        # Every modality contributes:
        #   - r-dimensional encoded representation
        #   - one availability mask
        fusion_input_dim = (r + 1) * len(self.names)

        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Linear(h, r),
            nn.LayerNorm(r),
        ).to(self.device)

        self.fitted = False

    def _validate_modalities(self, modalities, masks):
        if not isinstance(modalities, Mapping):
            raise TypeError("modalities must be a mapping.")

        if not isinstance(masks, Mapping):
            raise TypeError("masks must be a mapping.")

        n = None

        for name in self.names:

            if name not in modalities:
                raise ValueError(
                    f"Missing modality: {name}"
                )

            if name not in masks:
                raise ValueError(
                    f"Missing availability mask: {name}"
                )

            values = np.asarray(
                modalities[name],
                dtype=np.float32
            )

            mask_values = np.asarray(
                masks[name],
                dtype=np.float32
            ).reshape(-1)

            expected_dim = self.modality_dims[name]

            if values.ndim != 2:
                raise ValueError(
                    f"{name}: expected 2D input, got {values.shape}"
                )

            if values.shape[1] != expected_dim:
                raise ValueError(
                    f"{name}: expected {expected_dim} features, "
                    f"got {values.shape[1]}"
                )

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Non-finite values in modality {name}"
                )

            if not np.isfinite(mask_values).all():
                raise ValueError(
                    f"Non-finite availability mask in {name}"
                )

            if not np.isin(mask_values, [0, 1]).all():
                raise ValueError(
                    f"Availability mask for {name} must contain "
                    "only 0 and 1."
                )

            if len(values) != len(mask_values):
                raise ValueError(
                    f"Length mismatch between {name} and its mask."
                )

            if n is None:
                n = len(values)
            elif len(values) != n:
                raise ValueError(
                    "All modality arrays must have the same row count."
                )

        if n is None or n == 0:
            raise ValueError("No multimodal samples provided.")

        return n

    def _encode(self, modalities, masks):
        pieces = []

        for name in self.names:

            x = torch.as_tensor(
                np.asarray(
                    modalities[name],
                    dtype=np.float32
                ),
                dtype=torch.float32,
                device=self.device
            )

            mask = torch.as_tensor(
                np.asarray(
                    masks[name],
                    dtype=np.float32
                ).reshape(-1, 1),
                dtype=torch.float32,
                device=self.device
            )

            z = self.encoders[name](x)

            # Remove unavailable modality representations.
            z = z * mask

            pieces.extend([z, mask])

        fused = torch.cat(pieces, dim=1)

        return self.fusion(fused)

    def fit(
        self,
        modalities,
        masks,
        utility_labels,
        identity_labels
    ):
        n = self._validate_modalities(modalities, masks)

        # Encode labels.
        uy, self.utility_classes_ = _encode_labels(
            utility_labels
        )

        iy, self.identity_classes_ = _encode_labels(
            identity_labels
        )

        if len(uy) != n or len(iy) != n:
            raise ValueError(
                "Feature and label lengths differ."
            )

        self.utility_head = nn.Linear(
            self.config.representation_dim,
            len(self.utility_classes_)
        ).to(self.device)

        self.identity_head = nn.Sequential(
            nn.Linear(
                self.config.representation_dim,
                self.config.hidden_dim // 2
            ),
            nn.GELU(),
            nn.Linear(
                self.config.hidden_dim // 2,
                len(self.identity_classes_)
            )
        ).to(self.device)

        uy_t = torch.as_tensor(
            uy,
            dtype=torch.long,
            device=self.device
        )

        iy_t = torch.as_tensor(
            iy,
            dtype=torch.long,
            device=self.device
        )

        params = (
            list(self.encoders.parameters())
            + list(self.fusion.parameters())
            + list(self.utility_head.parameters())
            + list(self.identity_head.parameters())
        )

        optimizer = torch.optim.Adam(
            params,
            lr=self.config.learning_rate
        )

        for _ in range(self.config.epochs):

            order = torch.randperm(
                n,
                device=self.device
            )

            for indices in order.split(self.config.batch_size):

                batch_indices = indices.cpu().numpy()

                batch_modalities = {
                    name: np.asarray(
                        modalities[name],
                        dtype=np.float32
                    )[batch_indices]
                    for name in self.names
                }

                batch_masks = {
                    name: np.asarray(
                        masks[name],
                        dtype=np.float32
                    )[batch_indices]
                    for name in self.names
                }

                z = self._encode(
                    batch_modalities,
                    batch_masks
                )

                utility_logits = self.utility_head(z)

                identity_logits = self.identity_head(
                    _GradientReverse.apply(
                        z,
                        self.config.lambda_identity
                    )
                )

                utility_loss = F.cross_entropy(
                    utility_logits,
                    uy_t[indices]
                )

                identity_loss = F.cross_entropy(
                    identity_logits,
                    iy_t[indices]
                )

                loss = utility_loss + identity_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        self.fitted = True
        return self

    def transform(self, modalities, masks):
        if not self.fitted:
            raise RuntimeError(
                "Call fit before transform."
            )

        self._validate_modalities(modalities, masks)

        self.encoders.eval()
        self.fusion.eval()

        with torch.no_grad():
            z = self._encode(
                modalities,
                masks
            )

        return z.cpu().numpy()
