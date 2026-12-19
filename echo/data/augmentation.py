"""Data augmentation transforms for sign-language landmark sequences.

All transforms operate on ``torch.Tensor`` of shape ``(seq_len, features)``
where *features* is the flattened landmark vector (default 189).
"""

from __future__ import annotations

import math
import random
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------- #
#  Temporal augmentations
# ---------------------------------------------------------------------- #
class TemporalAugmentation:
    """Random temporal perturbations: speed change, frame dropping, time warping.

    Parameters
    ----------
    speed_range : tuple[float, float]
        Min / max speed multiplier (default 0.8–1.2).
    drop_prob : float
        Probability of dropping each frame (default 0.05).
    warp_sigma : float
        Strength of smooth time-warp distortion (default 0.1).
    p : float
        Probability of applying this augmentation at all.
    """

    def __init__(
        self,
        speed_range: tuple[float, float] = (0.8, 1.2),
        drop_prob: float = 0.05,
        warp_sigma: float = 0.1,
        p: float = 0.5,
    ):
        self.speed_range = speed_range
        self.drop_prob = drop_prob
        self.warp_sigma = warp_sigma
        self.p = p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x
        seq_len, feat = x.shape

        # --- Random speed perturbation ---
        speed = random.uniform(*self.speed_range)
        new_len = max(1, int(seq_len / speed))
        x_interp = (
            F.interpolate(
                x.unsqueeze(0).permute(0, 2, 1),  # (1, feat, T)
                size=new_len,
                mode="linear",
                align_corners=False,
            )
            .permute(0, 2, 1)
            .squeeze(0)
        )  # (new_len, feat)

        # --- Random frame dropping ---
        keep_mask = torch.rand(x_interp.size(0)) > self.drop_prob
        if keep_mask.any():
            x_interp = x_interp[keep_mask]

        # --- Time warping (smooth temporal distortion) ---
        if self.warp_sigma > 0 and x_interp.size(0) > 2:
            T = x_interp.size(0)
            warp = torch.cumsum(
                torch.randn(T) * self.warp_sigma + 1.0, dim=0
            )
            warp = warp - warp[0]
            warp = warp / warp[-1] * (T - 1)
            warp = warp.clamp(0, T - 1)
            indices = warp.long().clamp(0, T - 2)
            fracs = (warp - indices.float()).unsqueeze(-1)
            x_interp = x_interp[indices] * (1 - fracs) + x_interp[indices + 1] * fracs

        # --- Pad / truncate back to original seq_len ---
        x_interp = self._resize(x_interp, seq_len, feat)
        return x_interp

    @staticmethod
    def _resize(x: torch.Tensor, target_len: int, feat: int) -> torch.Tensor:
        cur = x.size(0)
        if cur == target_len:
            return x
        x_out = (
            F.interpolate(
                x.unsqueeze(0).permute(0, 2, 1),
                size=target_len,
                mode="linear",
                align_corners=False,
            )
            .permute(0, 2, 1)
            .squeeze(0)
        )
        return x_out


# ---------------------------------------------------------------------- #
#  Spatial augmentations
# ---------------------------------------------------------------------- #
class SpatialAugmentation:
    """Random spatial transforms: rotation, scaling, translation, mirroring.

    Landmarks are assumed to be stored as consecutive (x, y, z) triples in the
    feature vector.  Operations are applied to the x/y coordinates.

    Parameters
    ----------
    rotation_range : tuple[float, float]
        Min / max rotation in degrees (default -15 to 15).
    scale_range : tuple[float, float]
        Min / max uniform scale factor (default 0.9–1.1).
    translate_range : float
        Max translation offset for x and y (default 0.05).
    mirror_prob : float
        Probability of left-right hand swap (default 0.3).
    p : float
        Overall probability of applying spatial augmentation.
    """

    # Landmark layout: 21 left-hand + 21 right-hand + 11 pose + 10 face = 63 landmarks
    # Each has (x, y, z) → 63*3 = 189 features.
    LEFT_HAND_START = 0
    LEFT_HAND_END = 21  # landmarks 0-20
    RIGHT_HAND_START = 21
    RIGHT_HAND_END = 42  # landmarks 21-41
    NUM_LANDMARKS = 63

    def __init__(
        self,
        rotation_range: tuple[float, float] = (-15.0, 15.0),
        scale_range: tuple[float, float] = (0.9, 1.1),
        translate_range: float = 0.05,
        mirror_prob: float = 0.3,
        p: float = 0.5,
    ):
        self.rotation_range = rotation_range
        self.scale_range = scale_range
        self.translate_range = translate_range
        self.mirror_prob = mirror_prob
        self.p = p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x

        seq_len, feat = x.shape
        num_lm = feat // 3
        x = x.clone().view(seq_len, num_lm, 3)  # (T, L, 3)

        # --- Random rotation (around z-axis) ---
        angle = math.radians(random.uniform(*self.rotation_range))
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        rot_x = x[:, :, 0] * cos_a - x[:, :, 1] * sin_a
        rot_y = x[:, :, 0] * sin_a + x[:, :, 1] * cos_a
        x[:, :, 0] = rot_x
        x[:, :, 1] = rot_y

        # --- Random scaling ---
        scale = random.uniform(*self.scale_range)
        x[:, :, :2] *= scale

        # --- Random translation ---
        tx = random.uniform(-self.translate_range, self.translate_range)
        ty = random.uniform(-self.translate_range, self.translate_range)
        x[:, :, 0] += tx
        x[:, :, 1] += ty

        # --- Mirror (left-right hand swap) ---
        if random.random() < self.mirror_prob:
            x[:, :, 0] = -x[:, :, 0]  # flip x-coordinates
            # Swap left and right hand landmarks
            left = x[:, self.LEFT_HAND_START : self.LEFT_HAND_END, :].clone()
            right = x[:, self.RIGHT_HAND_START : self.RIGHT_HAND_END, :].clone()
            x[:, self.LEFT_HAND_START : self.LEFT_HAND_END, :] = right
            x[:, self.RIGHT_HAND_START : self.RIGHT_HAND_END, :] = left

        return x.view(seq_len, feat)


# ---------------------------------------------------------------------- #
#  Noise augmentations
# ---------------------------------------------------------------------- #
class NoiseAugmentation:
    """Add Gaussian noise and landmark jitter.

    Parameters
    ----------
    noise_std : float
        Standard deviation of additive Gaussian noise (default 0.01).
    jitter_std : float
        Per-landmark positional jitter (default 0.005).
    p : float
        Probability of applying noise augmentation.
    """

    def __init__(
        self,
        noise_std: float = 0.01,
        jitter_std: float = 0.005,
        p: float = 0.5,
    ):
        self.noise_std = noise_std
        self.jitter_std = jitter_std
        self.p = p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x

        x = x.clone()

        # Gaussian noise
        if self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std

        # Per-landmark jitter (applied per-landmark rather than per-feature)
        if self.jitter_std > 0:
            seq_len, feat = x.shape
            num_lm = feat // 3
            jitter = torch.randn(seq_len, num_lm, 1) * self.jitter_std
            jitter = jitter.expand(-1, -1, 3).reshape(seq_len, num_lm * 3)
            # Handle case where feat is not divisible by 3
            x[:, : num_lm * 3] += jitter

        return x


# ---------------------------------------------------------------------- #
#  Compose
# ---------------------------------------------------------------------- #
class ComposeAugmentation:
    """Chain multiple augmentations, each applied with its own probability.

    Parameters
    ----------
    transforms : list of callables
        Each transform should accept and return a ``(seq_len, features)`` tensor.
        Individual probability control is handled inside each transform.
    """

    def __init__(self, transforms: Sequence):
        self.transforms = list(transforms)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        for t in self.transforms:
            x = t(x)
        return x

    def __repr__(self) -> str:
        lines = [f"  {t}" for t in self.transforms]
        return "ComposeAugmentation([\n" + "\n".join(lines) + "\n])"
