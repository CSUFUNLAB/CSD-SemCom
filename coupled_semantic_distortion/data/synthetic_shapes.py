from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class SyntheticShapesConfig:
    split: str
    size: int
    image_size: int = 28
    num_classes: int = 4
    num_styles: Optional[int] = None
    spurious_prob: float = 0.9
    noise_std: float = 0.05
    seed: int = 0
    difficulty: str = "easy"
    render_mode: str = "full"
    shape_alpha: float = 0.45
    occlusion_prob: float = 0.70
    style_policy: str = "random_nonmatching"
    style_shift: int = 1
    cf_style_policy: str = "random"
    cf_style_shift: int = 1
    paired_render_noise: bool = False
    style_strength: float = 1.0
    texture_strength: float = 1.0
    background_noise_std: float = 0.015
    shape_value_min: float = 0.32
    shape_value_max: float = 0.48


class SyntheticShapesDataset(Dataset):
    """SCM-style synthetic benchmark.

    Causal content C is a shape class and determines label Y.
    Spurious style S controls color/background and is correlated with Y.
    Each sample includes a counterfactual image x_cf with the same content
    but a different style.
    """

    def __init__(self, cfg: SyntheticShapesConfig):
        self.cfg = cfg
        palette = np.array(
            [
                [0.90, 0.15, 0.15],
                [0.15, 0.35, 0.95],
                [0.10, 0.75, 0.25],
                [0.85, 0.70, 0.10],
                [0.70, 0.20, 0.80],
                [0.10, 0.75, 0.75],
            ],
            dtype=np.float32,
        )
        self.num_styles = int(cfg.num_styles or len(palette))
        if self.num_styles < 2:
            raise ValueError("SyntheticShapes requires at least two styles.")
        if self.num_styles > len(palette):
            raise ValueError(f"num_styles={self.num_styles} exceeds palette size={len(palette)}.")
        self.palette = palette[: self.num_styles]

    def __len__(self) -> int:
        return self.cfg.size

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rng = np.random.RandomState(self.cfg.seed + idx * 9973)
        y = int(rng.randint(0, self.cfg.num_classes))
        style = self._sample_style(rng, y)
        cf_style = self._counterfactual_style(rng, y, style)
        content = self._content_params(rng) if self._uses_structured_render() else None
        if self.cfg.paired_render_noise:
            render_seed = self.cfg.seed + idx * 9973 + 104729
            x_rng = np.random.RandomState(render_seed)
            x_cf_rng = np.random.RandomState(render_seed)
        else:
            x_rng = rng
            x_cf_rng = rng
        x = self._render(y, style, x_rng, content)
        x_cf = self._render(y, cf_style, x_cf_rng, content)
        cx = float((content or {}).get("cx", self.cfg.image_size / 2.0))
        cy = float((content or {}).get("cy", self.cfg.image_size / 2.0))
        x_side = int(cx >= self.cfg.image_size / 2.0)
        y_side = int(cy >= self.cfg.image_size / 2.0)
        sample_id = int(self.cfg.seed) * 10_000_000 + int(idx)
        return {
            "x": torch.from_numpy(x),
            "x_cf": torch.from_numpy(x_cf),
            "y": torch.tensor(y, dtype=torch.long),
            "style": torch.tensor(style, dtype=torch.long),
            "style_cf": torch.tensor(cf_style, dtype=torch.long),
            "env": torch.tensor(self._env_id(), dtype=torch.long),
            "sample_id": torch.tensor(sample_id, dtype=torch.long),
            "pair_id": torch.tensor(sample_id, dtype=torch.long),
            "content_cx": torch.tensor(cx, dtype=torch.float32),
            "content_cy": torch.tensor(cy, dtype=torch.float32),
            "shape_target": torch.tensor(y, dtype=torch.long),
            "shape_target_cf": torch.tensor(y, dtype=torch.long),
            "x_side_target": torch.tensor(x_side, dtype=torch.long),
            "x_side_target_cf": torch.tensor(x_side, dtype=torch.long),
            "y_side_target": torch.tensor(y_side, dtype=torch.long),
            "y_side_target_cf": torch.tensor(y_side, dtype=torch.long),
            "style_target": torch.tensor(style, dtype=torch.long),
            "style_target_cf": torch.tensor(cf_style, dtype=torch.long),
        }

    def _env_id(self) -> int:
        return {"train": 0, "val": 1, "test": 2}.get(self.cfg.split, 3)

    def _sample_style(self, rng: np.random.RandomState, y: int) -> int:
        policy = self.cfg.style_policy.lower()
        aligned = y % self.num_styles
        shifted = (aligned + int(self.cfg.style_shift)) % self.num_styles
        if policy in {"aligned", "perfect"}:
            return aligned
        if policy in {"uniform", "random_independent", "independent"}:
            return int(rng.randint(0, self.num_styles))
        if rng.rand() < self.cfg.spurious_prob:
            return aligned
        if policy in {"cyclic", "cyclic_shift", "fixed_shift"}:
            return shifted
        if policy in {"uniform_nonmatching", "random_nonmatching", "random"}:
            choices = [i for i in range(self.num_styles) if i != aligned]
            return int(rng.choice(choices))
        raise ValueError(f"Unknown SyntheticShapes style_policy: {self.cfg.style_policy}")

    def _counterfactual_style(self, rng: np.random.RandomState, y: int, style: int) -> int:
        policy = self.cfg.cf_style_policy.lower()
        if policy in {"cyclic", "cyclic_shift", "fixed_shift", "current_shift"}:
            return int((style + int(self.cfg.cf_style_shift)) % self.num_styles)
        if policy in {"label_shift", "absolute_shift"}:
            candidate = int((y + int(self.cfg.cf_style_shift)) % self.num_styles)
            if candidate == style:
                raise ValueError(
                    "label_shift counterfactual must differ from the observed style; "
                    "adjust cf_style_shift for this split."
                )
            return candidate
        if policy in {"uniform", "random_independent", "independent"}:
            return int(rng.randint(0, self.num_styles))
        if policy not in {"random", "random_nonmatching", "uniform_nonmatching"}:
            raise ValueError(f"Unknown SyntheticShapes cf_style_policy: {self.cfg.cf_style_policy}")
        choices = [i for i in range(self.num_styles) if i != style]
        return int(rng.choice(choices))

    def _uses_structured_render(self) -> bool:
        return self.cfg.difficulty.lower() in {"medium", "medium_v2", "medium_v3", "hard"}

    def _content_params(self, rng: np.random.RandomState) -> Dict:
        h = self.cfg.image_size
        occlusions = []
        if rng.rand() < self.cfg.occlusion_prob:
            for _ in range(int(rng.randint(1, 3))):
                occ_h = int(rng.randint(max(2, h // 8), max(3, h // 4)))
                occ_w = int(rng.randint(max(2, h // 8), max(3, h // 4)))
                top = int(rng.randint(0, max(1, h - occ_h)))
                left = int(rng.randint(0, max(1, h - occ_w)))
                occlusions.append((top, left, occ_h, occ_w))
        return {
            "cx": h / 2.0 + rng.uniform(-0.18 * h, 0.18 * h),
            "cy": h / 2.0 + rng.uniform(-0.18 * h, 0.18 * h),
            "length": rng.uniform(0.42 * h, 0.72 * h),
            "thickness": rng.uniform(max(1.0, 0.035 * h), max(1.5, 0.075 * h)),
            "angle_jitter": rng.uniform(-0.18, 0.18),
            "occlusions": occlusions,
            "shape_value": rng.uniform(
                float(self.cfg.shape_value_min), float(self.cfg.shape_value_max)
            ),
        }

    def _shape_mask(self, y: int, content: Dict | None = None) -> np.ndarray:
        if self._uses_structured_render():
            return self._hard_shape_mask(y, content)
        h = w = self.cfg.image_size
        mask = np.zeros((h, w), dtype=np.float32)
        t = max(2, h // 8)
        margin = h // 5
        if y % 4 == 0:
            center = h // 2
            mask[center - t : center + t, margin : w - margin] = 1.0
        elif y % 4 == 1:
            center = w // 2
            mask[margin : h - margin, center - t : center + t] = 1.0
        elif y % 4 == 2:
            for i in range(margin, h - margin):
                j = i
                mask[max(0, i - t) : min(h, i + t + 1), max(0, j - t) : min(w, j + t + 1)] = 1.0
        else:
            for i in range(margin, h - margin):
                j = w - 1 - i
                mask[max(0, i - t) : min(h, i + t + 1), max(0, j - t) : min(w, j + t + 1)] = 1.0
        return mask

    def _hard_shape_mask(self, y: int, content: Dict | None) -> np.ndarray:
        h = w = self.cfg.image_size
        if content is None:
            content = {
                "cx": h / 2.0,
                "cy": h / 2.0,
                "length": 0.55 * h,
                "thickness": max(1.0, 0.05 * h),
                "angle_jitter": 0.0,
                "occlusions": [],
            }
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        x = xx - float(content["cx"])
        y_grid = yy - float(content["cy"])
        base_angles = [0.0, np.pi / 2.0, np.pi / 4.0, -np.pi / 4.0]
        theta = base_angles[y % 4] + float(content.get("angle_jitter", 0.0))
        along = x * np.cos(theta) + y_grid * np.sin(theta)
        across = -x * np.sin(theta) + y_grid * np.cos(theta)
        mask = (
            (np.abs(along) <= float(content["length"]) / 2.0)
            & (np.abs(across) <= float(content["thickness"]))
        ).astype(np.float32)
        for top, left, occ_h, occ_w in content.get("occlusions", []):
            mask[top : top + occ_h, left : left + occ_w] = 0.0
        return mask

    def _style_background(self, style: int, rng: np.random.RandomState) -> np.ndarray:
        h = w = self.cfg.image_size
        color = self.palette[style % len(self.palette)].reshape(3, 1, 1)
        neutral = np.ones((3, h, w), dtype=np.float32) * 0.18
        styled = np.ones((3, h, w), dtype=np.float32) * (0.12 + 0.58 * color)
        strength = float(np.clip(self.cfg.style_strength, 0.0, 1.5))
        bg = neutral * max(0.0, 1.0 - strength) + styled * strength
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        freq = 2.0 + float(style % 3)
        if style % 2 == 0:
            texture = np.sin((xx / max(1, w - 1)) * np.pi * freq)
        else:
            texture = np.sin((yy / max(1, h - 1)) * np.pi * freq)
        texture = texture[None, :, :].astype(np.float32)
        bg = bg + 0.08 * float(self.cfg.texture_strength) * texture
        bg = bg + rng.normal(0.0, float(self.cfg.background_noise_std), bg.shape).astype(np.float32)
        return np.clip(bg, 0.0, 1.0)

    def _neutral_background(self) -> np.ndarray:
        h = w = self.cfg.image_size
        return np.full((3, h, w), 0.18, dtype=np.float32)

    def _render(
        self, y: int, style: int, rng: np.random.RandomState, content: Dict | None = None
    ) -> np.ndarray:
        if self._uses_structured_render():
            return self._render_hard(y, style, rng, content)
        h = w = self.cfg.image_size
        bg = np.full((3, h, w), 0.05, dtype=np.float32)
        color = self.palette[style % len(self.palette)].reshape(3, 1, 1)
        mask = self._shape_mask(y, content)[None, :, :]
        if self.cfg.render_mode == "style_only":
            mask = np.zeros_like(mask)
        elif self.cfg.render_mode == "content_only":
            color = np.full((3, 1, 1), 0.75, dtype=np.float32)
        image = bg * (1.0 - mask) + color * mask
        if self.cfg.noise_std > 0:
            image = image + rng.normal(0.0, self.cfg.noise_std, image.shape).astype(np.float32)
        return np.clip(image, 0.0, 1.0).astype(np.float32)

    def _render_hard(
        self, y: int, style: int, rng: np.random.RandomState, content: Dict | None = None
    ) -> np.ndarray:
        render_mode = self.cfg.render_mode.lower()
        if render_mode == "content_only":
            image = self._neutral_background()
        else:
            image = self._style_background(style, rng)

        if render_mode != "style_only":
            mask = self._shape_mask(y, content)[None, :, :]
            value = float((content or {}).get("shape_value", 0.40))
            shape = np.full_like(image, value)
            alpha = float(self.cfg.shape_alpha)
            image = image * (1.0 - alpha * mask) + shape * (alpha * mask)

        if self.cfg.noise_std > 0:
            image = image + rng.normal(0.0, self.cfg.noise_std, image.shape).astype(np.float32)
        return np.clip(image, 0.0, 1.0).astype(np.float32)
