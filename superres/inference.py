from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import numpy as np
from PIL import Image
from torch.nn import functional as F

from .hat import HAT


REAL_HAT_GAN_X4_CONFIG = {
    "upscale": 4,
    "in_chans": 3,
    "img_size": 64,
    "window_size": 16,
    "compress_ratio": 3,
    "squeeze_factor": 30,
    "conv_scale": 0.01,
    "overlap_ratio": 0.5,
    "img_range": 1.0,
    "depths": [6, 6, 6, 6, 6, 6],
    "embed_dim": 180,
    "num_heads": [6, 6, 6, 6, 6, 6],
    "mlp_ratio": 2,
    "upsampler": "pixelshuffle",
    "resi_connection": "1conv",
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    path: Path


def choose_device(device: str = "auto") -> torch.device:
    if device == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available in this Python environment.")
    return torch.device(device)


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    image = image.convert("RGB")
    data = torch.from_numpy(np.asarray(image).copy())
    return data.permute(2, 0, 1).float().div(255.0).unsqueeze(0)


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    tensor = tensor.detach().float().cpu().squeeze(0).clamp(0.0, 1.0)
    data = tensor.mul(255.0).round().byte().permute(1, 2, 0).contiguous().numpy()
    return Image.fromarray(data, "RGB")


class SuperResModel:
    def __init__(self, spec: ModelSpec, device: torch.device):
        self.spec = spec
        self.device = device
        self.model = HAT(**REAL_HAT_GAN_X4_CONFIG).to(device).eval()
        checkpoint = torch.load(spec.path, map_location="cpu")
        state_dict = self._state_dict_from_checkpoint(checkpoint)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(device)

    @staticmethod
    def _state_dict_from_checkpoint(checkpoint):
        if not isinstance(checkpoint, dict):
            return checkpoint
        for key in ("params_ema", "params", "state_dict"):
            if key in checkpoint:
                return checkpoint[key]
        return checkpoint

    @property
    def scale(self) -> int:
        return int(REAL_HAT_GAN_X4_CONFIG["upscale"])

    @property
    def window_size(self) -> int:
        return int(REAL_HAT_GAN_X4_CONFIG["window_size"])

    @torch.inference_mode()
    def upscale(
        self,
        image: Image.Image,
        tile_size: int = 128,
        tile_pad: int = 32,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> Image.Image:
        tensor = image_to_tensor(image).to(self.device)
        output = run_tiled(
            self.model,
            tensor,
            scale=self.scale,
            window_size=self.window_size,
            tile_size=tile_size,
            tile_pad=tile_pad,
            progress_callback=progress_callback,
        )
        return tensor_to_image(output)


class ModelPool:
    def __init__(self, specs: list[ModelSpec], device: torch.device):
        if not specs:
            raise ValueError("At least one model path is required.")
        self.specs = specs
        self.device = device
        self._models: dict[str, SuperResModel] = {}

    def get(self, name: str) -> SuperResModel:
        if name not in {spec.name for spec in self.specs}:
            raise KeyError(f"Unknown model: {name}")
        if name not in self._models:
            spec = next(spec for spec in self.specs if spec.name == name)
            self._models[name] = SuperResModel(spec, self.device)
        return self._models[name]


def normalize_model_specs(model_paths: list[str]) -> list[ModelSpec]:
    specs: list[ModelSpec] = []
    used_names: set[str] = set()
    for raw_path in model_paths:
        path = Path(raw_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        name = path.stem
        if name in used_names:
            name = str(path)
        used_names.add(name)
        specs.append(ModelSpec(name=name, path=path))
    return specs


def pad_to_window(tensor: torch.Tensor, window_size: int) -> tuple[torch.Tensor, int, int]:
    _, _, height, width = tensor.shape
    pad_h = (window_size - height % window_size) % window_size
    pad_w = (window_size - width % window_size) % window_size
    if pad_h == 0 and pad_w == 0:
        return tensor, 0, 0
    mode = "reflect" if pad_h < height and pad_w < width else "replicate"
    return F.pad(tensor, (0, pad_w, 0, pad_h), mode=mode), pad_h, pad_w


def run_model(model: torch.nn.Module, tensor: torch.Tensor, scale: int, window_size: int) -> torch.Tensor:
    height, width = tensor.shape[-2:]
    padded, pad_h, pad_w = pad_to_window(tensor, window_size)
    output = model(padded)
    if pad_h or pad_w:
        output = output[:, :, : height * scale, : width * scale]
    return output


def run_tiled(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    scale: int,
    window_size: int,
    tile_size: int,
    tile_pad: int,
    progress_callback: Callable[[int, int], None] | None = None,
) -> torch.Tensor:
    if tile_size <= 0:
        if progress_callback is not None:
            progress_callback(0, 1)
        output = run_model(model, tensor, scale, window_size)
        if progress_callback is not None:
            progress_callback(1, 1)
        return output

    tile_size = _round_up(tile_size, window_size)
    tile_pad = _round_up(tile_pad, window_size)
    padded, pad_h, pad_w = pad_to_window(tensor, window_size)
    batch, channels, height, width = padded.shape
    output = padded.new_zeros((batch, channels, height * scale, width * scale))
    tiles_x = math.ceil(width / tile_size)
    tiles_y = math.ceil(height / tile_size)
    total_tiles = tiles_x * tiles_y
    completed_tiles = 0
    if progress_callback is not None:
        progress_callback(completed_tiles, total_tiles)

    for tile_y in range(tiles_y):
        for tile_x in range(tiles_x):
            input_start_x = tile_x * tile_size
            input_start_y = tile_y * tile_size
            input_end_x = min(input_start_x + tile_size, width)
            input_end_y = min(input_start_y + tile_size, height)

            input_start_x_pad = max(input_start_x - tile_pad, 0)
            input_start_y_pad = max(input_start_y - tile_pad, 0)
            input_end_x_pad = min(input_end_x + tile_pad, width)
            input_end_y_pad = min(input_end_y + tile_pad, height)

            input_tile = padded[:, :, input_start_y_pad:input_end_y_pad, input_start_x_pad:input_end_x_pad]
            output_tile = run_model(model, input_tile, scale, window_size)

            output_start_x = input_start_x * scale
            output_start_y = input_start_y * scale
            output_end_x = input_end_x * scale
            output_end_y = input_end_y * scale

            output_start_x_tile = (input_start_x - input_start_x_pad) * scale
            output_start_y_tile = (input_start_y - input_start_y_pad) * scale
            output_end_x_tile = output_start_x_tile + (input_end_x - input_start_x) * scale
            output_end_y_tile = output_start_y_tile + (input_end_y - input_start_y) * scale

            output[:, :, output_start_y:output_end_y, output_start_x:output_end_x] = output_tile[
                :, :, output_start_y_tile:output_end_y_tile, output_start_x_tile:output_end_x_tile
            ]
            completed_tiles += 1
            if progress_callback is not None:
                progress_callback(completed_tiles, total_tiles)

    if pad_h or pad_w:
        original_h = (height - pad_h) * scale
        original_w = (width - pad_w) * scale
        output = output[:, :, :original_h, :original_w]
    return output


def _round_up(value: int, multiple: int) -> int:
    if value <= 0:
        return 0
    return math.ceil(value / multiple) * multiple
