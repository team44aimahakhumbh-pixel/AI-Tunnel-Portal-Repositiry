"""
gradcam_diagnostic.py

Grad-CAM diagnostic for the tunnel-portal EfficientNet-B0 classifier.

Purpose
-------
Answers "what is the model actually looking at?" by producing a heatmap
overlay for every input image, showing which pixels pushed the prediction
toward "Portal". Use this to check whether the model is keying on the
portal structure itself (opening, headwall, arch) or on a shortcut feature
like "concrete road meets sloped terrain" (which also fires on village
roads, farm roads, quarry roads etc. that are not tunnel portals).

Model
-----
The checkpoint (best_model.pth) is a raw state_dict for a timm
`efficientnet_b0` classifier (num_classes=2), matching config.py.
Layer names are timm's (conv_stem, blocks.N.M, conv_head, bn2,
global_pool, classifier) -- NOT torchvision's efficientnet_b0.

Usage
-----
    python gradcam_diagnostic.py --input path/to/image_or_folder --out path/to/out_dir

Requires: torch, timm, pillow, numpy, matplotlib
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import timm
from PIL import Image
import matplotlib

JET = matplotlib.colormaps["jet"]

import config

CLASS_NAMES = {0: "No Portal", 1: "Portal"}


def load_model(weights_path: Path, device: torch.device) -> torch.nn.Module:
    model = timm.create_model(
        config.MODEL_NAME, pretrained=False, num_classes=config.NUM_CLASSES
    )
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model


class GradCAM:
    """Grad-CAM hooked on the model's last feature map (before global pooling)."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        score = logits[:, class_idx]
        score.backward()

        # Global-average-pool the gradients over spatial dims -> per-channel weight
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam, size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        cam = cam.squeeze().cpu().numpy()
        cam -= cam.min()
        denom = cam.max()
        if denom > 1e-8:
            cam /= denom
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy()[0]
        return cam, class_idx, probs


def preprocess(img: Image.Image, size: int) -> torch.Tensor:
    img = img.convert("RGB").resize((size, size))
    arr = np.asarray(img).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).float()
    return tensor, img


def overlay_heatmap(base_img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    heatmap = JET(cam)[:, :, :3]
    heatmap = (heatmap * 255).astype(np.uint8)
    base = np.asarray(base_img).astype(np.uint8)
    blended = (heatmap * alpha + base * (1 - alpha)).astype(np.uint8)
    return Image.fromarray(blended)


def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    return sorted(
        p for p in input_path.rglob("*") if p.suffix.lower() in config.VALID_EXTENSIONS
    )


def main():
    parser = argparse.ArgumentParser(description="Grad-CAM diagnostic for portal classifier")
    parser.add_argument("--input", type=Path, required=True, help="Image file or folder")
    parser.add_argument("--out", type=Path, default=Path("gradcam_out"), help="Output folder")
    parser.add_argument("--weights", type=Path, default=config.BEST_MODEL)
    args = parser.parse_args()

    device = config.DEVICE
    args.out.mkdir(parents=True, exist_ok=True)

    model = load_model(args.weights, device)
    cam_engine = GradCAM(model, model.bn2)

    images = collect_images(args.input)
    if not images:
        print(f"No images found under {args.input}")
        return

    for img_path in images:
        try:
            img = Image.open(img_path)
        except Exception as e:
            print(f"Skipping {img_path}: {e}")
            continue

        tensor, resized = preprocess(img, config.IMAGE_SIZE)
        tensor = tensor.to(device)

        cam, class_idx, probs = cam_engine(tensor)
        overlay = overlay_heatmap(resized, cam)

        label = CLASS_NAMES.get(class_idx, str(class_idx))
        confidence = probs[class_idx]
        out_name = f"{img_path.stem}__{label.replace(' ', '')}_{confidence:.2f}.jpg"
        overlay.save(args.out / out_name, quality=95)

        print(f"{img_path.name}: predicted={label} confidence={confidence:.3f} "
              f"probs={dict(zip(CLASS_NAMES.values(), probs.round(3)))}")

    print(f"\nHeatmaps saved to: {args.out}")


if __name__ == "__main__":
    main()
