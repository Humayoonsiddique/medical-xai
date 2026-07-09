"""Grad-CAM (Selvaraju et al., 2017): highlights which regions of the
X-ray most influenced the model's prediction, by weighting the last
convolutional layer's feature maps by the gradient of the predicted
class's score with respect to those feature maps.
"""

import numpy as np
import torch
import torch.nn.functional as F


def grad_cam(model, image: torch.Tensor, target_class: int | None = None):
    """
    Args:
        model: XrayCNN instance (forward() must return (logits, feature_maps))
        image: a single image tensor, shape (1, 1, H, W)
        target_class: class index to explain; if None, uses the predicted class

    Returns:
        cam: a (H, W) numpy array in [0, 1], upsampled to the input resolution
        predicted_class: the class index the CAM was computed for
    """
    model.eval()
    image = image.clone().requires_grad_(False)

    logits, feature_maps = model(image)
    if target_class is None:
        target_class = int(logits.argmax(dim=1).item())

    feature_maps.retain_grad()
    score = logits[0, target_class]
    model.zero_grad()
    score.backward(retain_graph=True)

    gradients = feature_maps.grad[0]        # (C, h, w)
    activations = feature_maps[0].detach()  # (C, h, w)

    # Global-average-pool the gradients over spatial dims to get per-channel
    # importance weights, then take a weighted sum of the activation maps.
    weights = gradients.mean(dim=(1, 2))    # (C,)
    cam = torch.einsum("c,chw->hw", weights, activations)
    cam = F.relu(cam)  # only positive influence, per the original paper

    cam = cam.detach().cpu().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()

    # Upsample to input resolution for overlay
    H, W = image.shape[-2:]
    cam_tensor = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0).float()
    cam_upsampled = F.interpolate(cam_tensor, size=(H, W), mode="bilinear",
                                   align_corners=False)
    cam_upsampled = cam_upsampled.squeeze().numpy()

    return cam_upsampled, target_class


def overlay_cam_on_image(image_gray: np.ndarray, cam: np.ndarray, alpha: float = 0.4):
    """Blend a grayscale image with a Grad-CAM heatmap for visualization.
    Returns an RGB array in [0, 1]."""
    import matplotlib.cm as cm

    heatmap = cm.jet(cam)[:, :, :3]  # drop alpha channel
    base = np.stack([image_gray] * 3, axis=-1)
    base = (base - base.min()) / (base.max() - base.min() + 1e-8)

    overlay = (1 - alpha) * base + alpha * heatmap
    return np.clip(overlay, 0, 1)
