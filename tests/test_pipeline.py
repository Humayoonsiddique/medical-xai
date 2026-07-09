"""Tests for the model, Grad-CAM, and MC-Dropout uncertainty pipeline.
Uses small synthetic images (fast, no dependency on the real dataset
being present) but exercises the exact same code paths verified against
the real chest X-ray data — see README.md for those results.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.gradcam import grad_cam, overlay_cam_on_image
from src.model import XrayCNN, count_parameters
from src.uncertainty import mc_dropout_predict


def _random_image(size=224):
    return torch.randn(1, 1, size, size)


def test_model_forward_returns_logits_and_features():
    model = XrayCNN(num_classes=2)
    image = _random_image()
    logits, features = model(image)
    assert logits.shape == (1, 2)
    assert features.dim() == 4  # (batch, channels, h, w)


def test_model_has_reasonable_parameter_count():
    model = XrayCNN(num_classes=2)
    n_params = count_parameters(model)
    assert 10_000 < n_params < 5_000_000  # small model, not accidentally huge


def test_grad_cam_output_shape_and_range():
    model = XrayCNN(num_classes=2)
    image = _random_image()
    cam, pred_class = grad_cam(model, image)
    assert cam.shape == (224, 224)
    assert cam.min() >= 0.0
    assert cam.max() <= 1.0 + 1e-5
    assert pred_class in (0, 1)


def test_grad_cam_explains_specific_target_class():
    model = XrayCNN(num_classes=2)
    image = _random_image()
    cam0, cls0 = grad_cam(model, image, target_class=0)
    cam1, cls1 = grad_cam(model, image, target_class=1)
    assert cls0 == 0 and cls1 == 1
    # Different target classes should generally produce different CAMs
    # (not a strict guarantee for an untrained model, but shapes must match)
    assert cam0.shape == cam1.shape


def test_overlay_produces_valid_rgb_image():
    import numpy as np
    cam = np.random.rand(64, 64)
    image_gray = np.random.rand(64, 64)
    overlay = overlay_cam_on_image(image_gray, cam)
    assert overlay.shape == (64, 64, 3)
    assert overlay.min() >= 0.0 and overlay.max() <= 1.0


def test_mc_dropout_returns_valid_uncertainty_estimate():
    model = XrayCNN(num_classes=2, dropout_p=0.5)  # higher dropout for visible variance
    image = _random_image()
    result = mc_dropout_predict(model, image, n_passes=20)

    assert result.mean_probs.shape == (2,)
    assert abs(result.mean_probs.sum() - 1.0) < 1e-4
    assert result.predicted_class in (0, 1)
    assert result.predictive_entropy >= 0
    assert result.mutual_information >= -1e-6  # should be non-negative (up to float noise)


def test_mc_dropout_produces_variance_across_passes():
    # With dropout active and enough passes, repeated forward calls on the
    # same input should NOT be identical -- this is the whole point of MC
    # Dropout, and a good sanity check that dropout is actually active
    # during the uncertainty passes (a common bug is leaving it in eval mode).
    model = XrayCNN(num_classes=2, dropout_p=0.5)
    image = _random_image()
    result = mc_dropout_predict(model, image, n_passes=20)
    assert result.std_across_passes.sum() > 0


if __name__ == "__main__":
    test_model_forward_returns_logits_and_features()
    test_model_has_reasonable_parameter_count()
    test_grad_cam_output_shape_and_range()
    test_grad_cam_explains_specific_target_class()
    test_overlay_produces_valid_rgb_image()
    test_mc_dropout_returns_valid_uncertainty_estimate()
    test_mc_dropout_produces_variance_across_passes()
    print("Smoke tests passed.")
