"""CLI: run inference on a single X-ray with both Grad-CAM visual
explanation and MC-Dropout uncertainty quantification.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src.data import get_transforms
from src.gradcam import grad_cam, overlay_cam_on_image
from src.model import XrayCNN
from src.uncertainty import mc_dropout_predict

CLASSES = ["covid", "non_covid"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth")
    p.add_argument("--image", type=str, required=True)
    p.add_argument("--out-png", type=str, default="explanation.png")
    p.add_argument("--mc-passes", type=int, default=30)
    return p.parse_args()


def main():
    args = parse_args()

    model = XrayCNN(num_classes=len(CLASSES))
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))

    _, eval_tf = get_transforms(224)
    pil_image = Image.open(args.image)
    tensor = eval_tf(pil_image).unsqueeze(0)

    # Grad-CAM
    cam, pred_class = grad_cam(model, tensor)
    print(f"Prediction: {CLASSES[pred_class]}")

    # Uncertainty
    uncertainty = mc_dropout_predict(model, tensor, n_passes=args.mc_passes)
    print(f"Mean probabilities: "
          f"{ {c: round(float(p), 3) for c, p in zip(CLASSES, uncertainty.mean_probs)} }")
    print(f"Predictive entropy: {uncertainty.predictive_entropy}")
    print(f"Epistemic uncertainty (mutual information): {uncertainty.mutual_information}")

    confidence_note = (
        "LOW CONFIDENCE — high epistemic uncertainty, flag for human review"
        if uncertainty.mutual_information > 0.05
        else "model is relatively confident in this prediction"
    )
    print(f"-> {confidence_note}")

    # Save Grad-CAM overlay
    image_gray = tensor[0, 0].numpy()
    overlay = overlay_cam_on_image(image_gray, cam)
    plt.figure(figsize=(6, 6))
    plt.imshow(overlay)
    plt.title(f"Predicted: {CLASSES[pred_class]} "
              f"(uncertainty: {uncertainty.mutual_information:.3f})")
    plt.axis("off")
    plt.savefig(args.out_png, bbox_inches="tight", dpi=150)
    print(f"Saved Grad-CAM overlay to {args.out_png}")


if __name__ == "__main__":
    main()
