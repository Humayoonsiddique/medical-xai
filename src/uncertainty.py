"""Uncertainty quantification via Monte Carlo Dropout (Gal & Ghahramani,
2016): run several forward passes with dropout kept ACTIVE (unusual —
normally dropout is disabled at inference). The variance across those
passes approximates the model's epistemic uncertainty — how much the
prediction would change if the model's weights were slightly different,
which is exactly what you want a medical diagnosis tool to flag as
"I'm not sure" rather than silently returning a confident-looking number.
"""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class UncertaintyResult:
    mean_probs: np.ndarray       # (num_classes,) averaged prediction
    predicted_class: int
    predictive_entropy: float    # uncertainty of the mean prediction
    mutual_information: float    # epistemic uncertainty (BALD approximation)
    std_across_passes: np.ndarray


def _enable_dropout(model):
    """Set only Dropout layers to train mode, keeping BatchNorm etc. in
    eval mode — enables MC Dropout without messing up batch statistics."""
    for module in model.modules():
        if module.__class__.__name__.startswith("Dropout"):
            module.train()


def mc_dropout_predict(model, image: torch.Tensor, n_passes: int = 30) -> UncertaintyResult:
    model.eval()
    _enable_dropout(model)

    all_probs = []
    with torch.no_grad():
        for _ in range(n_passes):
            logits, _ = model(image)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
            all_probs.append(probs)

    all_probs = np.stack(all_probs)  # (n_passes, num_classes)
    mean_probs = all_probs.mean(axis=0)
    std_probs = all_probs.std(axis=0)

    predicted_class = int(mean_probs.argmax())

    # Predictive entropy: uncertainty of the averaged prediction
    predictive_entropy = float(-np.sum(mean_probs * np.log(mean_probs + 1e-10)))

    # Expected entropy: average uncertainty of individual passes
    per_pass_entropy = -np.sum(all_probs * np.log(all_probs + 1e-10), axis=1)
    expected_entropy = float(per_pass_entropy.mean())

    # Mutual information (BALD): predictive_entropy - expected_entropy.
    # This isolates EPISTEMIC uncertainty (model uncertainty, reducible
    # with more data) from ALEATORIC uncertainty (inherent ambiguity in
    # the image itself) — a high value means the individual passes
    # disagree with each other, not just that the averaged prediction is
    # near 50/50.
    mutual_information = predictive_entropy - expected_entropy

    return UncertaintyResult(
        mean_probs=mean_probs,
        predicted_class=predicted_class,
        predictive_entropy=round(predictive_entropy, 4),
        mutual_information=round(mutual_information, 4),
        std_across_passes=std_probs,
    )
