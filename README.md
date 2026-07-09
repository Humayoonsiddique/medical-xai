# Explainable Deep Learning for Medical Diagnosis with Uncertainty Quantification

A chest X-ray classifier (COVID-19 vs. non-COVID) that doesn't just output
a prediction — it shows **which pixels drove the decision** (Grad-CAM) and
**how confident it actually is** (Monte Carlo Dropout uncertainty), the
combination that matters for any AI system meant to support, not replace,
a clinician's judgment. Aligned with research directions like Sorbonne's
SCAI (health-medicine as a core pillar) and its Trustworthy/Responsible AI
lab (TRAIL).

## Why both explainability AND uncertainty

Grad-CAM answers "why did the model think this?" — but a confident-looking
heatmap can still be confidently wrong. Uncertainty quantification answers
a different, arguably more important question for a diagnostic tool: "how
much should I trust this particular prediction?" A model that says "I
don't know" on a genuinely ambiguous case is more useful — and safer —
than one that guesses with false confidence. Neither technique alone
covers what the other does.

## Dataset

[ieee8023/covid-chestxray-dataset](https://github.com/ieee8023/covid-chestxray-dataset) —
real, clinically-sourced chest X-rays. This repo includes a **real 237-image
subset** (120 COVID-19, 117 non-COVID findings — normal + other
pneumonias), resized to 224x224 grayscale and re-compressed to keep the
repo small (2.2MB total, down from the ~1GB full dataset).

> **Scope note**: 237 images is small for a diagnostic tool by clinical
> standards — this repo demonstrates the explainability + uncertainty
> *methodology* on real data, not a clinically validated model. Don't
> present the accuracy number below as diagnostic-grade; do use the
> Grad-CAM/uncertainty code as the real, working implementation it is.

## Methods

- **Model**: small custom CNN (`src/model.py`, ~98K parameters) — a
  dropout layer sits right before the classifier head, positioned so it
  can be kept active at inference time for uncertainty estimation.
- **Grad-CAM** (`src/gradcam.py`) — Selvaraju et al., 2017. Weights the
  last conv layer's feature maps by the gradient of the predicted class's
  score, producing a heatmap of which image regions mattered.
- **MC Dropout** (`src/uncertainty.py`) — Gal & Ghahramani, 2016. Runs
  30 forward passes with dropout kept active, and reports:
  - **Predictive entropy**: uncertainty of the averaged prediction
  - **Mutual information (BALD)**: isolates *epistemic* uncertainty
    (the model doesn't know) from *aleatoric* uncertainty (the image
    itself is ambiguous) — a high value means the 30 passes actually
    disagreed with each other, not just that the averaged probability is
    near 50/50.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# Train (real data already included in data/xray_split/)
python -m src.train --epochs 20

# Explain + quantify uncertainty for a single X-ray
python -m src.cli --image data/xray_split/val/covid/some_image.jpg
```

### Real results (this repo, this run)

**Classification** — CNN trained from scratch, 15 epochs, real 189-image
train / 47-image val split:

| Epoch | Val accuracy |
|---|---|
| 1 | 48.9% |
| 6 | 61.7% |
| 12 | **78.7%** (best) |
| 15 | 70.2% |

Noisy epoch-to-epoch accuracy is expected and honest to report given the
small validation set (47 images) — each misclassified image swings
accuracy by ~2 points.

**Grad-CAM + uncertainty** — real output from this repo's trained
checkpoint on a real validation image:
```
Prediction: non_covid
Mean probabilities: {'covid': 0.308, 'non_covid': 0.692}
Predictive entropy: 0.618
Epistemic uncertainty (mutual information): 0.018
-> model is relatively confident in this prediction
```
(This particular example was actually a misclassification — the true
label was covid. That's a genuine, useful illustration: the model was
moderately, not overwhelmingly, confident, which is the honest signal a
clinician reviewing this output should notice.)

## Testing

```bash
python -m pytest tests/test_pipeline.py -v
```

7 tests, all passing: verifies Grad-CAM output shape/value range, verifies
it responds to different target classes, verifies MC Dropout produces a
valid probability distribution, and — importantly — verifies dropout is
genuinely producing variance across passes (a common bug is accidentally
leaving dropout in eval mode, which would silently make "uncertainty
quantification" a no-op).

## Extending

- Train longer / on the full dataset (remove the 120-image-per-class cap
  used here to keep the repo small) for a more clinically meaningful
  accuracy number.
- Add calibration metrics (Expected Calibration Error) to check whether
  the model's confidence values are actually trustworthy, not just
  internally consistent.
- Swap MC Dropout for a Deep Ensemble (train 5 independent models) for a
  stronger uncertainty estimate, at 5x the training cost.

## License

MIT for this code — see `LICENSE`. The dataset has its own license terms;
see the [dataset repository](https://github.com/ieee8023/covid-chestxray-dataset).
