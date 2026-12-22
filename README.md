Explainable Deep Learning for Medical Diagnosis with Uncertainty Quantification

A chest X-ray classifier (COVID-19 vs. non-COVID) that does more than give a prediction. It shows which pixels drove the decision (Grad-CAM) and how confident the model really is (Monte Carlo Dropout uncertainty). Both matter for any AI system that is meant to support a clinician's judgment, not replace it.

Why both explainability and uncertainty

Grad-CAM answers "why did the model think this?". But a heatmap can look convincing even when the prediction is wrong. Uncertainty quantification answers a different and often more important question for a diagnostic tool: "how much should I trust this prediction?". A model that says "I am not sure" on an ambiguous case is more useful and safer than one that guesses with false confidence. Each technique covers something the other does not.

Dataset

ieee8023/covid-chestxray-dataset: real, clinically sourced chest X-rays. This repo includes a 237-image subset (120 COVID-19, 117 non-COVID findings, which are normal cases and other pneumonias), resized to 224x224 grayscale and compressed to keep the repo small (2.2 MB instead of about 1 GB for the full dataset).

Scope note: 237 images is small by clinical standards. This repo shows the explainability and uncertainty method on real data. It is not a clinically validated model, so the accuracy below should not be read as diagnostic performance.

Methods
Model: a small custom CNN (src/model.py, about 98K parameters). A dropout layer sits just before the classifier head, so it can stay active at inference time for uncertainty estimation.
Grad-CAM (src/gradcam.py), Selvaraju et al., 2017. It weights the last convolutional layer's feature maps by the gradient of the predicted class score, giving a heatmap of the image regions that mattered.
MC Dropout (src/uncertainty.py), Gal and Ghahramani, 2016. It runs 30 forward passes with dropout active and reports:
Predictive entropy: the uncertainty of the averaged prediction.
Mutual information (BALD): separates epistemic uncertainty (the model does not know) from aleatoric uncertainty (the image itself is ambiguous). A high value means the 30 passes disagreed with each other, not only that the average probability is close to 50/50.
Setup
bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
Usage
bash
# Train (data already included in data/xray_split/)
python -m src.train --epochs 20

# Explain and quantify uncertainty for a single X-ray
python -m src.cli --image data/xray_split/val/covid/some_image.jpg
Results

Classification: CNN trained from scratch for 15 epochs, with 189 training and 47 validation images.

Epoch	Val accuracy
1	48.9%
6	61.7%
12	78.7% (best)
15	70.2%

Accuracy moves a lot between epochs because the validation set is small. With 47 images, each wrong prediction changes accuracy by about 2 points.

Grad-CAM and uncertainty: output from the trained checkpoint on one validation image.

Prediction: non_covid
Mean probabilities: {'covid': 0.308, 'non_covid': 0.692}
Predictive entropy: 0.618
Epistemic uncertainty (mutual information): 0.018
-> model is relatively confident in this prediction

This example was actually a misclassification, because the true label was COVID. It is a useful case: the model was only moderately confident, which is the kind of signal a clinician reviewing the output should notice.

Testing
bash
python -m pytest tests/test_pipeline.py -v

7 tests, all passing. They check the Grad-CAM output shape and value range, check that Grad-CAM changes with the target class, check that MC Dropout gives a valid probability distribution, and check that dropout really produces variance across passes. A common bug is leaving dropout switched off at inference, which silently turns the uncertainty estimate into a constant.

Future work
Train longer and on the full dataset (removing the 120 images per class limit used here) for a more meaningful accuracy number.
Add calibration metrics such as Expected Calibration Error, to check whether the confidence values can actually be trusted.
Replace MC Dropout with a Deep Ensemble of 5 independently trained models for a stronger uncertainty estimate, at 5 times the training cost.
License

MIT for this code, see LICENSE. The dataset has its own license terms; see the dataset repository.
