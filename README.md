# HealthVision AI

An explainable, multi-disease medical image analysis prototype. A user uploads an image, picks an analysis type, and gets a prediction, the model's class probabilities, and a Grad-CAM heatmap showing where the model's attention went. Results (never the images) are stored in a history.

> **Research prototype for decision support only. It is not a medical diagnosis and must not replace review by a qualified clinician.**

## Features

- Four analysis modules, each with its own Vision Transformer (ViT-B/16, ImageNet-pretrained, fine-tuned):
  - **Brain MRI**: glioma, meningioma, pituitary tumor, no tumor
  - **Chest X-ray**: normal vs pneumonia
  - **Skin lesions** (dermatoscope images): 7 HAM10000 categories
  - **Breast ultrasound**: normal, benign, malignant
- Grad-CAM heatmap for the predicted class (optional per request)
- Analysis history in MongoDB (module, prediction, score, time; no images, no file names)
- Model registry: a new module is one entry in `backend/model_registry.py`

## Architecture

```
React (Vite, :5173)  ->  Flask API (:5001)  ->  PyTorch ViT models (ml/*/weights/best.pt)
                                    |
                                    +-> MongoDB (analysis history)
```

| Part | Technology |
|---|---|
| Frontend | React + Vite |
| Backend | Python, Flask, flask-cors |
| Models | PyTorch, timm (`vit_base_patch16_224`) |
| Explainability | Grad-CAM (`pytorch-grad-cam`) |
| Database | MongoDB (local) |
| Training | Google Colab (T4 GPU) for brain, chest X-ray and skin; local Apple GPU for ultrasound |

## Results

All numbers are on a held-out test set that was never used for training or checkpoint selection.

| Module | Test images | Accuracy | Other key numbers |
|---|---|---|---|
| Brain MRI | 1,584 | 0.957 | Glioma recall 0.837 (323 of 386); other classes recall 0.99+ |
| Chest X-ray | 618 | 0.914 | Pneumonia recall 0.995 (385 of 387); normal recall 0.779 (180 of 231) |
| Skin lesions | 1,503 | 0.812 | Balanced accuracy 0.786; melanoma recall 0.762 (131 of 172), melanoma precision 0.518 |
| Breast ultrasound | 69 | 0.870 | Balanced accuracy 0.861; malignant recall 0.960 (24 of 25), malignant precision 0.800 |

The ultrasound test set is very small (34 benign, 25 malignant, 10 normal images), so its scores are rough indications: the malignant recall of 24/25 is consistent with a true value of roughly 80% to 99%.

Full reports and confusion matrices are in `ml/<module>/results/`.

## Datasets

| Module | Dataset | Notes |
|---|---|---|
| Brain MRI | Kaggle "Brain Tumor MRI Dataset" (4 classes) | Merged public sources; no patient IDs |
| Chest X-ray | Kaggle "Chest X-Ray Images (Pneumonia)" | Children aged 1 to 5, one hospital |
| Skin | HAM10000 (via Kaggle) | 10,015 images, 7,470 lesions; check the license terms (non-commercial use) |
| Breast ultrasound | Curated BUSI (Zenodo, CC BY 4.0), a curated version of BUSI | 450 images (222 benign, 164 malignant, 64 normal); duplicates and problem images were removed by its authors |

Datasets are not in this repository. Check each dataset's license before reuse. For ultrasound, cite both the original dataset (Al-Dhabyani et al., Data in Brief, 2020) and the curation paper (Aumente-Maestro et al., 2025).

## Evaluation protocol

- Exact duplicate images were removed (MD5 hash), and no image appears in both train and test.
- Chest X-ray: the validation set is split **by patient ID** (parsed from file names). Train and test share some numeric IDs, but their illness types never match, so these appear to be different people. This is evidence, not proof.
- Skin: train/validation/test split **by lesion ID**, stratified by class, 70/15/15, fixed seed.
- Breast ultrasound: no patient or lesion IDs exist, so images of the same class with a similarity (correlation) of at least 0.90 were linked into clusters, and whole clusters were assigned to train, validation or test (70/15/15, fixed seed). This guards against near-duplicates but is not a patient-level split.
- Brain: the dataset has no patient IDs, so the validation split could not be patient-grouped. The validation score (0.991) is therefore optimistic; the test score is the one to use.
- Class imbalance is handled with weighted loss (softened for skin). Skin, chest X-ray and ultrasound checkpoints are selected by balanced accuracy.

## Limitations

- **Not a clinical tool.** Model scores are the model's own numbers, not the probability of being correct. The brain model gave about 98% to some wrong answers.
- **Brain:** 63 of 386 test gliomas were missed (35 called "no tumor"). The missed images differ visually from the found ones (view, framing, size).
- **Chest X-ray:** about 22% of normal test images were flagged as pneumonia. Data are pediatric only, from one hospital, so results say nothing about adults or other sites.
- **Skin:** 41 of 172 test melanomas were missed, and about half of "melanoma" predictions are false alarms. The rare classes have very few test images (dermatofibroma 17, vascular 25), so their scores are unreliable. Test data come from the same two clinics as the training data.
- **Breast ultrasound:** the curated dataset is small (450 images) and comes from one clinic; the test set has only 69 images, so the scores carry wide uncertainty. 6 non-cancers were called malignant on the test set.
- **Heatmaps** were often scattered and did not reliably sit on the finding. They show where the model's attention went, not where a finding is.
- Near-duplicate screening beyond exact copies was done only for ultrasound.
- **Not implemented:** CT module, clinical risk estimation, U-Net tumor segmentation (planned with `brain-segmentation-pytorch` as a reference), and user login with roles (planned).

## Project structure

```
backend/        Flask app (app.py), routes/, services/ (inference, explain, history), model_registry.py
frontend/       React app (Analyze and History pages)
ml/<module>/    dataset.py, train.py, evaluate.py, results/ (weights/ is not in Git)
```

## Setup

Requirements: Python 3.12, Node.js 20.19+ (or 22.12+), MongoDB.

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# MongoDB (macOS, Homebrew)
brew tap mongodb/brew
brew trust mongodb/brew
brew install mongodb-community@9.0
brew services start mongodb-community@9.0
```

Model weights (`ml/<module>/weights/best.pt`) are not stored in Git. Create them with the training scripts (a GPU is recommended; the ultrasound model trains in a few minutes on an Apple GPU):

```bash
python ml/brain_mri/train.py --epochs 5
python ml/pneumonia/train.py --epochs 5
python ml/skin/train.py --epochs 6
python ml/ultrasound/train.py --epochs 12
```

Datasets are expected in `datasets/brain_mri`, `datasets/pneumonia/chest_xray`, `datasets/skin_small` (made by `ml/skin/make_small.py` from the original HAM10000 images) and `datasets/ultrasound/curated_busi`.

## Run

```bash
# Terminal 1: API on http://127.0.0.1:5001
python backend/app.py

# Terminal 2: web app on http://localhost:5173
cd frontend
npm install
npm run dev
```

## API

| Endpoint | Description |
|---|---|
| `GET /api/health` | Health check |
| `GET /api/modules` | Available analysis modules |
| `POST /api/predict` | Form fields: `module`, `image`, optional `explain=true` |
| `GET /api/history?limit=20&module=...` | Recent analyses, newest first |