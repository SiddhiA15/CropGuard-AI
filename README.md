# 🌿 CropGuard AI

**Deep Learning-Based Crop Disease Detection & Treatment Recommendation System**

Built for the MP Online Internship Program : Smart Agriculture track.

> Farmers struggle to identify crop diseases in time, resulting in reduced yield. CropGuard AI
> uses a CNN (transfer learning on MobileNetV2) to detect crop diseases from leaf images and
> recommends farmer-friendly, actionable treatments in real time through a web app.

## Features

- **CNN-based disease classifier** : MobileNetV2 transfer learning fine-tuned on the
  [PlantVillage / New Plant Diseases Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)
  (38 disease/healthy classes across 14 crop species: apple, tomato, potato, corn, grape, etc.)
- **Treatment recommendation module** : maps each detected disease to symptoms, actionable
  treatment steps, and prevention tips (`app/treatments.json`).
- **Interactive web app** : upload a leaf photo and get an instant diagnosis with confidence
  score and recommended treatment, built with Streamlit.

## Project Structure

```
crop-guard-ai/
├── app/
│   ├── app.py              # Streamlit web app
│   ├── utils.py             # Model loading, preprocessing, prediction helpers
│   └── treatments.json      # Disease -> symptoms/treatment/prevention database
├── notebooks/
│   └── train_model.ipynb    # Colab-ready training notebook (MobileNetV2 transfer learning)
├── scripts/
│   └── train_local.py       # Same training pipeline, for running on your own GPU
├── model/                    # Trained model goes here (cropguard_model.h5, class_indices.json)
├── sample_images/            # Optional demo leaf images for the app
├── requirements.txt
└── README.md
```

## 1. Train the model (Google Colab)

1. Open `notebooks/train_model.ipynb` in [Google Colab](https://colab.research.google.com/)
   (upload it, or use `File > Open notebook > Upload`).
2. Set `Runtime > Change runtime type > T4 GPU` for free GPU acceleration.
3. Get a Kaggle API token from [kaggle.com/settings/account](https://www.kaggle.com/settings/account)
   (`Create New Token` gives you a token string — paste it when the notebook prompts for it).
4. Run all cells top to bottom. The notebook will:
   - Download the PlantVillage dataset from Kaggle
   - Build a MobileNetV2 transfer-learning model
   - Train with frozen base layers, then fine-tune the top layers
   - Plot accuracy/loss curves and report validation accuracy
   - Save `cropguard_model.h5` and `class_indices.json`
5. Download both files and place them in the local `model/` folder.

Training on a free Colab GPU typically takes 20-40 minutes for the full pipeline.

### Alternative: train locally on your own GPU

If you have an NVIDIA GPU, `scripts/train_local.py` runs the same pipeline locally and saves
the model straight into `model/` — no download/upload step needed.

> **WSL2 users:** create the venv on the native Linux filesystem (e.g. `~/venvs/crop-guard-ai`),
> not under `/mnt/c/...`. The `/mnt/c` mount is bridged to Windows over a slow protocol (9p) —
> installing TensorFlow's CUDA packages there can take 10x longer, and it also avoids eating into
> your Windows drive's free space. The project code can still live under `/mnt/c` as usual; only
> the venv needs to be elsewhere.

```bash
python3 -m venv ~/venvs/crop-guard-ai
source ~/venvs/crop-guard-ai/bin/activate
pip install -r requirements.txt
pip install "tensorflow[and-cuda]==2.17.0" kagglehub "scipy==1.13.1"   # GPU build + dataset client + augmentation support

# NOTE: install scipy pinned as above. A plain `pip install scipy` pulls in
# scipy 1.18+, which forces numpy 2.x -- incompatible with tensorflow==2.17.0
# (compiled against numpy 1.x) and will break the `import tensorflow` line.

python scripts/train_local.py
# Lower --batch-size (default 16) if you hit out-of-memory errors on a smaller GPU.
```

You'll be prompted to paste your Kaggle API token (hidden input, never saved to disk or logs).

## 2. Run the web app locally

```bash
source ~/venvs/crop-guard-ai/bin/activate   # or create a fresh venv with `pip install -r requirements.txt`
streamlit run app/app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`), upload a leaf image, and click
**Detect Disease**.

## How it works

1. The uploaded image is resized to 224x224 and normalized.
2. The trained MobileNetV2-based model predicts a probability distribution over 38 classes.
3. The top prediction (crop + disease, or "healthy") is looked up in `treatments.json`.
4. The app displays the diagnosis, confidence score, symptoms, treatment steps, and prevention
   tips in a farmer-friendly format.

