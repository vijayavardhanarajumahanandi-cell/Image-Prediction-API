# 🖼️ Image Prediction API

A Flask-based REST API that classifies natural scene images into 6 categories using **both TensorFlow and PyTorch CNN models** trained on the Intel Image Classification dataset.

---

## 📂 Categories

| Label | Example |
|---|---|
| Buildings | City buildings, structures |
| Forest | Trees, woodland |
| Glacier | Ice fields |
| Mountain | Mountain peaks |
| Sea | Ocean, coastline |
| Street | Roads, urban streets |

---

## 📂 Project Structure

```
Image-Prediction-API/
├── app.py                  # Flask API server
├── main.py                 # CLI prediction script
├── request.py              # API test client
├── src/
│   ├── __init__.py
│   └── predict.py          # TFImageClassifier & TorchImageClassifier
├── model/
│   ├── torch_model.py      # PyTorch CNN architecture
│   ├── train_tf.py         # TensorFlow training script
│   ├── train_torch.py      # PyTorch training script
│   ├── bestmodel.keras     # Trained TF model (generate via train_tf.py)
│   └── bestmodel.pth       # Trained PyTorch model (generate via train_torch.py)
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

### 1. Clone & install
```bash
git clone https://github.com/<your-username>/Image-Prediction-API.git
cd Image-Prediction-API
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2. Download Dataset
- Go to: https://www.kaggle.com/datasets/puneet6060/intel-image-classification
- Download and extract into a `dataset/` folder:
```
dataset/
├── seg_train/seg_train/
│   ├── buildings/
│   ├── forest/
│   ├── glacier/
│   ├── mountain/
│   ├── sea/
│   └── street/
└── seg_test/seg_test/
    └── (same structure)
```

### 3. Train the models
```bash
python model/train_tf.py       # generates model/bestmodel.keras
python model/train_torch.py    # generates model/bestmodel.pth
```

### 4. Run the API
```bash
python app.py
```
API runs at: http://localhost:5000

---

## 🚀 Usage

### Via curl
```bash
curl -X POST -F image=@sample.jpg http://localhost:5000/predict
```

### Via CLI script
```bash
python request.py path/to/image.jpg
```

### Example Response
```json
{
  "tensorflow": {
    "label": "mountain",
    "confidence": 0.9241
  },
  "pytorch": {
    "label": "mountain",
    "confidence": 0.9103
  }
}
```

---

## 📊 Model Results

| Framework | Train Acc | Val Acc |
|---|---|---|
| TensorFlow | ~84% | ~83% |
| PyTorch | ~87% | ~87% |

---

## 🛠️ Tech Stack
- **Flask** — REST API
- **TensorFlow** — CNN model with BatchNorm, Dropout, GlobalAvgPool
- **PyTorch** — CNN model with AdaptiveAvgPool
- **Pillow** — Image preprocessing

---

## 👨‍💻 Author
- **Your Name**  
  AI/ML Internship Project | ScholarX Technologies | 2026
