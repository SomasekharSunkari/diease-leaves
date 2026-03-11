# 🌿 PlantAI — Plant Disease Detection System

AI-powered plant disease detection using **MobileNetV3-Large + CBAM Attention**, trained on PlantVillage dataset.

## System Requirements
- Python 3.9+
- 8GB RAM (uses ~2.5GB during training)
- 512GB SSD (uses ~1GB total)
- CPU-only (no GPU needed)

---

## Quick Start

### Step 1 — (Already done!) Extract dataset
```powershell
python setup_data.py --zip "C:/path/to/archive.zip"
```

### Step 2 — Train the model (1.5–3 hours on CPU)
```powershell
# Double-click train.bat OR run:
python src/train.py --data_dir data/ --epochs 15 --batch_size 32 --img_size 128
```

### Step 3 — (Optional) Evaluate model
```powershell
python src/evaluate.py
```

### Step 4 — Start the web UI
```powershell
# Double-click serve.bat OR run:
uvicorn api.app:app --host 0.0.0.0 --port 8000
```
Then open **http://localhost:8000** in your browser.

---

## Project Structure

```
plant-disease-detection/
├── data/
│   ├── train/     (17,285 images across 9 classes)
│   └── val/       (4,322 images)
├── models/
│   ├── best_model.pth      ← saved after training
│   ├── model.onnx          ← fast CPU inference
│   ├── class_names.json
│   ├── training_log.json
│   └── eval_report.json
├── src/
│   ├── dataset.py    ← data loading + augmentation
│   ├── model.py      ← MobileNetV3 + CBAM
│   ├── train.py      ← training script
│   ├── evaluate.py   ← metrics + confusion matrix
│   └── predict.py    ← ONNX inference engine
├── api/
│   └── app.py        ← FastAPI backend
├── ui/
│   ├── index.html    ← predict page
│   ├── library.html  ← disease library
│   ├── analytics.html← model dashboard
│   ├── style.css
│   └── app.js
├── setup_data.py     ← dataset extraction
├── train.bat         ← one-click training
└── serve.bat         ← one-click server
```

---

## Disease Classes (9 classes with data)

| Class | Severity |
|---|---|
| Apple Black Rot | 🔴 High |
| Apple Healthy | ✅ None |
| Corn Common Rust | 🟠 Medium |
| Corn Healthy | ✅ None |
| Grape Black Rot | 🔴 High |
| Potato Late Blight | 🔴 High |
| Tomato Early Blight | 🟠 Medium |
| Tomato Late Blight | 🔴 High |
| Tomato Healthy | ✅ None |

---

## Model Architecture

```
Input (160×160 RGB)
  ↓
MobileNetV3-Large backbone (pretrained ImageNet)
  ↓
CBAM Attention (Channel + Spatial attention)
  ↓
Global Average Pooling
  ↓
Linear(960 → 512) + Hardswish + Dropout(0.3)
  ↓
Linear(512 → num_classes)
  ↓
Softmax probabilities
```

- **Parameters**: ~5.4M  
- **Inference**: ~200ms on CPU (via ONNX Runtime)
- **Expected accuracy**: ~93–96% on validation set

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Serve main UI |
| `/predict` | POST | Upload image → disease prediction |
| `/classes` | GET | All disease info |
| `/metrics` | GET | Training + eval metrics |
| `/health` | GET | Server health check |
