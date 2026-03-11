# src/predict.py
# Fast ONNX-based inference for plant disease classification
# Used by the FastAPI backend at runtime

import sys
import json
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

# ─────────────────────────────────────────────────────────────────────────────
#  Disease information database
#  Each key matches the class folder name from the dataset
# ─────────────────────────────────────────────────────────────────────────────

DISEASE_INFO: Dict[str, Dict[str, str]] = {
    "Apple___Black_rot": {
        "common_name": "Apple Black Rot",
        "plant": "Apple",
        "pathogen": "Botryosphaeria obtusa (Fungus)",
        "severity": "high",
        "symptoms": "Circular brown lesions with purple margins on leaves. Black rotting fruit. Cankers on branches.",
        "treatment": "Prune and destroy infected branches. Apply captan or mancozeb fungicide. Remove mummified fruit from orchard.",
        "prevention": "Maintain orchard sanitation. Proper pruning for air circulation. Avoid wounding trees.",
        "emoji": "🍎",
    },
    "Apple___healthy": {
        "common_name": "Healthy Apple",
        "plant": "Apple",
        "pathogen": "None",
        "severity": "none",
        "symptoms": "No disease symptoms detected. Plant appears healthy.",
        "treatment": "No treatment required. Continue regular care and monitoring.",
        "prevention": "Maintain good orchard hygiene. Regular monitoring for early detection.",
        "emoji": "🍎",
    },
    "Corn_(maize)___Common_rust_": {
        "common_name": "Corn Common Rust",
        "plant": "Corn (Maize)",
        "pathogen": "Puccinia sorghi (Fungus)",
        "severity": "medium",
        "symptoms": "Oval or elongated brick-red to dark brown pustules on both leaf surfaces. Powdery spore masses.",
        "treatment": "Apply triazole or strobilurin fungicide at early stages. Remove heavily infected plants.",
        "prevention": "Plant resistant hybrids. Early planting to avoid peak rust season. Regular field monitoring.",
        "emoji": "🌽",
    },
    "Corn_(maize)___healthy": {
        "common_name": "Healthy Corn",
        "plant": "Corn (Maize)",
        "pathogen": "None",
        "severity": "none",
        "symptoms": "No disease symptoms detected. Plant appears healthy.",
        "treatment": "No treatment required. Continue regular agronomic practices.",
        "prevention": "Use certified seeds. Maintain proper plant spacing and irrigation.",
        "emoji": "🌽",
    },
    "Grape___Black_rot": {
        "common_name": "Grape Black Rot",
        "plant": "Grape",
        "pathogen": "Guignardia bidwellii (Fungus)",
        "severity": "high",
        "symptoms": "Tan-to-brown circular lesions with dark borders on leaves. Berries turn black and shrivel into hard mummies.",
        "treatment": "Apply mancozeb or myclobutanil fungicide from bud break. Remove all mummified berries and infected tissue.",
        "prevention": "Prune for good air circulation. Remove mummies before spring. Apply protective fungicides.",
        "emoji": "🍇",
    },
    "Potato___Early_Blight": {
        "common_name": "Potato Early Blight",
        "plant": "Potato",
        "pathogen": "Alternaria solani (Fungus)",
        "severity": "medium",
        "symptoms": "Small dark brown spots with concentric rings on older leaves. Yellowing around lesions.",
        "treatment": "Apply chlorothalonil or mancozeb fungicide. Remove infected leaves. Avoid overhead irrigation.",
        "prevention": "Crop rotation, use certified seed tubers, ensure adequate nutrition.",
        "emoji": "🥔",
    },
    "Potato___Late_blight": {
        "common_name": "Potato Late Blight",
        "plant": "Potato",
        "pathogen": "Phytophthora infestans (Oomycete)",
        "severity": "high",
        "symptoms": "Dark water-soaked lesions on leaves and stems. White fungal growth on leaf undersides. Rapid plant collapse. Tuber rot.",
        "treatment": "Apply metalaxyl or cymoxanil fungicide immediately. Remove and destroy infected plants. Avoid overhead watering.",
        "prevention": "Use certified disease-free seed. Crop rotation. Resistant varieties. Destroy volunteer plants.",
        "emoji": "🥔",
    },
    "Tomato___Early_blight": {
        "common_name": "Tomato Early Blight",
        "plant": "Tomato",
        "pathogen": "Alternaria solani (Fungus)",
        "severity": "medium",
        "symptoms": "Dark brown spots with target-like concentric rings on lower/older leaves. Yellow halo around lesions.",
        "treatment": "Apply copper-based or chlorothalonil fungicide. Remove and dispose of infected leaves. Avoid wetting foliage.",
        "prevention": "Crop rotation, mulching, adequate plant spacing, stake plants to improve airflow.",
        "emoji": "🍅",
    },
    "Tomato___Late_blight": {
        "common_name": "Tomato Late Blight",
        "plant": "Tomato",
        "pathogen": "Phytophthora infestans (Oomycete)",
        "severity": "high",
        "symptoms": "Rapidly spreading greenish-gray water-soaked spots. White mold on leaf undersides. Stem lesions. Fruit rot.",
        "treatment": "Remove and destroy infected plants immediately. Apply copper or mancozeb fungicide. Do not compost infected tissue.",
        "prevention": "Use certified disease-free transplants. Avoid overhead irrigation. Resistant varieties.",
        "emoji": "🍅",
    },
    "Tomato___healthy": {
        "common_name": "Healthy Tomato",
        "plant": "Tomato",
        "pathogen": "None",
        "severity": "none",
        "symptoms": "No disease symptoms detected. Plant appears healthy with normal leaf coloration.",
        "treatment": "No treatment required. Continue regular watering, fertilization, and monitoring.",
        "prevention": "Maintain good agricultural practices. Monitor regularly for early disease signs.",
        "emoji": "🍅",
    },
}

# Default info for unknown classes
_DEFAULT_INFO = {
    "common_name": "Unknown",
    "plant": "Unknown",
    "pathogen": "Unknown",
    "severity": "unknown",
    "symptoms": "Disease information not available.",
    "treatment": "Consult a local agricultural extension service.",
    "prevention": "Practice general good agricultural hygiene.",
    "emoji": "🌿",
}


def get_disease_info(class_name: str) -> Dict[str, str]:
    """Return disease information dict for a given class name."""
    return DISEASE_INFO.get(class_name, {**_DEFAULT_INFO, "common_name": class_name})


# ─────────────────────────────────────────────────────────────────────────────
#  Preprocessing — must match training transforms exactly
# ─────────────────────────────────────────────────────────────────────────────

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(image: Image.Image, img_size: int = 160) -> np.ndarray:
    """
    Preprocess a PIL Image for ONNX inference.
    Mirrors the validation transforms from dataset.py.

    Returns: float32 numpy array of shape (1, 3, img_size, img_size)
    """
    # Resize to slightly larger, then center crop
    resize_to = int(img_size * 1.1)
    image = image.convert("RGB")
    image = image.resize((resize_to, resize_to), Image.BILINEAR)

    # Center crop
    left = (resize_to - img_size) // 2
    top  = (resize_to - img_size) // 2
    image = image.crop((left, top, left + img_size, top + img_size))

    # To float numpy, normalize
    arr = np.array(image, dtype=np.float32) / 255.0     # (H, W, 3)
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD            # normalize
    arr = arr.transpose(2, 0, 1)                          # (3, H, W)
    arr = np.expand_dims(arr, axis=0)                     # (1, 3, H, W)
    return arr


# ─────────────────────────────────────────────────────────────────────────────
#  Predictor class
# ─────────────────────────────────────────────────────────────────────────────

class PlantPredictor:
    """
    Fast CPU inference using ONNX Runtime.
    Loads model once at init, then predict() is ~200ms on CPU.
    """

    def __init__(self, model_dir: str = "models/", img_size: int = 128):
        model_dir = Path(model_dir)
        onnx_path        = model_dir / "model.onnx"
        class_names_path = model_dir / "class_names.json"

        if not onnx_path.exists():
            raise FileNotFoundError(
                f"ONNX model not found: {onnx_path}\n"
                "Please run training first: python src/train.py"
            )
        if not class_names_path.exists():
            raise FileNotFoundError(
                f"class_names.json not found: {class_names_path}\n"
                "Please run training first: python src/train.py"
            )

        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("onnxruntime not installed. Run: pip install onnxruntime")

        self.img_size = img_size
        self.session = ort.InferenceSession(
            str(onnx_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name  = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        with open(class_names_path) as f:
            self.class_names = json.load(f)

        print(f"  Model loaded: {onnx_path}")
        print(f"  Classes     : {len(self.class_names)}")

    def predict(self, image: Image.Image) -> Dict[str, Any]:
        """
        Run inference on a PIL Image.

        Returns dict with:
            class_name, common_name, confidence, top3,
            severity, symptoms, treatment, prevention, emoji
        """
        # Preprocess
        input_arr = preprocess_image(image, self.img_size)

        # ONNX inference
        outputs = self.session.run(
            [self.output_name],
            {self.input_name: input_arr},
        )
        logits = outputs[0][0]  # shape: (num_classes,)

        # Softmax
        exp_logits = np.exp(logits - logits.max())
        probs = exp_logits / exp_logits.sum()

        # Top predictions
        top_indices = probs.argsort()[::-1]
        top3 = [
            {
                "class": self.class_names[i],
                "common_name": get_disease_info(self.class_names[i])["common_name"],
                "confidence": round(float(probs[i]) * 100, 2),
            }
            for i in top_indices[:3]
        ]

        predicted_class = self.class_names[top_indices[0]]
        confidence      = round(float(probs[top_indices[0]]) * 100, 2)
        info            = get_disease_info(predicted_class)

        return {
            "class_name":  predicted_class,
            "common_name": info["common_name"],
            "confidence":  confidence,
            "plant":       info["plant"],
            "pathogen":    info["pathogen"],
            "severity":    info["severity"],
            "symptoms":    info["symptoms"],
            "treatment":   info["treatment"],
            "prevention":  info["prevention"],
            "emoji":       info["emoji"],
            "top3":        top3,
        }


def get_all_diseases() -> List[Dict[str, str]]:
    """Return all disease info for the library page."""
    diseases = []
    for class_name, info in DISEASE_INFO.items():
        diseases.append({"class_name": class_name, **info})
    return diseases
