import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import itertools
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from PIL import Image
import matplotlib.pyplot as plt
import os
import re

# Paths
TEST_DIR = r"C:\Users\reswant\UROP\data\plantdoc\PlantDoc-Dataset\field_split_60_20_20\test"
OUT_DIR = r"C:\Users\reswant\UROP\ensemble_field_adapted"
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("🚀 Device:", device)

# Dataset transforms
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# Load test dataset
test_dataset = datasets.ImageFolder(TEST_DIR, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
print(f"📊 Loaded {len(test_dataset)} images; classes: {test_dataset.classes}")

num_classes = len(test_dataset.classes)
class_names = test_dataset.classes

# Auto-detect model files
def find_model_files(root_dir):
    keywords = ["field", "adapted", "finetuned", "fine_tuned", "final", "best"]
    archs = ["densenet121", "densenet201", "efficientnetb4", "resnet101"]
    model_files = {}
    for dirpath, _, files in os.walk(root_dir):
        for f in files:
            if f.endswith(".pth"):
                fname = f.lower()
                if any(k in fname for k in keywords):
                    for arch in archs:
                        if arch in fname:
                            model_files[arch] = os.path.join(dirpath, f)
    return model_files

MODEL_ROOTS = [
    os.path.join(os.getcwd(), "models"),
    os.path.join(os.getcwd(), "ensemble_field_adapted"),
    os.path.join(os.getcwd(), "ensemble_lab_TO_field")
]

model_weights = {}
for root in MODEL_ROOTS:
    found = find_model_files(root)
    model_weights.update(found)
print("🔎 Detected models:", model_weights)

# Model builder
def build_model(model_name, num_classes):
    if model_name=="densenet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
    elif model_name=="densenet201":
        m = models.densenet201(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
    elif model_name=="efficientnetb4":
        m = models.efficientnet_b4(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif model_name=="resnet101":
        m = models.resnet101(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return m.to(device)

# Robust checkpoint loader
def load_checkpoint(path):
    state = torch.load(path, map_location=device)
    if isinstance(state, dict):
        for key in ["state_dict", "model_state_dict", "net", "model"]:
            if key in state:
                return state[key]
    return state

# Load all models
def load_all_models():
    models_dict = {}
    for name, path in model_weights.items():
        if os.path.exists(path):
            print(f"📥 Loading {name}...")
            model = build_model(name, num_classes)
            state = load_checkpoint(path)
            try:
                model.load_state_dict(state, strict=False)
            except Exception as e:
                print(f"⚠️  Error loading state_dict for {name}: {e}")
            model.eval()
            models_dict[name] = model
            print(f"✅ {name} loaded successfully")
        else:
            print(f"⚠️  Model not found: {path}")
    return models_dict

# Single image prediction
def predict_single_image(image_path, models_dict):
    """Predict disease for a single field image"""
    print(f"\n🔍 Analyzing image: {os.path.basename(image_path)}")
    
    # Load and preprocess image
    try:
        image = Image.open(image_path).convert('RGB')
        input_tensor = transform(image).unsqueeze(0).to(device)
        
        # Display image
        plt.figure(figsize=(8, 6))
        plt.imshow(image)
        plt.title(f"Field Image: {os.path.basename(image_path)}")
        plt.axis('off')
        plt.show()
        
    except Exception as e:
        print(f"❌ Error loading image: {e}")
        return None
    
    # Get predictions from all models
    predictions = {}
    individual_results = {}
    
    with torch.no_grad():
        for name, model in models_dict.items():
            output = model(input_tensor)
            probs = torch.softmax(output, dim=1).cpu().numpy()[0]
            predictions[name] = probs
            
            pred_class = np.argmax(probs)
            confidence = np.max(probs)
            individual_results[name] = {
                'prediction': class_names[pred_class],
                'confidence': confidence,
                'probabilities': {class_names[i]: probs[i] for i in range(len(class_names))}
            }
            
            print(f"🤖 {name}: {class_names[pred_class]} ({confidence:.3f})")
    
    # Best ensemble (DenseNet121 + DenseNet201 based on your results)
    if 'densenet121' in predictions and 'densenet201' in predictions:
        # Weighted ensemble (using F1-scores as weights)
        w1, w2 = 0.834, 0.886  # F1-scores from your results
        ensemble_probs = (w1 * predictions['densenet121'] + w2 * predictions['densenet201']) / (w1 + w2)
        ensemble_name = "DenseNet121 + DenseNet201"
    else:
        # Fallback to simple average
        ensemble_probs = np.mean(list(predictions.values()), axis=0)
        ensemble_name = "All Available Models"
    
    ensemble_pred = np.argmax(ensemble_probs)
    ensemble_conf = np.max(ensemble_probs)
    
    print(f"\n🎯 ENSEMBLE RESULT ({ensemble_name}):")
    print(f"   Prediction: {class_names[ensemble_pred]}")
    print(f"   Confidence: {ensemble_conf:.3f}")
    print(f"   Probabilities:")
    for i, class_name in enumerate(class_names):
        print(f"     {class_name}: {ensemble_probs[i]:.3f}")
    
    # Visualization of results: show only the input image and ensemble prediction
    plt.figure(figsize=(10, 6))
    plt.imshow(image)
    plt.axis('off')
    plt.title(f'Ensemble Prediction: {class_names[ensemble_pred]} ({ensemble_conf:.3f})', fontsize=14, pad=15)
    plt.show()

    return {
        'ensemble_prediction': class_names[ensemble_pred],
        'ensemble_confidence': ensemble_conf,
        'ensemble_probabilities': {class_names[i]: ensemble_probs[i] for i in range(len(class_names))},
        'individual_results': individual_results
    }

# Evaluate single model and save outputs
def evaluate_single(name, path):
    print(f"\n📊 Evaluating {name}")
    model = build_model(name, num_classes)
    state = load_checkpoint(path)
    try:
        model.load_state_dict(state, strict=False)
    except Exception as e:
        print(f"⚠️  Error loading state_dict for {name}: {e}")
    model.eval()

    probs_list = []
    labels_list = []
    with torch.no_grad():
        for x,y in test_loader:
            x = x.to(device)
            out = model(x)
            probs = torch.softmax(out, dim=1).cpu().numpy()
            probs_list.append(probs)
            labels_list.append(y.numpy())

    probs = np.vstack(probs_list)
    labels = np.concatenate(labels_list)

    np.save(os.path.join(OUT_DIR, f"adapted_{name}_field_preds.npy"), probs)
    np.save(os.path.join(OUT_DIR, "adapted_y_true_field.npy"), labels)

    y_pred = np.argmax(probs, axis=1)
    acc = accuracy_score(labels, y_pred)
    prec = precision_score(labels, y_pred, average='weighted', zero_division=0)
    rec = recall_score(labels, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(labels, y_pred, average='weighted')
    report = classification_report(labels, y_pred, output_dict=True, target_names=test_dataset.classes)
    pd.DataFrame(report).transpose().to_csv(os.path.join(OUT_DIR, f"adapted_{name}_field_results.csv"))
    print(f"✅ {name} acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f}")
    return probs, labels, acc, prec, rec, f1

def run_full_evaluation():
    """Run the complete field evaluation"""
    print("\n🚀 Starting Full Field Evaluation...")

    # Run evaluations
    all_preds = {}
    all_results = []
    for name, path in model_weights.items():
        if not os.path.exists(path):
            print(f"⚠️  Warning: checkpoint not found: {path}")
            continue
        probs, labels, acc, prec, rec, f1 = evaluate_single(name, path)
        all_preds[name] = probs
        all_results.append({'Model': name, 'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1})

    # Print summary table
    print("\n📋 Model Evaluation Summary:")
    df = pd.DataFrame(all_results)
    print(df.to_string(index=False))
    df.to_csv(os.path.join(OUT_DIR, "adapted_individual_summary.csv"), index=False)

    # Ensemble evaluation (DenseNet121 + DenseNet201)
    if 'densenet121' in all_preds and 'densenet201' in all_preds:
        y_true = labels
        preds_list = [all_preds['densenet121'], all_preds['densenet201']]
        f1s = [r['F1'] for r in all_results if r['Model'] in ['densenet121', 'densenet201']]
        def soft_voting(list_probs, weights=None):
            stacked = np.stack(list_probs, axis=0)
            if weights is None:
                return np.mean(stacked, axis=0)
            weights = np.array(weights).reshape(-1,1,1)
            return np.sum(stacked * weights, axis=0) / np.sum(weights)
        avg_w = soft_voting(preds_list, weights=f1s)
        y_pred_w = np.argmax(avg_w, axis=1)
        acc_w = accuracy_score(y_true, y_pred_w)
        prec_w = precision_score(y_true, y_pred_w, average='weighted', zero_division=0)
        rec_w = recall_score(y_true, y_pred_w, average='weighted', zero_division=0)
        f1_w = f1_score(y_true, y_pred_w, average='weighted')
        print("\n🏆 Proposed Ensemble (DenseNet121 + DenseNet201):")
        print(f"Accuracy: {acc_w:.4f}, Precision: {prec_w:.4f}, Recall: {rec_w:.4f}, F1: {f1_w:.4f}")
    else:
        print("❌ Not enough adapted models found to run ensemble.")

# Main execution
if __name__ == "__main__":
    print("🌱 Field Disease Detection Evaluation System")
    print("=" * 50)

    # Load all models
    models_dict = load_all_models()
    if not models_dict:
        print("❌ No models loaded. Please check model paths.")
        exit()

    # Interactive menu
    while True:
        print("\n📋 Choose an option:")
        print("1. Test single image")
        print("2. Run full field evaluation")
        print("3. Exit")

        choice = input("\nEnter choice (1-3): ").strip()

        if choice == "1":
            image_path = input("Enter image path (or press Enter for default): ").strip()
            if not image_path:
                sample_dirs = [os.path.join(TEST_DIR, c) for c in class_names]
                for sample_dir in sample_dirs:
                    if os.path.exists(sample_dir):
                        files = [f for f in os.listdir(sample_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                        if files:
                            image_path = os.path.join(sample_dir, files[0])
                            break
            if image_path and os.path.exists(image_path):
                result = predict_single_image(image_path, models_dict)
            else:
                print("❌ Image not found. Please provide a valid image path.")
        elif choice == "2":
            run_full_evaluation()
        elif choice == "3":
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please enter 1, 2, or 3.")
    print("\n✨ Evaluation complete!")