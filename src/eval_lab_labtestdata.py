import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import itertools
from sklearn.metrics import accuracy_score, f1_score, classification_report
import os

# ---------------------- GLOBAL SETTINGS ----------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("🚀 Using device:", device)

test_dir = r"C:\Users\reswant\UROP\data\plantdoc\PlantDoc-Dataset\lab_split_60_20_20\test"  # change this path if needed
batch_size = 32
num_classes = 3  # Update if needed

# ---------------------- DATASET ----------------------
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])
test_dataset = datasets.ImageFolder(test_dir, transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
print(f"🧪 Loaded {len(test_dataset)} test images across {len(test_dataset.classes)} classes.")

# ---------------------- MODEL BUILDER ----------------------
def build_model(model_name):
    if model_name == "densenet121":
        model = models.densenet121(weights="IMAGENET1K_V1")
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif model_name == "densenet201":
        model = models.densenet201(weights="IMAGENET1K_V1")
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif model_name == "efficientnetb4":
        model = models.efficientnet_b4(weights="IMAGENET1K_V1")
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif model_name == "resnet101":
        model = models.resnet101(weights="IMAGENET1K_V1")
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError("❌ Unknown model:", model_name)
    return model.to(device)

# ---------------------- EVALUATION FUNCTION ----------------------
def evaluate_model(model_name, model_path):
    print(f"\n--- Final Lab → Lab Test Evaluation ({model_name}) ---")
    model = build_model(model_name)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    all_probs, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.cpu().numpy())

    all_probs = np.vstack(all_probs)
    all_labels = np.concatenate(all_labels)

    np.save(f"{model_name}_preds.npy", all_probs)
    np.save("y_true.npy", all_labels)
    print(f"✅ Saved {model_name}_preds.npy and y_true.npy")

    y_pred = np.argmax(all_probs, axis=1)
    acc = accuracy_score(all_labels, y_pred)
    f1 = f1_score(all_labels, y_pred, average="weighted")
    report = classification_report(all_labels, y_pred, output_dict=True)

    print(f"Test Accuracy: {acc:.4f}, Test F1-Score: {f1:.4f}")
    csv_name = f"{model_name}_results.csv"
    pd.DataFrame(report).transpose().to_csv(csv_name)
    print(f"✅ Saved results CSV: {csv_name}")
    return model_name, acc, f1

# ---------------------- EVALUATE ALL MODELS ----------------------
model_weights = {
    "densenet121": r"C:\Users\reswant\UROP\models\potatolab-potatofield\densenet121_field_adapted_best.pth",
    "densenet201": r"C:\Users\reswant\UROP\models\potatolab-potatofield\densenet201_field_adapted_best.pth",
    "efficientnetb4": r"C:\Users\reswant\UROP\models\potatolab-potatofield\efficientnetb4_field_adapted_best.pth",
    "resnet101": r"C:\Users\reswant\UROP\models\potatolab-potatofield\resnet101_field_adapted_best.pth"
}

results = []
for name, path in model_weights.items():
    model_name, acc, f1 = evaluate_model(name, path)
    results.append({"model": model_name, "accuracy": acc, "f1": f1})

print("\n✅ Individual model results:")
print(pd.DataFrame(results))

# ---------------------- ENSEMBLE COMBINATIONS ----------------------
print("\n🔹 Starting Ensemble Evaluation...")

model_dict = {
    "densenet121": np.load("densenet121_preds.npy"),
    "densenet201": np.load("densenet201_preds.npy"),
    "efficientnetb4": np.load("efficientnetb4_preds.npy"),
    "resnet101": np.load("resnet101_preds.npy")
}
y_true = np.load("y_true.npy")

def soft_voting(probs_list):
    stacked = np.stack(probs_list, axis=0)
    return np.mean(stacked, axis=0)

def evaluate_ensemble(models, preds, y_true):
    avg_probs = soft_voting(preds)
    y_pred = np.argmax(avg_probs, axis=1)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="weighted")
    report = classification_report(y_true, y_pred, output_dict=True)

    print(f"\n--- Ensemble Combination: {', '.join(models)} ---")
    print(f"Soft voting (first 3 samples):\n{avg_probs[:3]}")
    print(f"Accuracy: {acc:.4f}, F1-score: {f1:.4f}")
    print(pd.DataFrame(report).transpose())

    csv_name = f"ensemble_{'_'.join(models)}.csv"
    pd.DataFrame(report).transpose().to_csv(csv_name)
    print(f"✅ Saved: {csv_name}")
    return acc, f1

summary = []
model_names = list(model_dict.keys())

for r in range(2, len(model_names) + 1):
    for combo in itertools.combinations(model_names, r):
        preds = [model_dict[m] for m in combo]
        acc, f1 = evaluate_ensemble(combo, preds, y_true)
        summary.append({"models": combo, "accuracy": acc, "f1": f1})

summary_df = pd.DataFrame(summary)
summary_df.to_csv("ensemble_summary_all_combos.csv", index=False)
print("\n✅ All ensemble combinations tested and saved to ensemble_summary_all_combos.csv")
print(summary_df)
