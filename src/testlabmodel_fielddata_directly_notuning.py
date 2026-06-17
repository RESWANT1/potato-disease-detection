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

# ⚠️ PATH FOR FIELD TEST DATA
test_dir = r"C:\Users\reswant\UROP\data\plantdoc\PlantDoc-Dataset\field_split_60_20_20\test" 
batch_size = 32
num_classes = 3 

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
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif model_name == "densenet201":
        model = models.densenet201(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif model_name == "efficientnetb4":
        model = models.efficientnet_b4(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif model_name == "resnet101":
        model = models.resnet101(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError("❌ Unknown model:", model_name)
    return model.to(device)

# ---------------------- EVALUATION FUNCTION ----------------------
def evaluate_model(model_name, model_path):
    print(f"\n--- Final Field Test Evaluation ({model_name}) ---")
    model = build_model(model_name)
    model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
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

    # Save raw predictions
    np.save(f"{model_name}_field_preds.npy", all_probs)
    np.save("y_true_field.npy", all_labels)
    print(f"✅ Saved {model_name}_field_preds.npy and y_true_field.npy")

    y_pred = np.argmax(all_probs, axis=1)
    acc = accuracy_score(all_labels, y_pred)
    f1 = f1_score(all_labels, y_pred, average="weighted")
    report = classification_report(all_labels, y_pred, output_dict=True, target_names=test_dataset.classes)

    csv_name = f"{model_name}_field_results.csv"
    pd.DataFrame(report).transpose().to_csv(csv_name)
    print(f"Test Accuracy: {acc:.4f}, Test F1-Score: {f1:.4f}")
    print(f"✅ Saved results CSV: {csv_name}")
    return model_name, acc, f1

# ---------------------- SINGLE-MODEL EVALUATION ----------------------
model_weights = {
    "densenet121": r"C:\Users\reswant\UROP\models\potatolab-potatofield\densenet121_field_adapted_best.pth",
    "densenet201": r"C:\Users\reswant\UROP\models\potatolab-potatofield\densenet201_field_adapted_best.pth",
    "efficientnetb4": r"C:\Users\reswant\UROP\models\potatolab-potatofield\efficientnetb4_field_adapted_best.pth",
    "resnet101": r"C:\Users\reswant\UROP\models\potatolab-potatofield\resnet101_field_adapted_best.pth"
}

results = []
for model_name, path in model_weights.items():
    name, acc, f1 = evaluate_model(model_name, path)
    results.append({"model": name, "accuracy": acc, "f1": f1})

print("\n✅ Individual model results:")
print(pd.DataFrame(results))

# ---------------------- LOAD PREDICTIONS ----------------------
model_dict = {name: np.load(f"{name}_field_preds.npy") for name in model_weights}
y_true = np.load("y_true_field.npy")

# ---------------------- ENSEMBLE FUNCTIONS ----------------------
def soft_voting(probs_list, weights=None):
    stacked = np.stack(probs_list, axis=0)
    if weights is None:
        return np.mean(stacked, axis=0)
    weights = np.array(weights).reshape(-1,1,1)
    weighted_avg = np.sum(stacked * weights, axis=0) / np.sum(weights)
    return weighted_avg

def evaluate_ensemble(models, preds_list, y_true, weights=None):
    avg_probs = soft_voting(preds_list, weights)
    y_pred = np.argmax(avg_probs, axis=1)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="weighted")
    report = classification_report(y_true, y_pred, output_dict=True, target_names=test_dataset.classes)
    csv_name = f"ensemble_{'_'.join(models)}.csv"
    pd.DataFrame(report).transpose().to_csv(csv_name)
    print(f"\n--- Ensemble: {', '.join(models)} ---")
    print(f"Accuracy: {acc:.4f}, F1-score: {f1:.4f}")
    print(f"✅ Saved: {csv_name}")
    return acc, f1

# ---------------------- ENSEMBLE EVALUATION ----------------------
summary = []
model_names = list(model_dict.keys())
model_f1s = [results[i]['f1'] for i in range(len(results))]

for r in range(2, len(model_names)+1):
    for combo in itertools.combinations(model_names, r):
        preds_list = [model_dict[m] for m in combo]
        # Normal soft voting
        acc_norm, f1_norm = evaluate_ensemble(combo, preds_list, y_true)
        # Weighted soft voting using single-model F1s as weights
        weight_indices = [model_names.index(m) for m in combo]
        weights_combo = [model_f1s[i] for i in weight_indices]
        acc_wt, f1_wt = evaluate_ensemble(combo, preds_list, y_true, weights=weights_combo)
        summary.append({
            "models": combo,
            "normal_acc": acc_norm,
            "normal_f1": f1_norm,
            "weighted_acc": acc_wt,
            "weighted_f1": f1_wt
        })

summary_df = pd.DataFrame(summary)
summary_df.to_csv("ensemble_summary_all_combos_field.csv", index=False)
print("\n✅ All ensemble combinations tested and saved to ensemble_summary_all_combos_field.csv")

# ---------------------- BEST ENSEMBLE ----------------------
best_normal_idx = summary_df['normal_f1'].idxmax()
best_normal = summary_df.loc[best_normal_idx]
print("\n🏆 Best Normal Soft Voting Ensemble:")
print(f"Models: {best_normal['models']}")
print(f"Accuracy: {best_normal['normal_acc']:.4f}, F1-score: {best_normal['normal_f1']:.4f}")

best_weighted_idx = summary_df['weighted_f1'].idxmax()
best_weighted = summary_df.loc[best_weighted_idx]
print("\n🏆 Best Weighted Soft Voting Ensemble:")
print(f"Models: {best_weighted['models']}")
print(f"Accuracy: {best_weighted['weighted_acc']:.4f}, F1-score: {best_weighted['weighted_f1']:.4f}")

# Save top ensembles to CSV
top_ensembles = pd.DataFrame([
    {"type": "best_normal", "models": best_normal['models'], "accuracy": best_normal['normal_acc'], "f1": best_normal['normal_f1']},
    {"type": "best_weighted", "models": best_weighted['models'], "accuracy": best_weighted['weighted_acc'], "f1": best_weighted['weighted_f1']}
])
top_ensembles.to_csv("best_ensembles_field.csv", index=False)
print("\n✅ Best ensembles saved to best_ensembles_field.csv")
