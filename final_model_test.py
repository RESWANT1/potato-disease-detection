import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import itertools
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
import os

# Paths
TEST_DIR = r"C:\Users\reswant\UROP\data\plantdoc\PlantDoc-Dataset\field_split_60_20_20\test"
OUT_DIR = r"C:\Users\reswant\UROP\ensemble_field_adapted"
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Dataset
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

test_dataset = datasets.ImageFolder(TEST_DIR, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
print(f"Loaded {len(test_dataset)} images; classes: {test_dataset.classes}")

# Models (field-adapted checkpoints)
model_weights = {
    "densenet121": r"C:\Users\reswant\UROP\models\potatolab-potatofield\densenet121_field_adapted_best.pth",
    "densenet201": r"C:\Users\reswant\UROP\models\potatolab-potatofield\densenet201_field_adapted_best.pth",
    "efficientnetb4": r"C:\Users\reswant\UROP\models\potatolab-potatofield\efficientnetb4_field_adapted_best.pth",
    "resnet101": r"C:\Users\reswant\UROP\models\potatolab-potatofield\resnet101_field_adapted_best.pth"
}

num_classes = len(test_dataset.classes)

# Builder
def build(model_name):
    if model_name == "densenet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)

    elif model_name == "densenet201":
        m = models.densenet201(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)

    elif model_name == "efficientnetb4":
        m = models.efficientnet_b4(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)

    elif model_name == "resnet101":
        m = models.resnet101(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)

    else:
        raise ValueError(model_name)

    return m.to(device)

# Evaluate single model and save outputs
def evaluate_single(name, path):
    print(f"\nEvaluating {name}")
    model = build(name)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state, strict=False)
    model.eval()

    probs_list = []
    labels_list = []

    with torch.no_grad():
        for x, y in test_loader:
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
    f1 = f1_score(labels, y_pred, average='weighted', zero_division=0)

    report = classification_report(
        labels,
        y_pred,
        output_dict=True,
        target_names=test_dataset.classes,
        zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(
        os.path.join(OUT_DIR, f"adapted_{name}_field_results.csv")
    )

    print(f"{name} acc={acc:.4f} precision={prec:.4f} recall={rec:.4f} f1={f1:.4f}")

    return probs, labels, acc, prec, rec, f1

# Run evaluations
all_preds = {}
all_results = []

for name, path in model_weights.items():
    if not os.path.exists(path):
        print(f"Warning: checkpoint not found: {path}")
        continue

    probs, labels, acc, prec, rec, f1 = evaluate_single(name, path)
    all_preds[name] = probs
    all_results.append({
        'model': name,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1
    })

# Save individual summary
individual_df = pd.DataFrame(all_results)
individual_df.to_csv(os.path.join(OUT_DIR, "adapted_individual_summary.csv"), index=False)
print("\nIndividual model summary:")
print(individual_df)

# Ensemble
if len(all_preds) >= 2:
    y_true = labels  # same labels for all models
    model_names = list(all_preds.keys())

    def soft_voting(list_probs, weights=None):
        stacked = np.stack(list_probs, axis=0)
        if weights is None:
            return np.mean(stacked, axis=0)
        weights = np.array(weights).reshape(-1, 1, 1)
        return np.sum(stacked * weights, axis=0) / np.sum(weights)

    summary = []
    f1s = [r['f1'] for r in all_results]

    for r in range(2, len(model_names) + 1):
        for combo in itertools.combinations(model_names, r):
            preds_list = [all_preds[m] for m in combo]

            # Normal soft voting
            avg = soft_voting(preds_list)
            y_pred = np.argmax(avg, axis=1)

            acc = accuracy_score(y_true, y_pred)
            prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

            report = classification_report(
                y_true,
                y_pred,
                output_dict=True,
                target_names=test_dataset.classes,
                zero_division=0
            )
            pd.DataFrame(report).transpose().to_csv(
                os.path.join(OUT_DIR, f"adapted_ensemble_{'_'.join(combo)}.csv")
            )

            # Weighted soft voting
            weights_combo = [f1s[model_names.index(m)] for m in combo]
            avg_w = soft_voting(preds_list, weights=weights_combo)
            y_pred_w = np.argmax(avg_w, axis=1)

            acc_w = accuracy_score(y_true, y_pred_w)
            prec_w = precision_score(y_true, y_pred_w, average='weighted', zero_division=0)
            rec_w = recall_score(y_true, y_pred_w, average='weighted', zero_division=0)
            f1_w = f1_score(y_true, y_pred_w, average='weighted', zero_division=0)

            summary.append({
                'models': combo,
                'normal_acc': acc,
                'normal_precision': prec,
                'normal_recall': rec,
                'normal_f1': f1,
                'weighted_acc': acc_w,
                'weighted_precision': prec_w,
                'weighted_recall': rec_w,
                'weighted_f1': f1_w
            })

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(
        os.path.join(OUT_DIR, "adapted_ensemble_summary_all_combos_field.csv"),
        index=False
    )

    # best by weighted F1
    best_weighted = summary_df.loc[summary_df['weighted_f1'].idxmax()]

    top = pd.DataFrame([{
        'type': 'best_weighted',
        'models': best_weighted['models'],
        'accuracy': best_weighted['weighted_acc'],
        'precision': best_weighted['weighted_precision'],
        'recall': best_weighted['weighted_recall'],
        'f1': best_weighted['weighted_f1']
    }])

    top.to_csv(os.path.join(OUT_DIR, "adapted_best_ensembles_field.csv"), index=False)

    print("\nBest weighted ensemble:")
    print(top)

    print("\nSaved ensemble summaries to", OUT_DIR)

else:
    print("Not enough adapted models found to run ensembles.")

print("Done.")