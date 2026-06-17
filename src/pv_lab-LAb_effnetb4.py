import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms, datasets
# 🔥 CHANGED: Import EfficientNet-B4 model and weights
from torchvision.models import efficientnet_b4, EfficientNet_B4_Weights 
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import numpy as np
import json
import csv
import random

# ---------------- 1. SETTINGS ----------------
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ROOT_DIR = r"C:\Users\reswant\UROP\data\plantdoc\PlantDoc-Dataset\lab_split_60_20_20"
# 🔥 ADJUST PATH for the PlantVillage EfficientNet Checkpoint!
PLANTVILLAGE_CHECKPOINT = r"C:\Users\reswant\UROP\models\plantvillage_efficientnetb4_pretrain.pth" 

CLASS_NAMES = ['Potato_Early_blight', 'Potato_healthy', 'Potato_Late_blight']
BATCH_SIZE = 16
NUM_EPOCHS = 50
LR = 5e-4
PATIENCE = 7

# 🔥 ADJUST MODEL NAME IN SAVE PATHS
MODEL_SAVE_PATH = os.path.join(ROOT_DIR, "efficientnetb4_potato_lab_fewshot_best.pth")
METRICS_JSON_PATH = os.path.join(ROOT_DIR, "potato_lab_fewshot_efficientnetb4_metrics.json")
METRICS_CSV_PATH = os.path.join(ROOT_DIR, "potato_lab_fewshot_efficientnetb4_metrics.csv")
TEST_METRICS_CSV_PATH = os.path.join(ROOT_DIR, "potato_lab_fewshot_test_efficientnetb4_metrics.csv")

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# ---------------- 2. DATA TRANSFORMS ----------------
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])

val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])

# ---------------- 3. HELPER FUNCTIONS ----------------
def validate_model(loader, model, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
    acc = np.mean(np.array(all_preds) == np.array(all_labels))
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    return acc, f1, all_labels, all_preds

# ---------------- 4. MAIN TRAINING ----------------
if __name__ == "__main__":
    # ---------- Dataset & DataLoaders ----------
    train_dataset = datasets.ImageFolder(os.path.join(ROOT_DIR, "train"), transform=train_transform)
    val_dataset = datasets.ImageFolder(os.path.join(ROOT_DIR, "val"), transform=val_test_transform)
    test_dataset = datasets.ImageFolder(os.path.join(ROOT_DIR, "test"), transform=val_test_transform)

    # Weighted sampler for class imbalance
    targets = [label for _, label in train_dataset]
    class_weights = compute_class_weight('balanced', classes=np.unique(targets), y=targets)
    sample_weights = [class_weights[t] for t in targets]
    train_sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    # ---------- Model Setup ----------
    # 🔥 CHANGED: Initialize EfficientNet-B4
    model = efficientnet_b4(weights=EfficientNet_B4_Weights.DEFAULT)

    # 1. FIX: Temporarily resize the head to 8 classes to match the checkpoint size
    # EfficientNet stores its classifier in model.classifier, which is a Sequential module
    # The linear layer is at index 1 of this module.
    num_features = model.classifier[1].in_features
    # This replacement is CRITICAL for loading the 8-class checkpoint without error
    model.classifier[1] = nn.Linear(num_features, 8) 

    # Safe checkpoint loading 
    if os.path.exists(PLANTVILLAGE_CHECKPOINT):
        try:
            # Load with weights_only=False to bypass the UnpicklingError
            checkpoint = torch.load(PLANTVILLAGE_CHECKPOINT, map_location=DEVICE, weights_only=False)
            
            # Robust Check
            state_dict = checkpoint.get('model_state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint

            # This should load the checkpoint successfully because the head is 8 classes
            model.load_state_dict(state_dict, strict=False) 
            print(f"✅ Loaded PlantVillage EfficientNet-B4 checkpoint: {PLANTVILLAGE_CHECKPOINT}")
        except Exception as e:
            # Catches both RuntimeError and UnpicklingError
            print(f"⚠️ Warning: Could not fully load checkpoint. Using ImageNet weights. Error: {e}")

    # 2. Freeze backbone
    for param in model.parameters():
        param.requires_grad = False
        
    # 3. FINAL RESIZE: Replace the head for the 3 Potato classes
    # The num_features is 1792 for EfficientNet-B4
    # We replace the classifier's linear layer (at index 1)
    model.classifier[1] = nn.Linear(num_features, len(CLASS_NAMES))
    
    # Enable gradients only for the new classifier head
    for param in model.classifier.parameters():
        param.requires_grad = True

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    # Optimizer targets the new 'classifier' parameters
    optimizer = optim.Adam(model.classifier.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.2, patience=3)

    # ---------- Init CSV ----------
    with open(METRICS_CSV_PATH, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "Train Loss", "Train Acc", "Val Acc", "Val F1"])

    # ---------- Training Loop ----------
    best_val_f1 = 0.0
    patience_counter = 0
    metrics_log = []

    print("Starting Few-Shot Fine-Tuning (Lab -> Lab Transfer) with EfficientNet-B4...")
    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / total
        train_acc = correct / total

        val_acc, val_f1, _, _ = validate_model(val_loader, model, DEVICE)
        scheduler.step(val_f1)

        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
              f"Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")

        metrics_log.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "val_f1": val_f1
        })

        with open(METRICS_CSV_PATH, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch+1, train_loss, train_acc, val_acc, val_f1])

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"✅ Best model saved with Val F1: {best_val_f1:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print(f"⏹️ Early stopping triggered at epoch {epoch+1} (Patience={PATIENCE}).")
            break

    # ---------- Test Evaluation ----------
    print("\n--- Final Lab → Lab Test Evaluation (EfficientNet-B4) ---")
    try:
        model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
    except FileNotFoundError:
        print(f"Error: Best model checkpoint not found at {MODEL_SAVE_PATH}. Cannot run final test.")
        exit()

    test_acc, test_f1, test_labels_all, test_preds_all = validate_model(test_loader, model, DEVICE)

    conf_matrix = confusion_matrix(test_labels_all, test_preds_all).tolist()
    per_class_metrics = classification_report(
        test_labels_all, test_preds_all, target_names=CLASS_NAMES, zero_division=0, output_dict=True
    )

    print(f"Test Accuracy: {test_acc:.4f}, Test F1-Score: {test_f1:.4f}")
    print(classification_report(test_labels_all, test_preds_all, target_names=CLASS_NAMES, zero_division=0))

    # ---------- Save Metrics ----------
    final_metrics = {
        "best_val_f1": best_val_f1,
        "best_epoch": max(metrics_log, key=lambda x: x["val_f1"])["epoch"],
        "metrics_log": metrics_log,
        "test_acc": test_acc,
        "test_f1": test_f1,
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": conf_matrix
    }

    with open(METRICS_JSON_PATH, "w") as f:
        json.dump(final_metrics, f, indent=4)

    # Save test metrics separately in CSV for paper tables
    with open(TEST_METRICS_CSV_PATH, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ["Class", "Precision", "Recall", "F1-Score", "Support"]
        writer.writerow(header)
        for cls in CLASS_NAMES:
            metrics = per_class_metrics.get(cls, {})
            writer.writerow([
                cls, 
                metrics.get("precision", 0), 
                metrics.get("recall", 0), 
                metrics.get("f1-score", 0), 
                metrics.get("support", 0)
            ])
        # Add Macro Average row
        macro_f1 = per_class_metrics.get("macro avg", {}).get("f1-score", 0)
        writer.writerow(["Macro Avg", "", "", macro_f1, len(test_labels_all)])
        
    print(f"\n✅ Training complete. Model saved at: {MODEL_SAVE_PATH}")
    print(f"✅ Epoch metrics saved at: {METRICS_CSV_PATH}")
    print(f"✅ All metrics (JSON) saved at: {METRICS_JSON_PATH}")
    print(f"✅ Test metrics CSV saved at: {TEST_METRICS_CSV_PATH}")