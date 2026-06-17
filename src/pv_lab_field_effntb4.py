import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from torchvision.datasets import ImageFolder
from sklearn.metrics import classification_report, f1_score, accuracy_score
import numpy as np
import pandas as pd
from collections import Counter
from datetime import datetime

# -------------------- A. GLOBAL SETTINGS --------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# -------------------- PATHS --------------------
LAB_PRETRAINED_WEIGHTS = r"C:\Users\reswant\UROP\models\efficientnetb4_potato_lab_fewshot_best.pth"
FIELD_TRAIN_DIR = r"C:\Users\reswant\UROP\data\plantdoc\PlantDoc-Dataset\field_split_60_20_20\train"
FIELD_VAL_DIR   = r"C:\Users\reswant\UROP\data\plantdoc\PlantDoc-Dataset\field_split_60_20_20\val"
FIELD_TEST_DIR  = r"C:\Users\reswant\UROP\data\plantdoc\PlantDoc-Dataset\field_split_60_20_20\test"

# -------------------- HYPERPARAMETERS --------------------
MODEL_NAME = "efficientnetb4"
NUM_EPOCHS = 40
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
PATIENCE = 7
GRAD_CLIP_NORM = 1.0
MIXUP_ALPHA = 0.6

CLASS_WEIGHTS = [4.0, 5.0, 1.82]  # Update according to your training dataset

# -------------------- TIMESTAMP --------------------
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# -------------------- TRANSFORMS --------------------
train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=5),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(25),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

val_test_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# -------------------- HELPER FUNCTIONS --------------------
def get_weighted_sampler(dataset):
    class_counts = Counter(dataset.targets)
    num_samples = len(dataset)
    class_weights = {cls: 1.0 / count for cls, count in class_counts.items()}
    weights = [class_weights[label] for label in dataset.targets]
    sampler = WeightedRandomSampler(weights, num_samples, replacement=True)
    print(f"✅ WRS Activated. Class counts: {dict(class_counts)}")
    return sampler

def conditional_mixup(inputs, targets, alpha=MIXUP_ALPHA):
    if inputs.size(0) < 2:
        return inputs, targets, None, None, None, 1.0
    disease_indices = (targets < 2).nonzero(as_tuple=True)[0]
    if disease_indices.size(0) < 2:
        return inputs, targets, None, None, None, 1.0
    x_disease = inputs[disease_indices]
    y_disease = targets[disease_indices]
    lam = np.random.beta(alpha, alpha)
    permutation = torch.randperm(x_disease.size(0))
    x_perm = x_disease[permutation]
    mixed_x = lam * x_disease + (1 - lam) * x_perm
    inputs[disease_indices] = mixed_x
    y_a = y_disease
    y_b = y_disease[permutation]
    return inputs, targets, disease_indices, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1-lam) * criterion(pred, y_b)

def initialize_model(path, num_classes):
    model = models.efficientnet_b4(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    try:
        model.load_state_dict(torch.load(path, map_location=DEVICE), strict=False)
        print(f"✅ Loaded Lab-pretrained EfficientNet-B4 weights: {path}")
    except Exception as e:
        print(f"⚠️ Could not fully load Lab weights. Starting fine-tuning: {e}")
    for param in model.parameters():
        param.requires_grad = True
    return model.to(DEVICE)

# -------------------- TRAINING FUNCTION --------------------
def train_model(model, dataloaders, criterion, optimizer, num_epochs=NUM_EPOCHS, patience=PATIENCE):
    best_f1 = 0.0
    best_model_wts = model.state_dict()
    patience_counter = 0
    epoch_metrics = []

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-"*30)
        for phase in ['train','val']:
            model.train() if phase=='train' else model.eval()
            mixup_active = phase=='train'
            running_loss = 0.0
            all_labels, all_preds = [], []

            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                disease_indices = None

                if mixup_active:
                    inputs, labels, disease_indices, y_a, y_b, lam = conditional_mixup(inputs, labels)

                with torch.set_grad_enabled(phase=='train'):
                    outputs = model(inputs)
                    if disease_indices is not None:
                        non_disease_indices = (labels == 2).nonzero(as_tuple=True)[0]
                        mixed_loss = mixup_criterion(criterion, outputs[disease_indices], y_a, y_b, lam)
                        unmixed_loss = criterion(outputs[non_disease_indices], labels[non_disease_indices])
                        total_count = inputs.size(0)
                        loss = (mixed_loss * len(disease_indices) / total_count) + \
                               (unmixed_loss * len(non_disease_indices) / total_count)
                    else:
                        loss = criterion(outputs, labels)
                    _, preds = torch.max(outputs,1)
                    if phase=='train':
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
                        optimizer.step()

                running_loss += loss.item()*inputs.size(0)
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())

            epoch_loss = running_loss/len(dataloaders[phase].dataset)
            epoch_f1 = f1_score(all_labels, all_preds, average='weighted')
            epoch_acc = accuracy_score(all_labels, all_preds)
            print(f"{phase.capitalize()} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f} | F1: {epoch_f1:.4f}")

            epoch_metrics.append({
                "epoch": epoch+1,
                "phase": phase,
                "loss": epoch_loss,
                "accuracy": epoch_acc,
                "f1_score": epoch_f1
            })

            if phase=='val':
                if epoch_f1 > best_f1:
                    best_f1 = epoch_f1
                    best_model_wts = model.state_dict()
                    torch.save(model.state_dict(), f"{MODEL_NAME}_{TIMESTAMP}_field_adapted_best.pth")
                    patience_counter = 0
                    print(f"*** NEW BEST F1: {best_f1:.4f} - Model saved ***")
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"⏹️ Early stopping triggered at epoch {epoch+1}")
                        model.load_state_dict(best_model_wts)
                        metrics_df = pd.DataFrame(epoch_metrics)
                        metrics_csv_name = f"{MODEL_NAME}_{TIMESTAMP}_field_training_log.csv"
                        metrics_df.to_csv(metrics_csv_name, index=False)
                        print(f"\n✅ Per-epoch training metrics saved to {metrics_csv_name}")
                        return model

    metrics_df = pd.DataFrame(epoch_metrics)
    metrics_csv_name = f"{MODEL_NAME}_{TIMESTAMP}_field_training_log.csv"
    metrics_df.to_csv(metrics_csv_name, index=False)
    print(f"\n✅ Per-epoch training metrics saved to {metrics_csv_name}")
    model.load_state_dict(best_model_wts)
    return model

# -------------------- FINAL EVALUATION --------------------
def final_evaluation(model, loader, class_names):
    model.eval()
    all_labels, all_preds = [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs,1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
    f1 = f1_score(all_labels, all_preds, average='weighted')
    acc = accuracy_score(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)
    print("\n--- Final Field Evaluation ---")
    print(f"Accuracy: {acc:.4f}, Weighted F1: {f1:.4f}")
    print(pd.DataFrame(report).transpose())
    report_name = f"{MODEL_NAME}_{TIMESTAMP}_field_final_metrics.csv"
    pd.DataFrame(report).transpose().to_csv(report_name)
    print(f"✅ Final metrics saved to {report_name}")

# -------------------- MAIN EXECUTION --------------------
if __name__=="__main__":
    train_ds = ImageFolder(FIELD_TRAIN_DIR, transform=train_transforms)
    val_ds   = ImageFolder(FIELD_VAL_DIR, transform=val_test_transforms)
    test_ds  = ImageFolder(FIELD_TEST_DIR, transform=val_test_transforms)
    num_classes = len(train_ds.classes)
    class_names = train_ds.classes

    train_sampler = get_weighted_sampler(train_ds)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=train_sampler, num_workers=0)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    dataloaders = {"train": train_loader, "val": val_loader}

    model_ft = initialize_model(LAB_PRETRAINED_WEIGHTS, num_classes)

    class_weights_tensor = torch.tensor(CLASS_WEIGHTS, dtype=torch.float).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer_ft = optim.Adam(model_ft.parameters(), lr=LEARNING_RATE)

    print("\n--- Starting Final Field Adaptation Training (EfficientNet-B4, WCE Loss, Fixed MixUp) ---")
    best_model = train_model(model_ft, dataloaders, criterion, optimizer_ft, NUM_EPOCHS, PATIENCE)
    final_evaluation(best_model, test_loader, class_names)
    print("\n--- Field Adaptation Pipeline Complete ---")
