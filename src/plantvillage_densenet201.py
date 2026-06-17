import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
import copy
import numpy as np
from tqdm import tqdm
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, classification_report, roc_auc_score
import csv
import json
import os

# -------------------- Evaluation Function --------------------
def evaluate_model(model, loader, device, num_classes):
    """Evaluate model and return metrics, confusion matrix, classification report."""
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_labels_np = np.array(all_labels)
    all_preds_np = np.array(all_preds)
    all_probs_np = np.array(all_probs)

    accuracy = 100 * np.sum(all_preds_np == all_labels_np) / len(all_labels_np)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels_np, all_preds_np, average='weighted', zero_division=0
    )
    conf_matrix = confusion_matrix(all_labels_np, all_preds_np)
    try:
        auc_roc = roc_auc_score(all_labels_np, all_probs_np, multi_class='ovr', average='macro', labels=np.arange(num_classes))
    except ValueError:
        auc_roc = float('nan')

    class_report = classification_report(
        all_labels_np, all_preds_np, target_names=loader.dataset.classes, zero_division=0, output_dict=True
    )
    return accuracy, precision, recall, f1, auc_roc, conf_matrix, class_report


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    # -------------------- Paths (UPDATE AS NEEDED) --------------------
    PV_TRAIN_DIR = r"C:/Users/reswant/UROP/data/plantvillage/train"
    PV_VAL_DIR = r"C:/Users/reswant/UROP/data/plantvillage/test"
    MODEL_SAVE_PATH = r"C:/Users/reswant/UROP/models/plantvillage_densenet201_pretrain.pth"
    METRICS_CSV = r"C:/Users/reswant/UROP/models/training_metrics_densenet201.csv"
    CLASS_REPORT_JSON = r"C:/Users/reswant/UROP/models/best_classification_report_densenet201.json"
    CONF_MATRIX_NPY = r"C:/Users/reswant/UROP/models/best_confusion_matrix_densenet201.npy"

    # -------------------- Hyperparameters (ADJUSTED FOR DN-201 & RTX 4050) --------------------
    MODEL_NAME = 'DenseNet-201'
    
    # Physical Batch Size: Safe minimum for VRAM on this deep model
    BATCH_SIZE = 4  
    
    # Gradient Accumulation: 
    # (Effective Batch Size = BATCH_SIZE * ACCUMULATION_STEPS = 4 * 8 = 32)
    ACCUMULATION_STEPS = 8 
    
    NUM_EPOCHS = 15
    LEARNING_RATE = 1e-3
    # Setting to 0 or 1 is often required on Windows to avoid bottlenecks
    NUM_WORKERS = 0 
    EARLY_STOP_PATIENCE = 7
    NUM_SOURCE_CLASSES = 8
    NORM_MEAN = [0.485, 0.456, 0.406]
    NORM_STD = [0.229, 0.224, 0.225]

    # -------------------- Transforms --------------------
    # DenseNet-201 uses the standard 224x224 input size
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD)
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD)
    ])

    # -------------------- Dataset and Sampler --------------------
    train_data = datasets.ImageFolder(PV_TRAIN_DIR, transform=train_transform)
    val_data = datasets.ImageFolder(PV_VAL_DIR, transform=val_transform)
    NUM_CLASSES = len(train_data.classes)
    assert NUM_CLASSES == NUM_SOURCE_CLASSES, f"Expected {NUM_SOURCE_CLASSES} classes, found {NUM_CLASSES}"

    # Weighted Random Sampler Logic
    class_counts = [0] * NUM_CLASSES
    for _, idx in train_data:
        class_counts[idx] += 1
    num_samples = sum(class_counts)
    class_weights = [num_samples / c for c in class_counts]
    sample_weights = [class_weights[idx] for _, idx in train_data]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_data), replacement=True)

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, sampler=sampler, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    # -------------------- Model Setup (DenseNet-201) --------------------
    model = models.densenet201(weights=models.DenseNet201_Weights.IMAGENET1K_V1)
    # Correctly identify and replace the DenseNet classifier
    num_features = model.classifier.in_features
    model.classifier = nn.Linear(num_features, NUM_CLASSES)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.2, patience=3)

    # -------------------- CSV Init --------------------
    with open(METRICS_CSV, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "Loss", "Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"])

    # -------------------- Training Loop (with Gradient Accumulation) --------------------
    print(f"--- Training {MODEL_NAME} (Effective Batch Size: {BATCH_SIZE * ACCUMULATION_STEPS}) ---\n")
    best_val_f1 = 0.0
    epochs_no_improve = 0
    best_model_wts = copy.deepcopy(model.state_dict())

    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
    
        optimizer.zero_grad() 
        
        for i, (images, labels) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} (Train)")):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss = loss / ACCUMULATION_STEPS
            loss.backward()
            

            if (i + 1) % ACCUMULATION_STEPS == 0:
                optimizer.step() 
                optimizer.zero_grad() 

            running_loss += loss.item() * ACCUMULATION_STEPS 

      
        if (i + 1) % ACCUMULATION_STEPS != 0:
            optimizer.step()
            optimizer.zero_grad()

        avg_loss = running_loss / len(train_loader)

        # -------------------- Validation and Logging --------------------
        val_acc, val_precision, val_recall, val_f1, val_auc_roc, conf_matrix, class_report = evaluate_model(
            model, val_loader, device, NUM_CLASSES
        )
        scheduler.step(val_f1)

        with open(METRICS_CSV, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch+1, avg_loss, val_acc, val_precision, val_recall, val_f1, val_auc_roc])

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_wts = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            with open(CLASS_REPORT_JSON, 'w') as f:
                json.dump(class_report, f, indent=4)
            np.save(CONF_MATRIX_NPY, conf_matrix)
            print(f"\n\t✅ Best F1 updated: {val_f1:.4f}")
        else:
            epochs_no_improve += 1
            print(f"\n\tEpochs with no improvement: {epochs_no_improve}/{EARLY_STOP_PATIENCE}")
            if epochs_no_improve >= EARLY_STOP_PATIENCE:
                print(f"\t⏹ Early stopping at epoch {epoch+1}")
                break

        print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Loss: {avg_loss:.4f} | Val F1: {val_f1:.4f} | Val Acc: {val_acc:.2f}%")
        print("-"*70)

    # -------------------- Save Best Model --------------------
    model.load_state_dict(best_model_wts)
    torch.save({
        'model_state_dict': model.state_dict(),
        'best_val_f1': best_val_f1
    }, MODEL_SAVE_PATH)

    print(f"\nModel saved to {MODEL_SAVE_PATH}")
    print(f"Metrics CSV saved to {METRICS_CSV}")
    print(f"Best classification report saved to {CLASS_REPORT_JSON}")
    print(f"Best confusion matrix saved to {CONF_MATRIX_NPY}")