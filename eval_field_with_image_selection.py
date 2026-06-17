import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from PIL import Image
import matplotlib.pyplot as plt
import os
import random

TEST_DIR = r"C:\Users\reswant\UROP\data\plantdoc\PlantDoc-Dataset\field_split_60_20_20\test"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

test_dataset = datasets.ImageFolder(TEST_DIR, transform=transform)
print(f"Loaded {len(test_dataset)} test images; classes: {test_dataset.classes}")

model_weights = {
    "densenet121":   r"C:\Users\reswant\UROP\models\potatolab-potatofield\densenet121_field_adapted_best.pth",
    "densenet201":   r"C:\Users\reswant\UROP\models\potatolab-potatofield\densenet201_field_adapted_best.pth",
    "efficientnetb4":r"C:\Users\reswant\UROP\models\potatolab-potatofield\efficientnetb4_field_adapted_best.pth",
    "resnet101":     r"C:\Users\reswant\UROP\models\potatolab-potatofield\resnet101_field_adapted_best.pth",
}

num_classes = len(test_dataset.classes)
class_names = test_dataset.classes


def build_model(name):
    if name == "densenet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
    elif name == "densenet201":
        m = models.densenet201(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
    elif name == "efficientnetb4":
        m = models.efficientnet_b4(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif name == "resnet101":
        m = models.resnet101(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unknown model: {name}")
    return m.to(device)


def load_all_models():
    loaded = {}
    for name, path in model_weights.items():
        if not os.path.exists(path):
            print(f"  WARNING: checkpoint not found: {path}")
            continue
        print(f"  Loading {name}...")
        m = build_model(name)
        checkpoint = torch.load(path, map_location=device)
        state = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
        m.load_state_dict(state, strict=False)
        m.eval()
        loaded[name] = m
        print(f"  {name} loaded")
    return loaded


def predict(image_path, loaded_models):
    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    input_tensor = transform(image).unsqueeze(0).to(device)

    predictions = {}
    with torch.no_grad():
        for name, model in loaded_models.items():
            out = model(input_tensor)
            probs = torch.softmax(out, dim=1).cpu().numpy()[0]
            predictions[name] = probs
            pred = class_names[np.argmax(probs)]
            conf = np.max(probs)
            print(f"  {name}: {pred} ({conf:.3f})")

    # weighted ensemble using hardcoded F1 scores from your results
    weights = {"densenet121": 0.834, "densenet201": 0.886, "efficientnetb4": 0.820, "resnet101": 0.810}
    ensemble_probs = np.zeros(num_classes)
    total_w = 0
    for name, probs in predictions.items():
        w = weights.get(name, 1.0)
        ensemble_probs += w * probs
        total_w += w
    ensemble_probs /= total_w

    pred_class = class_names[np.argmax(ensemble_probs)]
    pred_conf = np.max(ensemble_probs)

    print(f"\n  ENSEMBLE: {pred_class} ({pred_conf:.3f})")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 7), constrained_layout=False)

    # Image
    axes[0].imshow(image)
    axes[0].set_title(f"Input:\n{os.path.basename(image_path)}", fontsize=10, pad=10)
    axes[0].axis('off')

    # Individual model confidence
    model_names = list(predictions.keys())
    confidences = [np.max(predictions[n]) for n in model_names]
    preds = [class_names[np.argmax(predictions[n])] for n in model_names]
    colors = ['skyblue', 'lightgreen', 'lightcoral', 'gold']
    bars = axes[1].bar(range(len(model_names)), confidences, color=colors[:len(model_names)], width=0.5)
    axes[1].set_title('Individual Model Confidence', fontsize=10, pad=10)
    axes[1].set_ylabel('Confidence')
    axes[1].set_ylim(0, 1.15)
    axes[1].set_xticks(range(len(model_names)))
    axes[1].set_xticklabels(model_names, rotation=30, ha='right', fontsize=10)
    axes[1].margins(x=0.05)
    for bar, conf, pred in zip(bars, confidences, preds):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                     f"{pred}\n{conf:.3f}", ha='center', va='bottom', fontsize=9)

    # Ensemble probabilities
    bars2 = axes[2].bar(range(num_classes), ensemble_probs, color=['green', 'orange', 'red'][:num_classes], width=0.5)
    axes[2].set_title(f'Ensemble Prediction:\n{pred_class} ({pred_conf:.3f})', fontsize=10, pad=10)
    axes[2].set_ylabel('Probability')
    axes[2].set_ylim(0, 1.15)
    axes[2].set_xticks(range(num_classes))
    axes[2].set_xticklabels(class_names, rotation=30, ha='right', fontsize=10)
    axes[2].margins(x=0.05)
    for i, prob in enumerate(ensemble_probs):
        axes[2].text(i, prob + 0.02, f'{prob:.3f}', ha='center', va='bottom', fontsize=9)

    fig.tight_layout(pad=3.5)
    fig.subplots_adjust(wspace=0.35, top=0.92)
    plt.show()

    return pred_class


def get_test_images():
    image_paths = []
    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    for cls in os.listdir(TEST_DIR):
        cls_dir = os.path.join(TEST_DIR, cls)
        if os.path.isdir(cls_dir):
            for f in os.listdir(cls_dir):
                if f.lower().endswith(exts):
                    image_paths.append({'path': os.path.join(cls_dir, f), 'class': cls})
    return image_paths


if __name__ == "__main__":
    print("\nField Potato Disease Classifier")
    print("=" * 40)
    print("Loading models...")
    loaded_models = load_all_models()

    if not loaded_models:
        print("No models loaded. Check model paths.")
        exit()

    test_images = get_test_images()

    while True:
        print("\nOptions:")
        print("1. Test a custom image (any path on your PC)")
        print("2. Test random samples from test set")
        print("3. Exit")

        choice = input("\nEnter choice (1-3): ").strip()

        if choice == "1":
            path = input("Enter full image path: ").strip().strip('"')
            if os.path.exists(path):
                predict(path, loaded_models)
            else:
                print("File not found.")

        elif choice == "2":
            n = input("How many random samples (default 3): ").strip()
            n = int(n) if n.isdigit() else 3
            samples = random.sample(test_images, min(n, len(test_images)))
            for i, img in enumerate(samples, 1):
                print(f"\n--- Sample {i}/{len(samples)} | True class: {img['class']} ---")
                result = predict(img['path'], loaded_models)
                if result:
                    status = "CORRECT" if result == img['class'] else "WRONG"
                    print(f"  Result: {status}")

        elif choice == "3":
            print("Goodbye!")
            break

        else:
            print("Invalid choice.")
