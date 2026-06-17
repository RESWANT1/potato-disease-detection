# Potato Disease Detection — Field Generalization via Transfer Learning

A deep learning research project that classifies potato leaf diseases from real-world field images using a 3-phase transfer learning and domain adaptation pipeline.

**Live Demo:**[https://potato-disease-detection-2jdteyaugntcexxazdjcxj.streamlit.app/]

---

## Overview

Most plant disease classifiers are trained on controlled lab-quality images (clean background, uniform lighting) but fail when deployed on real field photos. This project investigates how well models trained on lab data generalize to field conditions, and how domain adaptation improves performance.

**Classes:** Potato Healthy | Potato Early Blight | Potato Late Blight

---

## Pipeline

### Phase 1 — Source Pretraining (Tomato Lab)
Train 4 models on PlantVillage tomato disease images (8 classes, lab quality) using ImageNet pretrained weights.

### Phase 2 — Lab-to-Lab Adaptation (Potato Lab)
Few-shot fine-tune the Phase 1 models on potato lab images (3 classes). Tests cross-species domain shift.

### Phase 3 — Lab-to-Field Adaptation (Potato Field)
Fine-tune the Phase 2 models on real potato field images from PlantDoc. Tests real-world deployment readiness.

```
PlantVillage (Tomato, Lab)
        ↓  Phase 1
    Pretrained Models
        ↓  Phase 2
  Potato Lab Adaptation
        ↓  Phase 3
 Potato Field Adaptation
        ↓
   Ensemble Prediction
```

---

## Models

| Model | Parameters |
|---|---|
| DenseNet-121 | ~7M |
| DenseNet-201 | ~20M |
| EfficientNet-B4 | ~19M |
| ResNet-101 | ~44M |

All models use:
- ImageNet pretrained weights
- Final classification head replaced for target classes
- Adam optimizer, ReduceLROnPlateau scheduler
- WeightedRandomSampler for class imbalance
- Early stopping (patience = 7) on validation F1

---

## Results

### Phase 2 — Lab-to-Lab (Potato Lab Test Set)

| Ensemble | Accuracy | F1 |
|---|---|---|
| All 4 models | 99.39% | 0.994 |
| DenseNet-121 + DenseNet-201 | 99.19% | 0.992 |

### Phase 3 — Lab-to-Field (Potato Field Test Set)

#### Individual Models
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| DenseNet-121 | 84.21% | 0.854 | 0.842 | 0.834 |
| DenseNet-201 | **88.60%** | **0.887** | **0.886** | **0.886** |
| EfficientNet-B4 | 84.21% | 0.833 | 0.842 | 0.832 |
| ResNet-101 | 85.09% | 0.851 | 0.851 | 0.844 |

#### Best Ensemble (Field)
| Ensemble | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| DenseNet-121 + DenseNet-201 (weighted) | 88.60% | 0.888 | 0.886 | 0.883 |

---

## Datasets

| Dataset | Description |
|---|---|
| [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) | Lab-quality tomato & potato leaf images |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) | Real-world field plant disease images |

---

## Project Structure

```
UROP/
├── src/                        # Training scripts (all 3 phases)
├── models/
│   ├── plantvillagetomatotrained/   # Phase 1 checkpoints
│   ├── tomatolab-potatolab/         # Phase 2 checkpoints
│   └── potatolab-potatofield/       # Phase 3 checkpoints (final)
├── data/
│   ├── plantvillage/
│   └── plantdoc/
├── ensemble_field_adapted/     # Phase 3 evaluation results
├── ensemble_lab_TO_field/      # Phase 2 evaluation results
├── outputs/figures/            # Confusion matrices, accuracy plots, GradCAM
├── app.py                      # Streamlit web demo
├── eval_field_with_image_selection.py  # Interactive local evaluation script
├── final_model_test.py         # Full test set evaluation
└── requirements.txt
```

---

## GradCAM Visualizations

GradCAM heatmaps show which regions of the leaf each model focuses on for its prediction.

| DenseNet-121 | DenseNet-201 | EfficientNet-B4 | ResNet-101 |
|---|---|---|---|
| ![](visuals/gradcam/densenet121_gradcam.png) | ![](visuals/gradcam/densenet201_gradcam.png) | ![](visuals/gradcam/efficientnetb4_gradcam.png) | ![](visuals/gradcam/resnet101_gradcam.png) |

---

## Limitations

- **Late blight** is underrepresented in the field dataset (19 test images vs 73 healthy), leading to occasional misclassification
- Models are trained on potato leaves only — predictions on other plant species are unreliable
- Field image quality varies significantly; very low resolution or partially visible leaves may reduce accuracy

---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/potato-disease-detection.git
cd potato-disease-detection
pip install -r requirements.txt
```

Run the web demo locally:
```bash
streamlit run app.py
```

Run the interactive evaluation script:
```bash
python eval_field_with_image_selection.py
```

---

## Requirements

```
torch
torchvision
streamlit
numpy
pandas
scikit-learn
Pillow
matplotlib
```

---

## Acknowledgements

This project was conducted as part of the Undergraduate Research Opportunities Programme (UROP).
Datasets: PlantVillage, PlantDoc.
