# Model Card — Graphene HRTEM Quality Classifier

## Model description

**Architecture:** EfficientNet-B0 pretrained on ImageNet-1k  
**Task:** Binary classification — graphene HRTEM image quality (good / defective)  
**Framework:** PyTorch + timm  
**Training environment:** Google Colab T4 GPU  

---

## Training data

| Property | Value |
|----------|-------|
| Source | CSIR Institute TEM analysis |
| Total training images | 22 HRTEM images |
| Input size | 224 × 224 px |
| Channels | Grayscale stacked to 3-channel RGB |
| Good samples | ~17 |
| Defective samples | ~5 |
| Outlier excluded | Rio16_9005.jpg — nanoribbon morphology |

---

## Training configuration

| Hyperparameter | Value |
|----------------|-------|
| Backbone | EfficientNet-B0 (frozen except last 2 blocks) |
| Batch size | 4 |
| Optimizer | AdamW |
| Learning rate | 2e-4 |
| Weight decay | 1e-4 |
| LR scheduler | CosineAnnealingLR |
| Max epochs | 40 |
| Early stopping | Patience = 8 |
| Loss function | CrossEntropyLoss with class weights |
| Evaluation | 5-fold stratified cross validation |

---

## Data augmentation (training only)

- RandomHorizontalFlip (p=0.5)
- RandomVerticalFlip (p=0.5)
- RandomRotation ±180° — TEM images have no preferred orientation
- ColorJitter brightness=0.3, contrast=0.3
- GaussianBlur σ=0.1–1.0

---

## Explainability

Grad-CAM visualizations were generated for every HRTEM image. The model's attention correctly focuses on lattice fringe regions in high-quality images, which confirms it has learned crystallographically meaningful features rather than image artifacts or background noise.

---

## Intended use

- Automated quality screening of HRTEM images from joule-heating graphene synthesis batches
- Flagging images that warrant closer expert review
- Identifying high-quality samples for follow-up Raman spectroscopy

---

## Out-of-scope use

- Not validated on TEM images from other synthesis methods without retraining
- Not a replacement for Raman D/G ratio measurement
- Not validated on Survey TEM or SAED images — different domain entirely

---

## Limitations

1. **Small training set** — 22 images. Metrics have high variance across folds. Production use requires 500+ images minimum.
2. **Single annotator** — quality labels assigned by one person. No inter-rater reliability score. Ground truth should ideally be Raman D/G ratio.
3. **Class imbalance** — ~84% good vs ~16% defective. Weighted loss applied but the model may still lean toward predicting good.
4. **Domain specificity** — trained only on CSIR HRTEM images from two synthesis batches (84xx and 90xx). Performance on other batches or instruments is unknown.

---

## Ethical considerations

This model is used for materials quality characterization in a manufacturing context. A false positive (defective classified as good) could result in poor quality graphene passing quality control. Human expert review is recommended before any production decision based on model output alone.

---

## Future work

- Scale dataset to 500+ images with Raman D/G ratio as objective ground truth
- Self-supervised pretraining on unlabeled TEM data before fine-tuning
- Multi-modal fusion: combine HRTEM features with SAED crystallinity index
- Active learning loop to continuously improve with each new synthesis batch
```

---