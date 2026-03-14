# Graphene Quality Analysis — TEM Image Pipeline

During my work on joule-heating graphene synthesis, I had 37 TEM images from a CSIR characterization session and wanted to see if I could extract something quantitative from them rather than just eyeballing quality manually.

This ended up becoming a full multi-modal analysis pipeline — three different image types, three different analysis methods, and a transfer learning model with Grad-CAM explainability on the HRTEM subset.

---

## What the data actually looks like

The 37 images came from two synthesis batches (84xx and 90xx) and split into three completely different modalities once I looked at them carefully:

| Modality | Count | Scale | What it captures |
|----------|-------|-------|-----------------|
| HRTEM | 23 | 10–20 nm | Lattice fringe ordering, layer structure |
| Survey TEM | 8 | 50–500 nm | Particle dispersion and aggregation |
| SAED | 4 | 10 1/nm | Diffraction rings — crystallinity confirmation |

One image (Rio16_9005) turned out to be a nanoribbon at 500nm — completely different morphology from everything else. I flagged it during EDA and excluded it from training.

![Dataset overview](assets/grid_hrtem.png)
*HRTEM images used for model training. Green border = good quality, red = defective.*

---

## Approach

With only 22 HRTEM images available for training, a CNN trained from scratch was never going to work. So the approach was:

1. **Survey images** → OpenCV-based aggregation scoring (classical CV, no labels needed)
2. **SAED images** → radial intensity profile + peak FWHM → crystallinity index (signal processing)
3. **HRTEM images** → EfficientNet-B0 fine-tuned with weighted loss + Grad-CAM

This way each modality gets the right tool for what it can actually support, rather than forcing everything through one model.

---

## Class distribution

![Class distribution](assets/class_distribution.png)

The dataset is imbalanced — around 84% good, 16% defective. I used weighted CrossEntropyLoss during training to compensate.

---

## SAED crystallinity analysis

Rather than trying to classify the 4 SAED diffraction patterns, I extracted a quantitative crystallinity index by computing the radial intensity profile from the beam center outward and measuring peak sharpness (height / FWHM). Sharp narrow rings mean large crystalline domains. Broad diffuse halos mean amorphous carbon.

![SAED analysis](assets/saed_detail.png)

![Crystallinity index](assets/crystallinity_summary.png)

---

## HRTEM model — EfficientNet-B0 + Grad-CAM

**Architecture decisions:**
- EfficientNet-B0 pretrained on ImageNet, backbone frozen except last 2 blocks
- Heavy augmentation: random rotation ±180°, flips, brightness jitter, Gaussian blur
- 5-fold stratified cross validation
- Early stopping (patience = 8 epochs)
- AdamW optimizer with cosine annealing

**Results:**

| Metric | Value |
|--------|-------|
| Mean CV Accuracy | [fill after running] |
| Mean CV F1 | [fill after running] |
| OOF Accuracy | [fill after running] |

The most important validation isn't the accuracy number — it's whether the model is looking at the right things. Grad-CAM answers that.

---

## Grad-CAM — is the model actually learning something useful?

![Grad-CAM results](assets/gradcam_hero.png)

The heatmaps show the model focuses on lattice fringe regions in high-quality HRTEM images — which is exactly what a domain expert would look at. In defective images, attention disperses across the background. This gives some confidence that the model has picked up on crystallographic features rather than image artifacts.

![All Grad-CAM](assets/gradcam_all_images.png)

---

## Batch comparison — 84xx vs 90xx

The two synthesis batches showed noticeably different quality distributions:

![Batch comparison](assets/batch_comparison.png)

The 84xx batch had higher mean quality scores and more Moiré fringe patterns (indicator of true few-layer graphene). This kind of batch-level feedback is exactly the kind of thing that could close the loop back to synthesis parameters.

---

## Final dashboard

![Final dashboard](assets/final_dashboard.png)

---

## Limitations — being honest about what this is

This is a proof-of-concept, not a production system:

- 22 training images is genuinely too few for reliable deep learning. The CV metrics have high variance across folds.
- Labels came from one person (me) reviewing the images. There's no inter-rater reliability check. The gold standard for graphene quality is Raman D/G ratio, which I didn't have access to for this dataset.
- The SAED ring analysis is heuristic — it would need a calibrated pixel-to-nm scale factor for precise d-spacing measurement.
- The three modalities are analyzed separately. A proper fusion model would be a natural next step.

With 500+ images and Raman correlation data, the HRTEM model would be worth taking seriously. With 22, it demonstrates feasibility.

---

## What I'd do differently with more data

- Self-supervised pretraining on unlabeled TEM images (DINO or MAE) before fine-tuning
- Active learning loop — model flags uncertain images for expert review each batch
- Correlate predictions with Raman D/G ratio as objective ground truth
- Integrate synthesis parameters (current, duration, temperature) to build a process→quality model

---

## Running it

Everything runs on Google Colab free tier (T4 GPU). Mount your Drive, put images in the path the notebooks expect, run 01 → 02 → 03 → 04 in order.
```bash
pip install -r requirements.txt
```

Notebooks save all outputs automatically to Drive.

---

## Stack

Python · PyTorch · timm · OpenCV · scikit-learn · scipy · matplotlib · Google Colab