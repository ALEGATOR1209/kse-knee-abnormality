# Results so far

All numbers are mean AUC over the 12 labels. 0.5 = random guessing.

## 1. 46 expert-labelled knees, cross-validation (`compare_encoders.ipynb`)

Frozen encoders, dev set only. Train and test on the 46 labelled train + val knees,
5 folds x 10 repeats. Spread between repeats: about ±0.02.

| Encoder | Mean + logistic regression | Attention model |
|---|---|---|
| V-JEPA 2 ViT-L | 0.503 | 0.445 |
| I-JEPA ViT-H | 0.565 | 0.482 |
| DINOv3 ViT-B | 0.537 | 0.527 |
| RAD-DINO | 0.547 | 0.568 |
| RadImageNet ResNet50 | 0.525 | 0.542 |
| RAD-DINO knee (continued DINO training on dev slices, 10 epochs) | 0.559 | not run |
| I-JEPA knee (continued I-JEPA training on dev slices, last 4 layers, 5 epochs) | 0.541 | not run |

- Mean = mean over slices, then mean over series.
- An earlier baseline that put the 6 series types side by side (6,144 numbers) gave DINOv3 0.549 and V-JEPA 2 0.483.
- Neither continued-pretraining run changed the score by more than the noise.

## 2. Same 46 knees, earlier setup (`images.ipynb`)

16 slices spread over each series instead of all slices.

| Approach | Mean AUC |
|---|---|
| V-JEPA 2, linear head | 0.530 ± 0.018 |
| V-JEPA 2, series attention | 0.514 |
| V-JEPA 2, slice attention | 0.514 ± 0.029 |
| DINO, linear head | 0.558 ± 0.014 |
| DINO, slice attention | 0.528 ± 0.022 |
| V-JEPA 2 adapted (self-supervised on dev), linear head | 0.520 ± 0.026 |
| V-JEPA 2 adapted, slice attention | 0.509 ± 0.027 |

## 3. Trained on LLM labels, tested on the 58 expert knees (`train_llm_labels.ipynb`)

Frozen I-JEPA ViT-H. Train: 396 knees labelled by gemma from the reports. Test: 58 expert-labelled knees.

| Head | Mean AUC |
|---|---|
| Mean + logistic regression | 0.692 |
| Random forest | 0.666 |
| XGBoost | 0.664 |
| Attention model | 0.659 ± 0.016 (5 runs) |

Sections 1–2 and section 3 use different test knees and different training sizes, so compare them only roughly.
