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

Frozen I-JEPA ViT-H. Train: knees labelled by gemma from the reports. Test: 58 expert-labelled knees.
Two training sizes, same test knees. All knees have images, one series per series type per knee.

| Head | 396 training knees (2,203 series) | 612 training knees (3,246 series) |
|---|---|---|
| Mean + logistic regression | 0.692 | 0.692 |
| XGBoost | 0.664 | 0.676 |
| Attention model (5 runs) | 0.659 ± 0.016 | 0.672 ± 0.012 |
| Random forest | 0.666 | 0.666 |

Per label: how many knees say "yes", and the AUC of each head on the 58 expert knees.

**396 training knees**

| Label | Train yes (of 396) | Test yes (of 58) | Mean + logistic regression | Attention model | Random forest | XGBoost |
|---|---|---|---|---|---|---|
| ACL | 60 | 24 | 0.638 | 0.579 | 0.640 | 0.609 |
| MCL | 51 | 9 | 0.612 | 0.592 | 0.542 | 0.533 |
| Medial Meniscus | 177 | 26 | 0.740 | 0.699 | 0.684 | 0.698 |
| Lateral Meniscus | 50 | 23 | 0.520 | 0.576 | 0.725 | 0.666 |
| Medial OA | 125 | 15 | 0.879 | 0.704 | 0.744 | 0.811 |
| Lateral OA | 77 | 11 | 0.656 | 0.608 | 0.673 | 0.625 |
| PF OA | 139 | 21 | 0.771 | 0.641 | 0.749 | 0.793 |
| Effusion | 224 | 35 | 0.764 | 0.829 | 0.677 | 0.732 |
| Synovitis | 83 | 27 | 0.677 | 0.759 | 0.701 | 0.703 |
| Baker's | 95 | 12 | 0.687 | 0.656 | 0.647 | 0.614 |
| Contusion | 80 | 19 | 0.664 | 0.615 | 0.548 | 0.551 |
| Fracture | 14 | 18 | 0.693 | 0.656 | 0.658 | 0.631 |
| **Mean** | | | 0.692 | 0.659 | 0.666 | 0.664 |

**612 training knees**

| Label | Train yes (of 612) | Test yes (of 58) | Mean + logistic regression | Attention model | Random forest | XGBoost |
|---|---|---|---|---|---|---|
| ACL | 100 | 24 | 0.676 | 0.598 | 0.625 | 0.591 |
| MCL | 79 | 9 | 0.628 | 0.641 | 0.590 | 0.642 |
| Medial Meniscus | 270 | 26 | 0.732 | 0.703 | 0.641 | 0.657 |
| Lateral Meniscus | 86 | 23 | 0.530 | 0.563 | 0.680 | 0.625 |
| Medial OA | 206 | 15 | 0.856 | 0.725 | 0.764 | 0.809 |
| Lateral OA | 128 | 11 | 0.636 | 0.665 | 0.691 | 0.681 |
| PF OA | 210 | 21 | 0.788 | 0.710 | 0.773 | 0.812 |
| Effusion | 354 | 35 | 0.804 | 0.834 | 0.707 | 0.701 |
| Synovitis | 123 | 27 | 0.639 | 0.727 | 0.707 | 0.699 |
| Baker's | 149 | 12 | 0.665 | 0.601 | 0.620 | 0.658 |
| Contusion | 137 | 19 | 0.672 | 0.686 | 0.575 | 0.605 |
| Fracture | 29 | 18 | 0.672 | 0.616 | 0.617 | 0.639 |
| **Mean** | | | 0.692 | 0.672 | 0.666 | 0.676 |

- Going from 396 to 612 training knees did not change the mean + logistic regression score.

## 4. Fine-tuning I-JEPA on LLM labels (`finetune_ijepa.ipynb`)

Same data as the 612-knee run in section 3: 612 gemma-labelled training knees, 58 expert test knees, 3,246 series (109,074 slices).
The last 4 of the 32 I-JEPA layers (79M weights) are trained together with a linear head. 6 epochs, 12 random slices
per series in each training step, about 7 minutes per epoch on an RTX 4070 SUPER.

| Epoch | Training loss | Mean AUC on the expert knees |
|---|---|---|
| 1 (only the head is trained) | 0.529 | 0.592 |
| 2 | 0.494 | 0.676 |
| 3 | 0.472 | 0.700 |
| 4 | 0.450 | 0.708 |
| 5 | 0.432 | 0.721 |
| 6 | 0.414 | 0.729 |

Per label after epoch 6, next to the best frozen head trained on the same 612 knees:

| Label | Frozen, mean + logistic regression | Fine-tuned, epoch 6 |
|---|---|---|
| ACL | 0.676 | 0.659 |
| MCL | 0.628 | 0.571 |
| Medial Meniscus | 0.732 | 0.713 |
| Lateral Meniscus | 0.530 | 0.750 |
| Medial OA | 0.856 | 0.859 |
| Lateral OA | 0.636 | 0.797 |
| PF OA | 0.788 | 0.725 |
| Effusion | 0.804 | 0.751 |
| Synovitis | 0.639 | 0.737 |
| Baker's | 0.665 | 0.783 |
| Contusion | 0.672 | 0.676 |
| Fracture | 0.672 | 0.722 |
| **Mean** | 0.692 | 0.729 |

- The score was still rising after epoch 6. The epochs were scored on the test knees, so do not pick the best epoch from this table.

### 1,971 training knees

Same settings, more data: 1,971 gemma-labelled training knees, the same 58 expert test knees, 9,826 series (327,467 slices,
16.4 GB in memory). About 17 minutes per epoch, GPU memory peak 7.7 GB.

| Epoch | Training loss | Mean AUC on the expert knees | Same epoch with 612 knees |
|---|---|---|---|
| 1 (only the head is trained) | 0.520 | 0.655 | 0.592 |
| 2 | 0.484 | 0.709 | 0.676 |
| 3 | 0.452 | 0.752 | 0.700 |
| 4 | 0.431 | 0.760 | 0.708 |
| 5 | 0.411 | 0.769 | 0.721 |
| 6 | 0.388 | 0.762 | 0.729 |

Per label after epoch 6:

| Label | 612 knees, epoch 6 | 1,971 knees, epoch 6 |
|---|---|---|
| ACL | 0.659 | 0.691 |
| MCL | 0.571 | 0.644 |
| Medial Meniscus | 0.713 | 0.683 |
| Lateral Meniscus | 0.750 | 0.733 |
| Medial OA | 0.859 | 0.921 |
| Lateral OA | 0.797 | 0.805 |
| PF OA | 0.725 | 0.759 |
| Effusion | 0.751 | 0.910 |
| Synovitis | 0.737 | 0.732 |
| Baker's | 0.783 | 0.759 |
| Contusion | 0.676 | 0.802 |
| Fracture | 0.722 | 0.708 |
| **Mean** | 0.729 | 0.762 |

- With 1,971 knees the score stopped rising after epoch 5, while the training loss kept falling.

## 5. 1,971 training knees, precomputed embeddings (`train_on_full_embeddings.ipynb`)

Frozen I-JEPA ViT-H, slice embeddings taken from the Kaggle run over the whole dataset (no images used locally).
Train: 1,971 knees labelled by gemma. Test: the same 58 expert-labelled knees. 9,826 series, 330,346 slices.
One series per series type per knee; if a knee has two of a type, the one listed later in `train_series.csv` is used
(sections 3–4 used the one with the higher SeriesNumber, which differs for about 8% of the series).

| Head | Mean AUC |
|---|---|
| Mean + logistic regression | 0.748 |
| Attention model (5 runs: 0.710, 0.718, 0.713, 0.740, 0.761) | 0.728 ± 0.022 |

| Label | Train yes (of 1,971) | Test yes (of 58) | Mean + logistic regression | Attention model |
|---|---|---|---|---|
| ACL | 325 | 24 | 0.663 | 0.653 |
| MCL | 238 | 9 | 0.694 | 0.593 |
| Medial Meniscus | 831 | 26 | 0.707 | 0.710 |
| Lateral Meniscus | 306 | 23 | 0.678 | 0.726 |
| Medial OA | 670 | 15 | 0.902 | 0.870 |
| Lateral OA | 385 | 11 | 0.791 | 0.789 |
| PF OA | 697 | 21 | 0.763 | 0.701 |
| Effusion | 1,164 | 35 | 0.865 | 0.901 |
| Synovitis | 420 | 27 | 0.691 | 0.726 |
| Baker's | 520 | 12 | 0.837 | 0.660 |
| Contusion | 453 | 19 | 0.776 | 0.762 |
| Fracture | 115 | 18 | 0.607 | 0.651 |
| **Mean** | | | 0.748 | 0.728 |

Frozen I-JEPA by number of training knees (mean AUC on the 58 expert knees):

| Training knees | Mean + logistic regression | Attention model |
|---|---|---|
| 396 | 0.692 | 0.659 ± 0.016 |
| 612 | 0.692 | 0.672 ± 0.012 |
| 1,971 | 0.748 | 0.728 ± 0.022 |

Sections 1–2 and sections 3–5 use different test knees and different training sizes, so compare them only roughly.
The 58 test knees are few (9 to 35 "yes" per label): single-label AUCs are very noisy, and differences of a few
points in the mean are within the noise.
