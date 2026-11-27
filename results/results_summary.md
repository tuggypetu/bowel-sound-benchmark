# Benchmark results (125 runs)

## Table 1. Frame F1 by protocol (threshold tuned on validation clips)

| Model | Official (3 seeds) | Random 85/15 (3 seeds) | LOSO pooled [95% CI] | LOSO median per subject (IQR) | Gap official − LOSO | Gap random − LOSO |
|---|---|---|---|---|---|---|
| CRNN (Ficek) | 0.703 ± 0.021 | 0.734 ± 0.002 | 0.453 [0.300, 0.715] | 0.636 (0.494–0.738) | +0.250 | +0.280 |
| CDNN (Ficek) | 0.699 ± 0.005 | 0.710 ± 0.015 | 0.514 [0.399, 0.678] | 0.609 (0.547–0.693) | +0.186 | +0.196 |
| CWT-CNN (Celik) | 0.728 ± 0.015 | 0.725 ± 0.018 | 0.451 [0.274, 0.674] | 0.599 (0.520–0.718) | +0.277 | +0.274 |
| HuBERT + head | 0.717 ± 0.013 | 0.736 ± 0.014 | 0.561 [0.504, 0.679] | 0.620 (0.485–0.709) | +0.156 | +0.175 |
| CWT-CNN, overlap framing | 0.947 ± 0.005 | 0.956 ± 0.004 | 0.838 | – | +0.109 | +0.118 |
| CWT-CNN, overlap framing, batch 16 | 0.950 | – | – | – | – | – |

## Table 2. Further metrics (mean over runs; LOSO pooled over held-out subjects)

| Model | Protocol | Precision | Sensitivity | Specificity | AUC | AP | Event F1 @50 ms | Event F1 @100 ms | Event F1 onset+offset @100 ms |
|---|---|---|---|---|---|---|---|---|---|
| CRNN (Ficek) | official | 0.684 ± 0.040 | 0.725 ± 0.026 | 0.9758 ± 0.0048 | 0.964 ± 0.002 | 0.762 ± 0.021 | 0.673 ± 0.019 | 0.684 ± 0.016 | 0.677 ± 0.016 |
| CRNN (Ficek) | random | 0.784 ± 0.025 | 0.690 ± 0.021 | 0.9841 ± 0.0015 | 0.956 ± 0.013 | 0.800 ± 0.008 | 0.703 ± 0.012 | 0.713 ± 0.012 | 0.705 ± 0.015 |
| CRNN (Ficek) | loso | 0.441 | 0.466 | 0.9437 | 0.963 (median) | 0.779 (median) | 0.605 ± 0.151 | 0.611 ± 0.153 | 0.606 ± 0.153 |
| CDNN (Ficek) | official | 0.724 ± 0.031 | 0.678 ± 0.028 | 0.9813 ± 0.0035 | 0.954 ± 0.001 | 0.755 ± 0.009 | 0.657 ± 0.010 | 0.672 ± 0.011 | 0.666 ± 0.012 |
| CDNN (Ficek) | random | 0.763 ± 0.075 | 0.670 ± 0.052 | 0.9822 ± 0.0067 | 0.953 ± 0.007 | 0.788 ± 0.013 | 0.688 ± 0.031 | 0.700 ± 0.026 | 0.690 ± 0.028 |
| CDNN (Ficek) | loso | 0.535 | 0.494 | 0.9589 | 0.949 (median) | 0.754 (median) | 0.598 ± 0.154 | 0.606 ± 0.150 | 0.601 ± 0.150 |
| CWT-CNN (Celik) | official | 0.726 ± 0.043 | 0.732 ± 0.028 | 0.9799 ± 0.0052 | 0.975 ± 0.003 | 0.796 ± 0.014 | 0.704 ± 0.008 | 0.714 ± 0.010 | 0.708 ± 0.011 |
| CWT-CNN (Celik) | random | 0.773 ± 0.006 | 0.683 ± 0.031 | 0.9832 ± 0.0013 | 0.953 ± 0.008 | 0.794 ± 0.020 | 0.722 ± 0.021 | 0.733 ± 0.019 | 0.726 ± 0.020 |
| CWT-CNN (Celik) | loso | 0.411 | 0.499 | 0.9318 | 0.950 (median) | 0.735 (median) | 0.634 ± 0.091 | 0.642 ± 0.088 | 0.634 ± 0.091 |
| HuBERT + head | official | 0.734 ± 0.068 | 0.706 ± 0.043 | 0.9810 ± 0.0078 | 0.973 ± 0.004 | 0.796 ± 0.014 | 0.693 ± 0.030 | 0.703 ± 0.027 | 0.694 ± 0.034 |
| HuBERT + head | random | 0.758 ± 0.014 | 0.716 ± 0.038 | 0.9807 ± 0.0027 | 0.969 ± 0.013 | 0.815 ± 0.017 | 0.718 ± 0.008 | 0.730 ± 0.011 | 0.721 ± 0.013 |
| HuBERT + head | loso | 0.650 | 0.494 | 0.9746 | 0.958 (median) | 0.719 (median) | 0.624 ± 0.115 | 0.629 ± 0.117 | 0.621 ± 0.122 |
| CWT-CNN, overlap framing | official | 0.946 ± 0.005 | 0.948 ± 0.007 | 0.9927 ± 0.0007 | 0.998 ± 0.000 | 0.989 ± 0.002 | – | – | – |
| CWT-CNN, overlap framing | random | 0.951 ± 0.012 | 0.961 ± 0.007 | 0.9922 ± 0.0011 | 0.999 ± 0.000 | 0.993 ± 0.001 | – | – | – |
| CWT-CNN, overlap framing | loso | 0.943 | 0.755 | 0.9916 | 0.998 (median) | 0.987 (median) | – | – | – |
| CWT-CNN, overlap framing, batch 16 | official | 0.947 | 0.952 | 0.9928 | 0.999 | 0.990 | – | – | – |

## Table 3. Original official split (all 19 letters, 1 seed): test clips whose duplicate copy (subjects b/q) is in training

| Model | F1, copy in training | F1, no copy | Difference |
|---|---|---|---|
| CRNN (Ficek) | 0.862 | 0.724 | +0.138 |
| CDNN (Ficek) | 0.762 | 0.690 | +0.072 |
| CWT-CNN (Celik) | 0.891 | 0.744 | +0.147 |
| HuBERT + head | 0.892 | 0.720 | +0.172 |

## Table 4. Celik protocol ablation: label-dependent overlap framing × post-processing

| Framing | Post-processing | Official F1 | Random F1 | LOSO F1 (pooled) | Official AUC |
|---|---|---|---|---|---|
| uniform 10 ms | none | 0.728 ± 0.015 | 0.725 ± 0.018 | 0.451 | 0.975 ± 0.003 |
| uniform 10 ms | celik | 0.722 ± 0.016 | 0.714 ± 0.012 | 0.416 | 0.975 ± 0.003 |
| overlap in events (Celik) | none | 0.947 ± 0.005 | 0.956 ± 0.004 | 0.838 | 0.998 ± 0.000 |
| overlap in events (Celik) | celik | 0.947 ± 0.005 | 0.956 ± 0.004 | 0.833 | 0.998 ± 0.000 |

Faithful batch-16 reproduction (official split): F1 0.950, 0.950 (post-processing: none, celik).

## Table 5. LOSO per-subject F1, paired Wilcoxon tests (Holm-corrected)

Reference model: HuBERT + head

| Model | Median diff vs reference | Subjects | p (raw) | p (Holm) |
|---|---|---|---|---|
| CRNN (Ficek) | +0.014 | 18 | 0.4683 | 1.0000 |
| CDNN (Ficek) | +0.002 | 18 | 0.7987 | 1.0000 |
| CWT-CNN (Celik) | -0.001 | 18 | 0.8650 | 1.0000 |

## Table 6. Per-subject agreement with annotations under LOSO (detector vs annotation)

| Model | Subjects | Rate ICC(2,1) | Rate bias [LoA] (events/min) | Rate Spearman | Duration ICC(2,1) | Duration bias [LoA] (ms) |
|---|---|---|---|---|---|---|
| CRNN (Ficek) | 18 (all) | 0.618 | -81.8 [-398.5, +234.9] | 0.598 | 0.013 | +14.8 [-25.2, +54.8] |
| CRNN (Ficek) | 12 (≥10 clips) | 0.656 | -8.8 [-124.3, +106.7] | 0.517 | -0.040 | +13.4 [-33.7, +60.5] |
| CDNN (Ficek) | 18 (all) | 0.630 | -75.7 [-391.0, +239.6] | 0.581 | 0.108 | +12.2 [-17.4, +41.9] |
| CDNN (Ficek) | 12 (≥10 clips) | 0.631 | -4.5 [-127.2, +118.2] | 0.399 | 0.095 | +10.4 [-23.8, +44.6] |
| CWT-CNN (Celik) | 18 (all) | 0.585 | -85.2 [-410.2, +239.8] | 0.783 | 0.015 | +23.6 [-32.7, +79.9] |
| CWT-CNN (Celik) | 12 (≥10 clips) | 0.741 | -12.7 [-107.9, +82.6] | 0.685 | -0.009 | +22.2 [-44.0, +88.4] |
| HuBERT + head | 18 (all) | 0.428 | -106.3 [-479.5, +266.8] | 0.719 | 0.031 | +22.4 [-19.0, +63.9] |
| HuBERT + head | 12 (≥10 clips) | 0.617 | -30.5 [-133.1, +72.0] | 0.608 | 0.128 | +17.3 [-12.5, +47.1] |