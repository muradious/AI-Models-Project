# Fairness audit summary (test set, frozen models)

## 1. Selection-rate ratio (lowest / highest group; four-fifths rule = 0.80)

A perfect model reproduces the ratio of the actual default rates; below it = more disparate than the data.

| attribute   | variant   |   actual default rates |    LR |    DT |   LDA |    RF |   SVM |   MLP |
|:------------|:----------|-----------------------:|------:|------:|------:|------:|------:|------:|
| SEX         | full      |                  0.847 | 0.765 | 0.9   | 0.795 | 0.853 | 0.903 | 0.744 |
| SEX         | unaware   |                  0.847 | 0.923 | 0.9   | 0.929 | 0.883 | 0.922 | 0.885 |
| AGE_GROUP   | full      |                  0.793 | 0.674 | 0.86  | 0.697 | 0.838 | 0.846 | 0.726 |
| AGE_GROUP   | unaware   |                  0.793 | 0.773 | 0.86  | 0.77  | 0.832 | 0.851 | 0.804 |
| EDUCATION   | full      |                  0.681 | 0.655 | 0.672 | 0.624 | 0.66  | 0.778 | 0.715 |
| EDUCATION   | unaware   |                  0.681 | 0.698 | 0.672 | 0.691 | 0.645 | 0.74  | 0.683 |
| MARRIAGE    | full      |                  0.849 | 0.712 | 0.968 | 0.739 | 0.937 | 0.939 | 0.846 |
| MARRIAGE    | unaware   |                  0.849 | 0.711 | 0.968 | 0.703 | 0.964 | 0.967 | 0.882 |

## 2. Gaps in percentage points (* = 95% bootstrap interval excludes 0)

### SEX: male - female (actual default-rate gap +3.7 pp)

| metric         | variant   | LR    | DT    | LDA   | RF    | SVM   | MLP   |
|:---------------|:----------|:------|:------|:------|:------|:------|:------|
| selection_rate | full      | +5.3* | +2.4* | +4.3* | +3.7* | +2.6* | +7.9* |
| selection_rate | unaware   | +1.6  | +2.4* | +1.5  | +3.0* | +2.0  | +3.2* |
| FPR            | full      | +4.4* | +2.1* | +3.7* | +3.7* | +2.1  | +7.6* |
| FPR            | unaware   | +1.3  | +2.1* | +0.9  | +3.0* | +1.2  | +2.7* |
| TPR            | full      | +2.4  | -2.8  | +0.9  | -2.7  | -1.9  | +2.5  |
| TPR            | unaware   | -3.0  | -2.8  | -2.1  | -3.5  | -2.0  | -1.6  |
| AUC            | full      | -1.8  | -3.4* | -1.8  | -3.5* | -1.7  | -2.3  |
| AUC            | unaware   | -1.7  | -3.4* | -1.8  | -3.6* | -2.3  | -2.6  |

### AGE_GROUP: 45+ - 30-44 (actual gap +5.5 pp)

| metric         | variant   | LR     | DT    | LDA   | RF    | SVM   | MLP    |
|:---------------|:----------|:-------|:------|:------|:------|:------|:-------|
| selection_rate | full      | +8.2*  | +2.5  | +7.1* | +4.1* | +4.3* | +8.8*  |
| selection_rate | unaware   | +5.2*  | +2.5  | +5.4* | +3.4* | +3.4* | +5.7*  |
| FPR            | full      | +4.7*  | -2.1  | +3.9* | -0.2  | +0.1  | +4.8*  |
| FPR            | unaware   | +1.5   | -2.1  | +1.8  | -0.8  | -1.0  | +1.2   |
| TPR            | full      | +11.4* | +7.7* | +9.4* | +8.3* | +8.3* | +12.4* |
| TPR            | unaware   | +9.0*  | +7.7* | +8.6* | +7.5* | +8.0* | +10.6* |
| AUC            | full      | +4.9*  | +5.5* | +4.7* | +3.4  | +3.7  | +4.7*  |
| AUC            | unaware   | +4.9*  | +5.5* | +4.7* | +3.5  | +4.0* | +4.8*  |

### AGE_GROUP: <30 - 30-44 (actual gap +0.8 pp)

| metric         | variant   | LR    | DT    | LDA   | RF    | SVM   | MLP   |
|:---------------|:----------|:------|:------|:------|:------|:------|:------|
| selection_rate | full      | +2.1  | +3.4* | +2.6* | +3.4* | +3.4* | +3.8* |
| selection_rate | unaware   | +3.1* | +3.4* | +3.6* | +4.3* | +3.8* | +4.8* |
| FPR            | full      | +1.2  | +3.0* | +1.6  | +2.9* | +2.8* | +3.0* |
| FPR            | unaware   | +2.3* | +3.0* | +2.8* | +3.7* | +3.2* | +4.2* |
| TPR            | full      | +3.9  | +3.4  | +4.8  | +3.8  | +4.5  | +5.0  |
| TPR            | unaware   | +4.9  | +3.4  | +5.4  | +5.3  | +4.9  | +5.2  |

## 3. Proxies (training set, 5-fold CV)

| target       | features                               |   n_features |   cv_auc |   cv_auc_std |   balanced_accuracy |   chance_balanced_accuracy |
|:-------------|:---------------------------------------|-------------:|---------:|-------------:|--------------------:|---------------------------:|
| SEX (female) | all 21 features the unaware models see |           21 |    0.605 |        0.006 |               0.554 |                      0.5   |
| SEX (female) | MARRIAGE + EDUCATION only              |            2 |    0.545 |        0.007 |               0.501 |                      0.5   |
| SEX (female) | 19 financial features only             |           19 |    0.602 |        0.004 |               0.551 |                      0.5   |
| AGE_GROUP    | all 21 features the unaware models see |           21 |    0.739 |        0.006 |               0.495 |                      0.333 |
| AGE_GROUP    | MARRIAGE + EDUCATION only              |            2 |    0.704 |        0.004 |               0.466 |                      0.333 |
| AGE_GROUP    | 19 financial features only             |           19 |    0.614 |        0.003 |               0.402 |                      0.333 |

| feature   | protected      |   cramers_v |
|:----------|:---------------|------------:|
| MARRIAGE  | SEX            |       0.033 |
| MARRIAGE  | AGE_GROUP      |       0.324 |
| EDUCATION | SEX            |       0.025 |
| EDUCATION | AGE_GROUP      |       0.16  |
| LIMIT_BAL | AGE (Spearman) |       0.188 |
| PAY_0     | AGE (Spearman) |      -0.065 |
| BILL_AMT1 | AGE (Spearman) |       0.004 |
| PAY_AMT1  | AGE (Spearman) |       0.03  |

## 4. How strongly each model's score depends on sex and age (test)

AUC of P(default) for telling female from male (0.5 = no dependence) and 45+ from the rest; compare with the actual outcome's own dependence in the first row.

| variant                    | model   |   auc_score_vs_female |   auc_score_vs_45plus |   spearman_score_vs_age |
|:---------------------------|:--------|----------------------:|----------------------:|------------------------:|
| actual outcome (reference) | -       |                 0.481 |                 0.526 |                   0.025 |
| full                       | logreg  |                 0.432 |                 0.561 |                   0.013 |
| full                       | tree    |                 0.476 |                 0.515 |                  -0.038 |
| full                       | lda     |                 0.43  |                 0.562 |                   0.012 |
| full                       | rf      |                 0.467 |                 0.544 |                  -0.007 |
| full                       | svm     |                 0.455 |                 0.539 |                  -0.002 |
| full                       | mlp     |                 0.449 |                 0.553 |                   0.02  |
| unaware                    | logreg  |                 0.476 |                 0.526 |                  -0.043 |
| unaware                    | tree    |                 0.476 |                 0.515 |                  -0.038 |
| unaware                    | lda     |                 0.476 |                 0.527 |                  -0.044 |
| unaware                    | rf      |                 0.476 |                 0.536 |                  -0.017 |
| unaware                    | svm     |                 0.479 |                 0.525 |                  -0.021 |
| unaware                    | mlp     |                 0.477 |                 0.539 |                   0.005 |

