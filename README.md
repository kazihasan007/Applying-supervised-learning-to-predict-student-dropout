# 🎓 Predicting Student Dropout with Supervised Learning

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189AB4?style=flat-square)
![TensorFlow](https://img.shields.io/badge/Keras-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)

> **When can an education provider reliably spot students who are about to drop out, while there's still time to help?**

## TL;DR
- Built **XGBoost** and **neural network** classifiers at **three stages** of the student journey for an international student pathway provider (Study Group case study).
- Predictive power rises as more data becomes available: **AUC ≈ 0.88** (application) → **≈ 0.91** (mid-course engagement) → **≈ 0.998** (late academic performance).
- **Recommendation:** use the **Stage 2 (mid-course)** model as the main early-warning trigger. It gives the best balance between accuracy and the time left to act.

## Business context
Dropout hits tuition revenue, partner-university relationships and student outcomes. A model is only useful if it flags risk **early enough to intervene**, so I built and compared one model per stage instead of a single model.

| Stage | Data available | Dropout rate |
|---|---|---|
| 1. Applicant | Demographics, course information | ≈ 15% |
| 2. Mid-course | + attendance / engagement | ≈ 15% |
| 3. Late-course | + module results | ≈ 7% |

## Approach
1. **Pre-processing pipeline**, the same for every stage so results can be compared: removed identifiers, high-cardinality (≥ 200 levels) and > 50%-missing columns; derived *Age* from date of birth; one-hot encoded nominal features.
2. **Stratified 80/20 train-test split**, with *dropout* as the positive class.
3. **Models:** baseline XGBoost → tuned XGBoost (GridSearchCV over learning rate, depth, n_estimators); baseline NN → tuned NN (neurons, activation, optimiser).
4. **Evaluation:** accuracy, precision, **recall**, **AUC** and confusion matrices on held-out data. Recall and AUC matter more than accuracy because of class imbalance.

## Results (held-out test set, XGBoost)

| Stage | Accuracy | Precision | Recall | AUC |
|---|---|---|---|---|
| 1. Applicant (tuned) | ~0.89 | ~0.70 | ~0.54 | **~0.887** |
| 2. Mid-course (tuned) | ~0.90 | ~0.70 | ~0.54 | **~0.905** |
| 3. Late-course (tuned) | 0.991 | 0.961 | 0.900 | **0.998** |

Neural networks reached comparable AUC (≈ 0.87–0.88 at Stages 1–2 after tuning) but XGBoost was more accurate and easier to interpret.

## Business recommendations
- **Stage 1:** light-touch segmentation and onboarding support for higher-risk applicant profiles.
- **Stage 2:** proactive outreach triggered by engagement signals. This is the **main intervention point**.
- **Stage 3:** intensive academic remediation and well-being support for students failing modules.

## Limitations & next steps
- Stage 1 recall (~0.54) means about half of eventual dropouts look like everyone else at application.
- Stage 3's near-perfect score partly reflects that failing modules is close to the outcome itself, so it's most useful for remediation, not early warning.
- Next: threshold tuning for higher recall, SHAP explanations per student, and probability calibration.

## Repository contents
| File | Description |
|---|---|
| `HOQUE_KAZI_CAM_C201_W6_Mini-project.pdf` | Full report with methodology, metrics, confusion matrices and recommendations |

---
*Part of the Cambridge Data Science Career Accelerator. See my [profile](https://github.com/kazihasan007) for more projects.*
