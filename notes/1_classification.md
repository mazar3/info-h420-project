# Study notes — Section 1: Classification

These notes cover the basics you need for the Section 1 oral presentation and the questions that follow. The code is in `notebooks/1_classification.ipynb` and `notebooks/common.py`. The report covers this material in Chapter 1.

## 1. What are we studying?

### The Adult dataset

The **Adult** dataset, also called *Census Income*, comes from the 1994 U.S. census. Becker and Kohavi published it in the **UCI Machine Learning Repository**. It is a widely used benchmark for testing models and is now also used to study **fairness**.

- 32,561 rows, each representing one person.
- 14 **features**, including age, employer type (**Workclass**), education level (**Education**), job (**Occupation**), household relationship (**Relationship**), race (**Race**), sex (**Sex**), capital gains and losses (**Capital Gain**, **Capital Loss**), weekly working hours (**Hours per week**), and country of origin (**Country**).
- One **label** indicating whether annual income is above $50,000 (`>50K`) or at or below that threshold (`<=50K`).

### The task of supervised binary classification

- **Supervised learning** uses examples for which the correct answer, or label, is already known.
- **Classification** predicts a category. Predicting a continuous number is a regression task.
- **Binary** means there are two classes. We call `>50K` the **positive class** (coded as 1) and `<=50K` the **negative class** (coded as 0).

The model takes a person's features and returns the **probability** that the person belongs to the positive class. If this probability exceeds the **decision threshold**, set to 0.5 here, it predicts `>50K`.

Throughout the project, we call this model **“the classifier.”** The other sections (sustainability, fairness, privacy, and explainability) study it or compare it with variants. This section establishes the reference model.

## 2. Preprocessing

**Preprocessing** prepares the raw data for the model. We use the approach from the course's explainability lab. The code in `common.py` handles the whole process through one function, `load_data()`, so every section uses exactly the same data.

1. **Dropped columns.**
   - `fnlwgt` is a census sampling weight that tells us how many people each row represents. It is a feature of the survey design.
   - `Education-Num` represents education level as a number. It contains the same information as `Education`, so it is **redundant**.
   - `Marital Status` overlaps substantially with `Relationship`.
2. **Missing values.** The dataset marks missing values with `?` in Workclass, Occupation, and Country. We drop the 2,399 affected rows (7.4%), leaving **30,162 rows**. We assume that the values are **missing at random**. Dropping these rows avoids **imputation**, which would fill in estimates for the missing values.
3. **Age binarization** is required by the assignment. Age becomes `Younger` (≤ 35 years) or `Older` (> 35 years). Why 35? It is the cutoff used in the lab and is close to the **median age** of 37. The resulting groups are similar in size (13,738 Younger and 16,424 Older). The fairness section needs two values to define the privileged and unprivileged groups. The privacy section needs two possible answers for **randomized response**.
4. **Binning working hours.** We split `Hours per week` into 5 bins: PartTime (≤ 25), MidTime (26–39), FullTime (40), OverTime (41–55), and Excessive (> 55).
5. **Merging `Husband`/`Wife` → `Married`** in `Relationship`. The original `Relationship` categories directly reveal sex. Merging them lets us study Sex as a protected attribute without that direct proxy.
6. **Label.** We use 1 for `>50K` and 0 for `<=50K`.

### One-hot encoding

A model takes numbers as input. For a **categorical** variable such as `Race`, we create a binary column for every possible value, such as `Race_White` and `Race_Black`. For each person, exactly one of these columns is 1 and the others are 0. Assigning numbers directly (White = 1, Black = 2, and so on) would impose an artificial order on the categories.

The model uses **11 features**. One-hot encoding turns the 9 categorical features into 97 binary columns. We use **passthrough** to keep the 2 **numerical** features (Capital Gain and Capital Loss) as they are. The model therefore receives 99 input columns.

### Class imbalance

Only **24.9%** of people earn more than 50K, or about 1 in 4. The classes are **imbalanced**, which matters when we evaluate the model (see Section 5).

The **base rate**, or share of people in the `>50K` class, also varies across groups.

| Group | Rows | Share of `>50K` |
|---|---|---|
| Older | 16,424 | 35.7% |
| Younger | 13,738 | 12.0% |
| Male | 20,380 | 31.4% |
| Female | 9,782 | 11.4% |

These gaps are already present in the data before we train any model. They are the starting point for the fairness section.

## 3. The training, validation, and test split

We use the `split()` function to divide the data into three non-overlapping sets.

| Set | Share | Rows | Purpose |
|---|---|---|---|
| **Training set** | 70% | 21,113 | Train the model |
| **Validation set** | 15% | 4,524 | Check performance and choose settings |
| **Test set** | 15% | 4,525 | Measure final performance |

Why use three sets? A model can look better when evaluated on its training data because it may have memorized the examples. This is **overfitting**. We reserve the test set for final evaluation and keep it separate from training and decisions about settings. This gives us a fair estimate of how well the model performs on new people, known as **generalization**. We use the validation set to make choices about hyperparameters, thresholds, or mitigation methods while keeping the test set available for final evaluation.

- **Stratified split.** The split keeps the same proportion of `>50K` (24.9%) in all three sets. With an imbalanced label, an unstratified split could give one set more or fewer positives by chance, making the scores harder to compare.
- **Fixed random seed** (1234). The split is **reproducible**, so everyone gets the same rows.
- The split depends only on the row index and the label. The privacy section adds noise to Age and Sex, so its privatized dataset has exactly the same rows in each set. This makes comparisons between sections fair.

## 4. The gradient boosting model

The classifier is a scikit-learn **`Pipeline`** with two steps: (1) one-hot encoding and (2) a **`HistGradientBoostingClassifier`**. The pipeline automatically applies the same preprocessing during training and prediction.

### How it works

- A **decision tree** makes a prediction by asking a series of simple questions, such as “Capital Gain > 7,000?” or “Relationship = Married?” A small tree on its own is a weak model.
- **Boosting** combines many small trees **in sequence**. Each new tree learns to correct the errors made by the previous trees. Technically, it follows the **gradient** of the **loss** function, which here is **log-loss**. This gives **gradient boosting** its name (Friedman, 2001).
- **Histogram-based training.** The algorithm first groups input values into bins (histograms). This makes training much faster, as in LightGBM.
- The model produces a score and converts it into the probability of `>50K`.

This **ensemble** model performs very well on tabular data. Because its predictions are hard to interpret directly, the explainability section treats it as a **black box**.

### Model settings

- We set **hyperparameters** before training. We use the lab's settings: up to 300 trees (`max_iter=300`) and a maximum depth of 5 (`max_depth=5`). We skip **hyperparameter tuning** because the assignment only asks us to train a classifier.
- **Early stopping.** With more than 10,000 rows, scikit-learn internally sets aside 10% of the training set. It stops adding trees when the loss on this portion stops decreasing. Here, training stops at **227 trees**. This automatically helps prevent overfitting.

### How we use the validation set

We keep the settings fixed and use the validation set for **one check**: comparing the training and validation scores. The gaps are small (accuracy is 0.876 versus 0.865, and F1 is 0.727 versus 0.707). This indicates little overfitting. The validation set remains available for the following sections, for example to choose a fairness mitigation method.

## 5. Metrics and results

### Confusion matrix

The test set contains 4,525 people.

| | Predicted `<=50K` | Predicted `>50K` |
|---|---|---|
| **Actual `<=50K`** | **TN** = 3,208 | **FP** = 191 |
| **Actual `>50K`** | **FN** = 381 | **TP** = 745 |

- **TP** (**true positive**). The person earns > 50K and the model predicts > 50K.
- **TN** (**true negative**). The person earns ≤ 50K and the model predicts ≤ 50K.
- **FP** (**false positive**). The model incorrectly predicts > 50K.
- **FN** (**false negative**). The person earns > 50K and the model misses them.

### Metrics

- **Accuracy** = (TP + TN) / total. The share of correct predictions is **0.8736**.
- **Precision** = TP / (TP + FP). Of the people predicted to earn `>50K`, how many actually do? **0.796**, or 8 out of 10.
- **Recall** (sensitivity, or the **true positive rate**) = TP / (TP + FN). Of the people who actually earn `>50K`, how many does the model identify? **0.662**. It misses about a third (381 out of 1,126).
- **F1-score** is the harmonic mean of precision and recall. F1 = 2·P·R / (P + R). It is high only when both precision and recall are high. Our score is **0.723**.
- **Balanced accuracy** averages the recall for the two classes. This accounts for class imbalance. Our score is **0.803**.
- **ROC AUC** summarizes the **ROC curve**, which plots the true positive rate against the **false positive rate** for all possible thresholds. The **AUC**, or area under the curve, is the probability that a randomly selected person in the `>50K` class receives a higher score than a randomly selected person in the `<=50K` class. An AUC of 0.5 corresponds to chance and 1 is perfect. The AUC is independent of the 0.5 decision threshold. Our score is **0.929**.

### Why use a baseline?

With 75% of people in the `<=50K` class, a simple model that always predicts `<=50K` (the **majority-class baseline**, implemented with `DummyClassifier`) already reaches **0.751** accuracy. Its recall, precision, and F1 are all 0, and its AUC is 0.5. Accuracy alone can therefore be misleading when the label is imbalanced. We compare it with the baseline and also look at precision, recall, F1, and AUC.

### Interpreting our results

| | Accuracy | Bal. acc. | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|---|
| Classifier, training | 0.8755 | 0.8058 | 0.7995 | 0.6670 | 0.7273 | 0.9354 |
| Classifier, validation | 0.8647 | 0.7950 | 0.7666 | 0.6563 | 0.7072 | 0.9233 |
| **Classifier, test** | **0.8736** | **0.8027** | **0.7959** | **0.6616** | **0.7226** | **0.9291** |
| Baseline, test | 0.7512 | 0.5000 | 0 | 0 | 0 | 0.5000 |

The classifier improves on the baseline by **12 percentage points in accuracy** and ranks people very well (AUC 0.93). Its errors are **asymmetric**. It is rarely wrong when it predicts `>50K` (191 FP) and misses many people who actually earn `>50K` (381 FN). With a default threshold of 0.5 and a minority positive class, it tends to favor the majority class. Lowering the threshold would give us higher recall at the cost of lower precision. This is a **trade-off**. The test accuracy of 0.8736 is very close to the lab's result of 0.866. It serves as the reference for the following sections.

## 6. Limitations

- **Dropped rows.** If the missing values are non-random, for example if they occur more often in certain groups, dropping the rows introduces **selection bias**.
- **Arbitrary thresholds.** The age cutoff (35) and the working-hour bins come from the lab. They were set without analyzing the data. Converting age to two categories loses information.
- **A single estimate.** We use one split, with no confidence interval or **cross-validation**. The score would vary slightly with a different seed.
- **No tuning** of the hyperparameters or the decision threshold.
- **Sensitive attributes as inputs.** The model uses Age, Sex, and Race. Group fairness needs to be assessed separately from overall performance, as we do in the fairness section.
- **Old data** (United States, 1994). The 50K threshold and the relationships between features reflect conditions at the time.

## 7. Likely questions and short answers

1. **Why convert age into two categories?** The assignment requires it. The fairness and privacy sections need an attribute with two possible values to define the privileged group and use binary randomized response.
2. **Why 35 years?** The course lab uses that cutoff. It is close to the median age of 37, so the two groups are similar in size (45% / 55%).
3. **Why merge Husband and Wife?** These values reveal sex. Without the merge, Relationship would be a direct **proxy** for Sex.
4. **Why drop `fnlwgt`?** It is a sampling weight that describes the survey design.
5. **Why drop rows with `?` instead of imputing values?** It is simple, follows the course approach, and affects only 7.4% of the rows. If values are missing non-randomly, dropping those rows may introduce bias.
6. **Why use a validation set if we skip tuning?** The assignment requires one. We use it here to check for overfitting. Later sections can use it to make choices while keeping the test set for final evaluation.
7. **What is stratification?** Keeping the same proportion of `>50K` in the training, validation, and test sets (24.9% in each).
8. **Why use gradient boosting?** It is the model used in the lab. It performs very well on tabular data, runs quickly, and handles a mix of variable types. The other sections reuse exactly the same model.
9. **Does the model overfit?** Only slightly. Accuracy is 0.876 on the training set, 0.865 on the validation set, and 0.874 on the test set. Early stopping also limits overfitting.
10. **Why do we need metrics beyond accuracy?** With an imbalanced label, the baseline that always predicts `<=50K` already reaches 75% accuracy. Precision, recall, F1, and AUC show how the model handles the minority class.
11. **What does an AUC of 0.93 mean?** In 93% of randomly selected pairs with one person from `>50K` and one from `<=50K`, the model gives the higher score to the person in the `>50K` class.
12. **What is the main weakness?** Recall is 0.66. The model misses a third of high earners. Lowering the threshold could improve recall at the cost of more false positives.
13. **Why does early stopping end training at 227 trees instead of 300?** The loss on the 10% set aside for early stopping had stopped improving. Adding trees gave no further benefit.
14. **Are the results reproducible?** Yes. We use a fixed seed (1234) for both the split and the model. All the code is in `common.py` and the notebook.
15. **Is the model fair?** The fairness section assesses that. The base rates already differ substantially (35.7% versus 12.0% by age and 31.4% versus 11.4% by sex).
16. **Why are the validation scores slightly below the test scores?** This is normal sampling variation between two sets of about 4,500 rows. The difference of about 1 percentage point is insignificant.
