# Study notes — Section 3: Fairness

These notes prepare you to present Section 3 and answer follow-up questions. They introduce algorithmic fairness from scratch. The code is in `notebooks/3_fairness.ipynb` and `notebooks/fairness.py`, and Chapter 3 covers this topic in the report. We use the classifier from Section 1 (`make_classifier()` in `common.py`).

## 1. How a model can discriminate

A machine learning model learns from historical data. If the data contain inequalities between groups of people, the model learns those patterns and reproduces them in its decisions. This is called **bias**.

The course uses **COMPAS** as an example. Judges in the United States used this software to estimate the risk that a convicted person would reoffend. The news organization ProPublica compared the software's predictions with what actually happened to more than 10,000 people.

- The software correctly identified people who went on to reoffend at the same rate for Black and white people. This rate is called **recall** or the **true positive rate**.
- The errors differed between groups. The software produced many more **false positives** for Black people, classifying them as high risk when they did not reoffend.

ProPublica concluded that the software discriminated. The company said its tool was fair under a different definition. Each conclusion held under its own definition. **There are several definitions of fairness, and they are often incompatible.**

### Why this matters for Adult

Our classifier predicts whether a person earns more than $50,000 a year (`>50K`). Suppose we used it to approve a loan or target an offer. In that case, a `>50K` prediction is the **favorable outcome**. In the data, which come from the 1994 US census, the share of people earning `>50K` varies widely by age and sex. A model trained on these data may give the favorable outcome mainly to older men.

## 2. Basic terminology

- A **protected attribute**, also called a **sensitive attribute**, is a characteristic such as sex, origin, or age that should not be used to discriminate. The assignment specifies **Age** and **Sex**.
- The **privileged group** is the historically advantaged group that receives the favorable outcome more often. Here the groups are `Older` (over 35) and `Male`.
- The **unprivileged group** is the historically disadvantaged group. Here the groups are `Younger` (35 or younger) and `Female`. The course also uses the term **protected group**.
- The **base rate** is the proportion of people in a group whose true label is `>50K`.
- The **positive rate**, also called the **selection rate**, is the proportion of people in a group for whom the model **predicts** `>50K`.

The training set has the following base rates for the four Age × Sex groups.

| Group | `>50K` base rate |
|---|---|
| Older Male | 43.3% |
| Older Female | 16.4% |
| Younger Male | 15.5% |
| Younger Female | 6.1% |

These gaps are already present **before** we train a model.

### Direct and indirect discrimination (the legal concepts covered in the course)

- **Disparate treatment** (direct discrimination) means intentionally treating people differently based on a protected attribute.
- **Disparate impact** (indirect discrimination) occurs when a rule applies to everyone and produces very different outcomes across groups. The course gives the example of a hiring test that everyone takes and that screens out people mostly from one group.
- **Affirmative action** (positive discrimination) means deliberately favoring a historically disadvantaged group.

### Group fairness and individual fairness

- **Group fairness** means treating the unprivileged group the same as the privileged group on average. We compare group averages.
- **Individual fairness** means giving the same decision to two people who are similar in relevant ways.

The assignment asks us to assess **group fairness**.

## 3. Definitions of group fairness for a classifier

A classifier produces a **score** (the probability of being in `>50K`) and applies a **threshold** (0.5 here) to make a decision. The course uses a loan example with blue and orange groups to illustrate three definitions.

1. **Equal treatment**, also called **fairness through unawareness** or “color-blindness”, ignores the protected attribute and applies the same threshold to everyone. If the score distributions differ between groups, the **impact** remains unequal. Other variables can also indirectly reveal group membership. These variables are called **proxies**.
2. **Group parity**, also called **demographic parity** or **statistical parity**, requires the **same positive rate** in each group. Each group has the same chance of receiving the favorable outcome.
3. **Equal opportunity** requires the **same true positive rate** in each group. Among people who “qualify” for the favorable outcome (those whose true label is `>50K`), people in each group have the same chance of being correctly identified.

A stricter definition, **equalized odds**, also requires the same **false positive rate**.

### The impossibility result (“you cannot have it all”)

When base rates differ across groups, these definitions cannot all be satisfied at once. For example, statistical parity and equalized odds are incompatible for any classifier whose predictions depend on the true label. Only a trivial classifier whose predictions are independent of the label can satisfy both. Even a perfect classifier fails to achieve parity because its positive rate equals the base rate in each group. COMPAS illustrates the same issue. ProPublica looked at error rates and the company looked at score calibration. The two criteria cannot hold across groups at the same time. **We therefore need to choose a definition and justify that choice.**

## 4. Our fairness metric — statistical parity difference

### Definition

$$\mathrm{SPD} = P(\hat{y} = 1 \mid \text{unprivileged}) - P(\hat{y} = 1 \mid \text{privileged})$$

Here $\hat{y}$ is the model's prediction (1 = `>50K`).

- **SPD = 0** means perfect parity.
- **SPD < 0** means the unprivileged group receives the favorable prediction less often.
- For example, SPD = −0.23 means “23 percentage points less often”.

Another measure, the **disparate impact ratio**, divides the two rates and is associated with the “80% rule” in US law. We use the difference, as in the lab (`mean_difference` and `statistical_parity_difference` in aif360).

### How to explain our choice

1. **A positive prediction gives an advantage.** SPD measures whether each group receives it at the same rate, which would indicate no **disparate impact**.
2. **SPD can be calculated without the true labels.** In Adult, the labels reflect historical income inequalities, especially between men and women. Equal opportunity takes these labels as the ground truth.
3. **SPD measures the kind of fairness that reweighing targets.** This matches the approach used in the lab.
4. **SPD is easy to audit.** The auditor only needs the predictions and the true Age and Sex values. This is exactly what the auditor does in Section 5.

### Measuring the two attributes separately and together

We calculate SPD for

- **Age** (Younger − Older)
- **Sex** (Female − Male)
- the **intersection** Age × Sex (Younger Female − Older Male)

Why look at the intersection? A model can appear fair for each attribute on its own and still disadvantage a subgroup defined by both. This is called **intersectional fairness** or **subgroup fairness**. The course discusses it under **gerrymandering**. How we define groups can hide or reveal discrimination.

Our **secondary metric** is the **equal opportunity difference** = TPR(unprivileged) − TPR(privileged). We use it as a check to show how the definitions can conflict.

## 5. Three types of bias mitigation

The course distinguishes three points where we can intervene in the pipeline from data to model to outcome.

| Type | Where? | Examples |
|---|---|---|
| **Pre-processing** | In the training data | **Reweighing**, changing the labels or features |
| **In-processing** | During training | Adding a fairness constraint to the optimization (e.g. adversarial debiasing) |
| **Post-processing** | Applied to the predictions | Different thresholds for different groups, reranking (covered in the course's ranking material) |

## 6. Our technique — reweighing

### How it works

**Reweighing** (Kamiran and Calders, 2012) keeps the original features and labels and assigns a **sample weight** to each training row.

$$w(g, y) = \frac{P(g)\,P(y)}{P(g, y)}$$

- $g$ is the person's group and $y$ is their label.
- $P(g)\,P(y)$ is the expected frequency of the (group, label) combination **if the label were independent of the group**.
- $P(g, y)$ is the **observed** frequency.

If a combination occurs less often than we would expect under independence, it gets a weight > 1. If it occurs more often, it gets a weight < 1. After weighting, the **base rate is the same in every group** (24.9%). The weights still sum to the number of rows.

The model then uses the weights during training. A row with a weight of 4 counts as 4 identical rows in the loss function. The `HistGradientBoostingClassifier` accepts these weights (`clf__sample_weight=w` in the `Pipeline`).

### Our weights (Age × Sex groups, training set)

| Group | Weight for `<=50K` | Weight for `>50K` |
|---|---|---|
| Older Female | 0.90 | 1.52 |
| Older Male | 1.32 | 0.58 |
| Younger Female | 0.80 | **4.08** |
| Younger Male | 0.89 | 1.60 |

A younger woman in the `>50K` income bracket counts as about 4 observations. An older man earning `>50K` counts as about 0.6 of an observation.

### Why use reweighing?

- The course uses this technique in the lab and implements it with IBM's **AI Fairness 360** (**aif360**) library.
- It is simple and transparent, with one formula and no hyperparameters.
- The **fair classifier** uses exactly the same model (`make_classifier()`) and adds sample weights. This lets us make a **like-for-like** comparison with the original classifier.
- It is easy to reuse in Section 5 by recalculating the weights from noisy Age and Sex values.

### Why use all four Age × Sex groups?

Reweighing by Age alone makes the label independent of Age only. The same applies to Sex when we use it alone. Reweighing across the **four intersectional groups** makes the label independent of Age, Sex, and their combination. We checked this on the **validation set** and reserved the test set for the final evaluation.

| Reweighing by | SPD Age | SPD Sex | SPD Age × Sex | Accuracy |
|---|---|---|---|---|
| None | −0.250 | −0.195 | −0.382 | 0.865 |
| Age only | −0.123 | −0.166 | −0.254 | 0.859 |
| Sex only | −0.228 | −0.095 | −0.281 | 0.862 |
| **Age × Sex** | **−0.103** | **−0.062** | **−0.146** | 0.853 |

## 7. What we did, step by step

See `notebooks/3_fairness.ipynb`.

1. Load the data and use the same 70/15/15 split as in Section 1 (`load_data()`, `split()`).
2. Define the privileged and unprivileged groups (`PRIVILEGED` and `UNPRIVILEGED` in `common.py`) and display the base rates by group.
3. Train **the classifier** and measure SPD on the **test set** for Age, Sex, and their intersection. Compare these values with the gaps in the true labels.
4. Calculate the reweighing weights (`reweighing_weights()`) and verify that the weighted base rate is the same (24.9%) across all four groups.
5. Choose the groups to reweigh using the **validation set** (see the table above).
6. Train the **fair classifier** (`fit_fair_classifier()`) and measure SPD on the test set.
7. Calculate the equal opportunity difference as a secondary check.
8. Compare performance using the same metrics as in Section 1 to assess the trade-off between fairness and accuracy.
9. Plot the positive rates by group (`report/figures/3_positive_rates.pdf`).

The functions in `notebooks/fairness.py` are `reweighing_weights`, `fit_fair_classifier`, `statistical_parity`, `equal_opportunity`, and `selection_rates`. They use aif360 (`Reweighing`, `statistical_parity_difference`, and `equal_opportunity_difference`).

## 8. Our results and how to interpret them

### Statistical parity difference (test set, 4,525 rows)

| SPD | True labels | Classifier | Fair classifier |
|---|---|---|---|
| Age (Younger − Older) | −0.243 | −0.232 | **−0.103** |
| Sex (Female − Male) | −0.186 | −0.188 | **−0.082** |
| Age × Sex (Younger F. − Older M.) | −0.366 | −0.358 | **−0.167** |

**How to read the results**

- **The classifier falls short of statistical parity.** Younger people receive the `>50K` prediction 23 percentage points less often than older people. Women receive it 19 points less often than men. The gap between older men (40.0%) and younger women (4.2%) is 36 points.
- These gaps are **almost identical to the ones in the true labels**. The model learns and reproduces the bias in the data.
- **The fair classifier roughly halves the gaps** for Age, Sex, and their intersection. **A gap remains** in every case.

### Why does the gap persist?

Reweighing makes the **label** independent of the group in the weighted data. The model still receives Age and Sex as inputs, along with other variables that correlate with both group membership and income (**proxies** such as Relationship, Occupation, Education, and Hours per week). As a result, its **predictions** still depend on the group.

### Positive rates by group (test set)

| Group | True labels | Classifier | Fair classifier |
|---|---|---|---|
| Older Female | 0.167 | 0.118 | 0.159 |
| Older Male | 0.446 | 0.400 | 0.259 |
| Younger Female | 0.080 | 0.042 | 0.092 |
| Younger Male | 0.138 | 0.103 | 0.143 |

**Main finding.** The positive rates for the other three groups rise slightly, to around their base rates. The positive rate for older men **falls sharply** (0.40 → 0.26, well below their base rate of 0.45). The improvement in parity comes mostly from **lowering the rate for the privileged group** (**leveling down**).

### The fairness–accuracy trade-off

| Test set | Accuracy | Balanced acc. | Precision | Recall | F1 | ROC AUC | Positive rate |
|---|---|---|---|---|---|---|---|
| Classifier | 0.874 | 0.803 | 0.796 | 0.662 | 0.723 | 0.929 | 0.207 |
| Fair classifier | 0.858 | 0.764 | 0.795 | 0.578 | 0.669 | 0.911 | 0.181 |

The fair classifier loses 1.6 points of accuracy, 3.8 points of balanced accuracy, and 5.3 points of F1. Precision stays about the same and recall falls. The model predicts `>50K` less often and misses more high-income older men, whose positive examples now count only 0.6 times. **Greater fairness comes at a cost to performance**, as discussed in the course under the utility–fairness trade-off.

### Where parity conflicts with equal opportunity

| Equal opportunity difference | Classifier | Fair classifier |
|---|---|---|
| Age | −0.170 | +0.141 |
| Sex | −0.132 | +0.181 |

After reweighing, the sign flips. Among people whose true label is `>50K`, the model now **correctly identifies** younger people and women at higher rates than older people and men. The absolute gap for Sex grows from 0.132 to 0.181. The improvement in parity came at the expense of equal opportunity. This illustrates the impossibility result.

## 9. Limitations

- **A single split** yields one test set and no confidence interval. With 4,525 rows, a gap of 1 to 2 points is not significant. The observed gaps (about 10 to 20 points) are clearly significant.
- **An age threshold of 35** defines the groups. A different threshold would produce different groups and different gaps. The course discusses this issue in connection with continuous attributes and gerrymandering.
- **Partial mitigation.** A **post-processing** method with one threshold per group would achieve exact parity at a higher cost to accuracy. It would also explicitly treat groups differently (disparate treatment).
- **The metric reflects a value judgment.** SPD assumes that the gaps in the labels are themselves unfair. If we consider them legitimate, equal opportunity would be more appropriate.
- **Reweighing requires the true protected attributes** during training. If we add noise to those attributes to protect privacy, the weights will be inaccurate. Section 5 examines this issue.

## 10. Connection to Section 5 (privacy and fairness)

Section 5 must use **the same metric and the same method**. Both are in `notebooks/fairness.py`.

```python
from common import DEFAULT_EPSILON, FEATURES, load_data, privatize, split
from fairness import fit_fair_classifier, statistical_parity

data = load_data()
p_train, p_val, p_test = split(privatize(data, DEFAULT_EPSILON))
model = fit_fair_classifier(p_train)                  # weights calculated from noisy Age and Sex values
p_pred = model.predict(p_test[FEATURES])
statistical_parity(data.loc[p_test.index], p_pred)    # auditor uses true Age and Sex values
```

Each function reads Age and Sex from the table it receives. We can therefore train on the noisy values and audit with the true values.

## 11. Likely questions and short answers

1. **What is a protected attribute?** A characteristic that should not be used to discriminate in a decision. The assignment specifies Age and Sex.
2. **How did you choose the privileged groups?** We chose the groups with more frequent `>50K` outcomes in the data, Older and Male. All sections use the same definitions from `common.py`.
3. **Why use statistical parity difference?** The `>50K` outcome is favorable. SPD measures whether each group receives it at the same rate and captures disparate impact. It avoids relying on labels that reflect historical inequalities, measures what reweighing targets, and is easy for an auditor to calculate.
4. **Why not use equal opportunity?** Equal opportunity treats the labels as fair. In Adult, income gaps between men and women partly reflect past discrimination. We still report this metric as a check.
5. **What does SPD = −0.23 mean?** The unprivileged group receives the `>50K` prediction 23 percentage points less often than the privileged group.
6. **Does the classifier discriminate?** By the statistical parity criterion, yes (−0.23 for Age and −0.19 for Sex). It reproduces the gaps in the true labels almost exactly.
7. **Why not simply remove Age and Sex from the features?** That is fairness through unawareness. Other variables, such as Relationship, Occupation, and Hours per week, are **proxies** for group membership. Much of the gap would remain. Removing Age and Sex would also change the model used in Section 1, which uses both attributes.
8. **How does reweighing work?** We use the weight $w = P(g)P(y)/P(g,y)$ to give more weight to (group, label) combinations that occur less often than we would expect under independence. After weighting, the base rate is the same in every group.
9. **What is the advantage of reweighing by Age × Sex over reweighing by each attribute separately?** Reweighing by one attribute leaves the other almost unchanged. For example, on the validation set, SPD for Sex is −0.166 when we reweigh by Age alone. The four intersectional groups address both attributes and their intersection at the same time.
10. **Why use the validation set?** It lets us choose the reweighing variant independently of the test set. We reserve the test set for the final results.
11. **Is the fair classifier fair?** It comes closer to parity and still leaves gaps. SPD goes from −0.23 to −0.10 for Age, from −0.19 to −0.08 for Sex, and from −0.36 to −0.17 for the intersection.
12. **Why doesn't the gap reach zero?** Reweighing changes how much the training labels count. The model still uses Age, Sex, and their proxies to make predictions.
13. **What does fairness cost in performance?** Accuracy drops by 1.6 points and F1 drops by 5.3 points. Recall falls from 0.66 to 0.58.
14. **Where does the gain in parity come from?** The positive rate falls for older men (0.40 → 0.26) and rises slightly for the other groups. Most of the gain comes from the drop for older men, a pattern called “leveling down”. We can debate whether that outcome is desirable.
15. **Why does the equal opportunity difference change sign?** To equalize positive rates when base rates differ, the model has to correctly identify a larger proportion of true `>50K` cases in the unprivileged groups. The definitions are incompatible when base rates differ, as the impossibility result shows.
16. **How could you achieve exact parity?** We could use post-processing and set a different decision threshold for each group. This costs more in accuracy and explicitly treats groups differently (disparate treatment), which can be illegal. Someone might point out that both classifiers already use Age and Sex as inputs. With group-specific thresholds, an explicit rule determines which threshold applies based on group membership.
17. **Which library did you use?** AI Fairness 360 (aif360), the library used in the lab. We used `Reweighing` and the metrics from `aif360.sklearn`.
18. **How does this relate to privacy in Section 5?** Both reweighing and auditing need Age and Sex. In Section 5, we calculate the weights from noisy values produced by randomized response. The auditor measures SPD with the true values, using the same functions.
19. **Are the results robust?** We use a single split and have no confidence interval. The effects (10 to 20 points) are much larger than the expected sampling variation across 4,500 rows. The validation set shows the same trends.
20. **Did you use group or individual fairness?** We used group fairness, as required. Individual fairness, which means treating two similar people the same way, would require a measure of how similar people are.
