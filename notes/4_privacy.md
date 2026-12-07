# Study notes — Section 4: Privacy

These notes prepare you for the oral presentation on Section 4. The code is in `notebooks/4_privacy.ipynb` and reuses `notebooks/common.py`. Chapter 4 of the report presents the main results. For the oral presentation, explain two experiments that use the same mechanism. The first estimates the size of four groups, and the second predicts income when noise is added to two attributes.

## 1. What are we trying to protect?

In the Adult dataset, each row represents one person. After the cleaning in Section 1, 30,162 rows remain. Age is grouped into two categories. A person aged 35 or under is **Younger**, and a person over 35 is **Older**. The **Sex** attribute takes the values **Female** and **Male** in this dataset. Income is a binary **label** with a value of 1 for `>50K` and 0 for `<=50K`.

The assignment treats Age and Sex as **sensitive attributes**. We simulate a survey in which the organization collecting the responses wants to know the size of each group. Each person randomizes their age and sex categories before responding. The collector can also learn to predict income from the randomized responses and the other available variables. The Adult dataset is public, so we have the true answers to check the method on the same people.

In the **central differential privacy** model, a trusted collector can receive the original data and protect the information it publishes. In the **local differential privacy** (**LDP**) model, each participant adds the noise. The collector receives a response that has already been randomized. In the notebook, we load the data and then use `privatize()` to simulate what the collector would receive under this model. We use the true values as a reference for evaluation.

## 2. How does noise protect the response?

The lab introduces **randomized response** using two coin flips. If the first flip is heads, the person gives the true answer. If it is tails, they answer according to a second flip, with heads for the first category and tails for the other. With two fair coins, the probability of giving the true answer is $1/2+(1/2)(1/2)=3/4$. Either true category could have produced the observed response. For example, an “Older” response could come from someone in either the Older or the Younger category.

We use the generalized symmetric version from the lab. For each response, `common.privatize()` keeps the true category with probability $p=e^\varepsilon/(1+e^\varepsilon)$ and returns the other category with probability $1-p$. A single random draw is enough because there are only two categories. The probability of an “Older” response is $p$ if the person is Older and $1-p$ if they are Younger. The largest **likelihood ratio** between the two true answers is $p/(1-p)=e^\varepsilon$. This gives the mechanism its $\varepsilon$-LDP guarantee. Changing the true value can change the probability of a given output by a factor of at most $e^\varepsilon$.

$\varepsilon$ is the **privacy budget** for one response. As it gets smaller, $p$ gets closer to 0.5 and the response becomes more like a fair coin flip. At $\varepsilon=0.1$, the mechanism keeps the true answer 52.5% of the time. At $\varepsilon=1$, it keeps it 73.1% of the time. In the reference run, 26.5% of Age responses and 27.2% of Sex responses changed. Both observed rates are close to the expected 26.9%. At $\varepsilon=5$, the true answer is kept 99.3% of the time. The results are closer to the original data and the privacy protection is weaker.

We make two independent random draws per person, one for Age and one for Sex. Both responses come from the same person. Under **sequential composition**, the budgets add up and the pair has a total budget of $2\varepsilon$. The largest ratio is $e^{2\varepsilon}$ when both true categories change. At $\varepsilon=1$ per attribute, the budget is therefore 2 per person. Computing several statistics from the same pair of randomized responses is **post-processing**. If we ask for a new pair of responses, the budget for the new collection is added to the total. The repeated runs in the notebook represent alternative collections on public data. Fixed **random seeds** make those runs reproducible. In a real survey, each person's random draws would stay private.

## 3. How do we recover the size of the four groups?

### The observed table

A **cross-tabulation** shows counts for combinations of two variables. Here, the rows are the two age groups and the columns are the two Sex categories. Each row of the dataset contributes to exactly one cell. We first use `pandas.crosstab()` to compute the table for the true values. We then count the randomized responses the same way. The total stays at 30,162 people. The noise moves people between cells.

The table below shows the experiment at $\varepsilon=1$ with seed 1234. Estimates can be fractional. We display them rounded to the nearest person and compute relative errors from the full-precision values.

| Group | True count | Reported count | Estimated count | Absolute error | Relative error |
|---|---:|---:|---:|---:|---:|
| Younger/Female | 4,960 | 6,130 | 4,759 | 201 | 4.1% |
| Younger/Male | 8,778 | 8,320 | 8,957 | 179 | 2.0% |
| Older/Female | 4,822 | 6,546 | 5,118 | 296 | 6.1% |
| Older/Male | 11,602 | 9,166 | 11,329 | 273 | 2.4% |

Smaller groups can gain more people than they lose. For example, the Older/Male group has 11,602 people in the original data. Some people in this group report a different age category, a different sex category, or both. People in the other groups can also report Older/Male. In the table, 9,166 people report Older/Male. After correction, the estimate rises to about 11,329, a difference of 273 people from the true count. At this privacy budget, the movement between groups tends to make the four counts more similar. This effect is systematic. Even if we repeat the data collection many times, the average reported counts still differ from the true counts. This is the **bias** in the reported counts.

### Debiasing with the joint transition matrix

For a single response, each row of the **transition matrix** $P$ represents a true category and each column represents a reported category. Both diagonal entries are $p$, and the other entries are $1-p$. We use the same $P$ for Age and Sex. Because the draws are independent for a given age and sex, the probability that a person in Older/Female reports Younger/Female is $(1-p)p$. The first factor is the probability of changing the age category, and the second is the probability of keeping the Sex category.

The **Kronecker product** $M=P_{\text{Age}}\otimes P_{\text{Sex}}$ gives the probabilities for all 16 possible transitions. The four cells are always ordered Younger/Female, Younger/Male, Older/Female, and Older/Male. Let $c$ be the column vector of true counts and $r$ the column vector of reported counts. To get the expected count in each reported cell, we weight the true counts by their probabilities of moving into that cell and add them together. In matrix form, this is $\mathbb{E}[r]=M^\top c$. We transpose $M$ because its columns represent the reported categories and the counts are column vectors.

To estimate $c$, we solve $M^\top\hat{c}=r$ with `numpy.linalg.solve()`. The calculation uses only the randomized responses and the known probability of the mechanism. We use the true values afterward to measure the errors. The **unbiased estimator** is centered on the true counts. If we replace $r$ with its expected value, we get $c$. The lab used the same idea to correct the reported proportion of people in the Sales category. Here, we extend it to two attributes. Each individual estimate still depends on the random draws.

## 4. How accurate are the estimates?

The **signed error** is the estimate minus the true count. Averaging it over several experiments shows whether the estimator tends to overestimate or underestimate a cell count. The **absolute error** measures the size of the difference in people, ignoring the sign. The **relative error** is the absolute error divided by the true count, so we can compare groups of different sizes. For example, an error of 200 people is about 4% for a group of 5,000 and 2% for a group of 10,000. The average signed error can be close to zero even when the absolute error is large.

For each budget, the notebook uses the same 30,162 people and reruns the mechanism with 50 seeds. It measures the errors for each cell. The figure in the report shows the mean relative error across the four cells and the 50 runs, with equal weight for each cell. It has two curves, one for the reported counts and one for the estimated counts after debiasing. The error axis uses a logarithmic scale so that small and large errors are visible on the same chart.

- At $\varepsilon=1$, the mean relative error drops from **21.09%** for the reported counts to **2.78%** after debiasing. The mean signed errors for each cell move closer to zero. The absolute error is about 185 people per cell on average.
- At $\varepsilon=5$, the mean error after debiasing is **0.16%**. At this level, very few reported responses differ from the true answers.
- At $\varepsilon=0.1$, the four reported counts are close to 30,162 / 4 and depend very little on the true answers. After debiasing, the mean relative error reaches **187.44%**, and **33.5%** of the estimates are negative.

At small values of $\varepsilon$, the rows of the transition matrix are very similar. Inverting the matrix then greatly amplifies small fluctuations in the reported counts. At $p=0.5$, the rows are identical and the system no longer has a unique solution. **Debiasing** corrects the mean, and **variance** measures the spread around that mean. Setting negative values to zero would shift the mean. We keep them to measure how the estimator behaves. A negative count in this experiment indicates that the estimate is too uncertain to use as it stands.

## 5. How do we train the private classifier?

1. `load_data()` loads the data from Section 1. `privatize()` creates a copy with randomized Age and Sex values. The other columns and the true income values are retained.
2. `split()` reuses the 70/15/15 **stratified split** by income with the same seed as in Section 1. We check the indices and labels in all three sets for both versions of the data. The same 21,113 people are in the training set, 4,524 in the validation set, and 4,525 in the test set.
3. `make_classifier()` builds the same **pipeline** as in Section 1, with **one-hot** encoding followed by **histogram-based gradient boosting**. We fit the model on the **private training set**. At this stage, the model sees the reported Age and Sex categories. The reference setup for the rest of the project uses $\varepsilon=1$ and seed 1234.
4. We evaluate the model on the **private test set** because the collector would use randomized responses to make predictions in practice. The true income values are the same as in Section 1, so we can compare the models on the same people. As an additional check, we give the private model the true test inputs to simulate a scenario in which an evaluator has access to the true attributes.

The main comparison uses the Section 1 **classifier** as the baseline. It is fitted and evaluated on the true attributes. Both models use the same settings. **Accuracy** is the proportion of correct predictions. Since only 24.9% of income labels are `>50K`, we also report the **F1 score**, which combines **precision** and **recall** for this class, and **ROC AUC**, which measures how well the scores rank examples from the two classes.

| Training data | Test inputs | Accuracy | F1 | ROC AUC |
|---|---|---:|---:|---:|
| True | True | 0.8736 | 0.7226 | 0.9291 |
| Private | Private | 0.8672 | 0.7078 | 0.9213 |
| Private | True | 0.8692 | 0.7143 | 0.9243 |

In the default run, the measured drop is **0.64 percentage points** in accuracy and **0.78 percentage points** in ROC AUC. One percentage point equals 0.01 on a metric that ranges from 0 to 1. At each budget, we train and evaluate the model on five sets of randomized responses. The chart shows the mean differences from Section 1 in percentage points, with error bars extending one **standard deviation** in each direction. These bars show the variability due to noise with the same split and model seed. To measure variability across different samples, we would also need to change who is in the test set.

The **privacy–utility trade-off** differs by task. Estimating the joint table depends entirely on the two randomized responses, and debiasing amplifies the noise. Predicting income is still possible using attributes such as Education, Occupation, or Capital Gain. The results measure performance on Adult with a fixed split. They do not measure how much predictive signal each attribute contributes. Other variables may also reveal information about Age or Sex. The privacy budget applies to the two responses with the other columns held fixed. This experiment provides no privacy guarantee for the entire row or for a person's inclusion in the dataset.

## 6. Likely questions for the oral presentation

- **Why handle Age and Sex separately at first?** Each attribute has two categories and can use the same **binary randomized response** as in the lab. We then combine the transition probabilities to estimate the counts in the four cells.
- **What is the budget at $\varepsilon=1$?** It is 1 per attribute and 2 per person for the pair. **Sequential composition** applies because both responses come from the same person.
- **What does the Kronecker product do?** It gives the probabilities of transitions between pairs of categories. For example, the probability of changing Age and keeping Sex is $(1-p)p$.
- **Why don't we use the reported counts directly?** The average reported counts differ from the true counts because noise redistributes people between groups of different sizes. We solve the system defined by the transition matrix to get estimates centered on the true counts.
- **Is an unbiased estimator always accurate?** Its mean is correct. At $\varepsilon=0.1$, a single survey can produce estimates that are far from the true counts or even negative because inversion amplifies fluctuations.
- **What data does the private model receive?** It learns from randomized Age and Sex values alongside the observed values of the other attributes and income. In the main test, it also receives randomized Age and Sex values.
- **Why test on the same people?** We keep the same rows and labels in both versions. With a fixed test set, the comparison reflects the effect of randomization and of fitting the model to the randomized responses.
- **Why does accuracy change less than the counts?** The classifier has other predictors. The Age × Sex table is based only on the two randomized attributes.
- **What does LDP protect in this experiment?** The mechanism bounds the information conveyed by the two randomized responses. The other attributes can still reveal information, and the presence of a row is still observable.
- **Why train five times but count 50 times?** Counting is fast. Five training runs give an idea of the spread caused by the randomized responses at a reasonable cost, with the same split each time.
