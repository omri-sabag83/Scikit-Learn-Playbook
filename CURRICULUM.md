# Scikit-Learn Playbook — Learning Program

**Goal:** working, defensible scikit-learn knowledge for analyst work: driver
analysis, honest model evaluation, and risk scoring. Enough to build a model,
evaluate it without fooling yourself, explain what drives it, and turn it into
a score someone can make decisions with. Not a deep dive into machine learning.

**Starting point:** a Product Analyst background (B2C marketplace, B2B security),
comfortable with SQL, Python, and statistics (hypothesis tests, confidence
intervals, regression basics, all covered in the A/B Testing Playbook). New
ground here: the scikit-learn modelling workflow, and the discipline of
*predictive* evaluation, where the question is "how well will this work on
data it hasn't seen?", not "is this coefficient significant?".

**Scope boundary:** Part I (Modules 1–6) leaves out clustering, heavy
hyperparameter tuning and ensemble variants; Part II (Modules 7–9) covers those
three. Part III (Module 10) adds one neural network, compared with Part II's
models on the same table data. Neural networks for images, audio or text are
out of scope.

---

## Progress

`🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩` **100% complete (10/10 modules)**

⬜ Not started · 🟨 In progress · 🟩 Completed

| # | Module | Status | Completed On |
|---|--------|--------|---------------|
| 1 | The Modelling Workflow: Splits, Pipelines, Cross-Validation & Leakage | 🟩 Completed | 2026-09-24 |
| 2 | Regression for Driver Analysis | 🟩 Completed | 2026-09-25 |
| 3 | One Tree Model, Interpreted with Permutation Importance | 🟩 Completed | 2026-09-26 |
| 4 | Evaluation Metrics under Class Imbalance | 🟩 Completed | 2026-09-27 |
| 5 | Calibration: Can You Trust the Probabilities? | 🟩 Completed | 2026-09-28 |
| 6 | The Risk Score: Building It and Deciding Whether to Trust It | 🟩 Completed | 2026-09-30 |
| 7 | Clustering for Segmentation *(recap)* | 🟩 Completed | 2026-12-07 |
| 8 | Hyperparameter Tuning | 🟩 Completed | 2026-12-09 |
| 9 | Ensemble Variants | 🟩 Completed | 2026-12-12 |
| 10 | Neural Networks on Table Data | 🟩 Completed | 2026-12-16 |

---

## How this program works

Each module has:
- **Concepts**: what you need to understand, not just recite
- **Why it matters**: the real-world consequence of not knowing it, in analyst terms
- **Worked example**: a concrete illustration on real data
- **Resources**: optional, time-boxed, verified links; the in-module content is
  designed to be enough on its own
- **Exercise type**: delivered fully worked and explained, for review (the same
  convention as the A/B Testing Playbook)
- **Interview angle**: how it tends to come up in analyst interviews

**Recap module** (Module 7 only): its topic is already covered in an earlier
repo, so the module is deliberately shorter: a short concept summary, the
earlier repo's *printed* numbers with a link to the exact notebook and section,
one compact recomputation on this playbook's dataset, and key takeaways. The
full treatment lives at the link.

**Standards applied in every notebook:** findings tagged **Observation** (what
the data shows), **Hypothesis** (a proposed explanation, not yet tested) or
**Conclusion** (what the evidence supports). Correlation vs. causation stated
explicitly for every driver. No evaluation ever touches data the model was fitted
on. Every printed statistic gets a plain-English sentence.

**Datasets** (both public, licensed CC BY 4.0, which allows reuse with attribution):
- **UCI Default of Credit Card Clients** (Yeh & Lien, 2009): Modules 2–10, the
  running dataset. 30,000 Taiwanese card holders (2005), 22.1% defaulted the
  following month. Credit scoring is the classic risk-score use case.
- **UCI Bank Marketing** (Moro, Laureano & Cortez, 2011): Module 1 only. 45,211
  telemarketing calls, 11.7% subscribed. Why the switch: it contains a real,
  documented leaky feature (`duration`), which teaches leakage better than a
  made-up example.

**The locked split** (Modules 2–10): the credit data is split once, with a fixed
seed, into 60% training / 20% validation / 20% testing (see `common.py`). Modules 2–5
compare models only on cross-validation and the validation set. The test set is
used exactly once in Part I, in Module 6. Looking at the test set repeatedly while making
choices is the modelling equivalent of peeking at an A/B test. In Part II,
Modules 7 and 8 never use the test set, and Module 9 uses it once, for its final
model only. In Part III, Module 10 never uses it.

---

# Part I — Driver Analysis, Evaluation and Risk Scoring

Part I builds, one module at a time, from the modelling workflow to an evaluated
risk score on the credit data (Module 1 uses the bank-marketing data).

---

## <u>Module 1 — The Modelling Workflow: Splits, Pipelines, Cross-Validation & Leakage</u>

**Concepts**
- Train/test split: why a model is judged on rows it never saw, and why the
  split is stratified (so both parts keep the same target rate)
- `Pipeline` and `ColumnTransformer`: preprocessing and model as one object, so
  every preprocessing step is fitted on training rows only
- Cross-validation (CV): k train/test splits instead of one, to average out
  the luck of a single split
- Data leakage, three kinds: (1) a feature that is only known *after* the
  outcome; (2) preprocessing fitted on all rows before splitting; (3) a random
  split when the real use is predicting the *future*

**Why it matters**
A leaky model looks excellent in the notebook and fails in production, and the
analyst who shipped it owns that failure. Every later module's evaluation is
only as honest as this workflow.

**Worked example**
Bank Marketing: predicting whether a call ends in a subscription. With the
call's `duration` as a feature, 5-fold CV gives an AUC (area under the ROC
curve, defined in the notebook) of about 0.91. Without it, about 0.77. But
duration is only known once the call has ended, i.e. after the outcome. The
0.91 model cannot exist at decision time.

**Resources**
- [Common pitfalls and recommended practices, §12.2 Data leakage](https://scikit-learn.org/stable/common_pitfalls.html)
  (scikit-learn user guide, ~15 min, verified).
- [Leakage in Data Mining: Formulation, Detection, and Avoidance](https://dl.acm.org/doi/10.1145/2382577.2382579)
  (Kaufman, Rosset, Perlich & Stitelman, ACM TKDD 2012, verified). Skim
  sections 1–2 (~20 min): the standard definition of leakage, with real
  competition examples.

**Exercise type:** find-the-leak drills: given a set of candidate features and
preprocessing steps, classify each as safe or leaky and say why.

**Interview angle:** "Your model has 99% accuracy. What do you check first?" /
"How would you validate this model?"

---

## <u>Module 2 — Regression for Driver Analysis</u>

**Concepts**
- Linear regression (continuous target) and logistic regression (binary target)
  in scikit-learn, and reading their coefficients (for logistic: log-odds and
  odds ratios)
- scikit-learn is built for prediction: its `LogisticRegression` reports no
  p-values or confidence intervals (CIs), and by default applies a penalty that
  pulls coefficients toward zero (negligible with large samples, noticeable with
  small ones). statsmodels is built for inference: unpenalized estimates with
  p-values and CIs
- Standardized coefficients, to compare drivers measured in different units
- Multicollinearity (the six monthly repayment-status columns move together)
  and VIF (Variance Inflation Factor)
- A driver is an association inside this data, not a cause

**Why it matters**
"What drives default / churn / conversion?" is the most common modelling
question an analyst gets. Answering it with coefficients pulled toward zero by a
penalty (scikit-learn's default, above), or reading a coefficient as a causal
effect, is a common and costly mistake.

**Worked example**
Logistic regression of next-month default on repayment history, credit limit,
bill and payment amounts, and personal attributes: the same model fitted in
scikit-learn (for prediction) and in statsmodels (for inference). With 18,000
training rows the two agree almost exactly; on a 300-row sample, the default
penalty visibly shrinks scikit-learn's coefficients. Odds ratios then translate
the key driver into a plain-English sentence.

**Resources**
- [Regression and Other Stories](https://avehtari.github.io/ROS-Examples/)
  (Gelman, Hill & Vehtari, 2020; free PDF linked from the book's homepage,
  verified). Ch. 10 "Linear regression with multiple predictors" and Ch. 13
  "Logistic regression", ~45 min each, optional.

**Exercise type:** interpret-the-output drills: turn a statsmodels summary into
driver statements, each tagged Observation/Hypothesis/Conclusion, with the
causal caveat stated.

**Interview angle:** "How would you find what drives churn?" / "How do you
interpret a logistic regression coefficient?"

---

## <u>Module 3 — One Tree Model, Interpreted with Permutation Importance</u>

**Concepts**
- A decision tree as a set of if/then splits; a Random Forest as many trees
  averaged (one model, used as-is, not a tour of ensembles)
- What a tree captures that a linear model misses: thresholds and interactions
- Impurity-based importance (built into the forest) vs. permutation importance
  (measured on the validation rows), and why the first is biased
- Overlapping columns share or hide their importance, so overlapping columns
  are shuffled together as a group

**Why it matters**
"Which columns matter most?" is the tree-model version of driver analysis. The
default importance plot is the one most often shown, and the one most often
wrong.

**Worked example**
A Random Forest on the credit data, compared with Module 2's logistic
regression on validation AUC. Then the forest's built-in importances vs.
permutation importances on the validation set, and grouped permutation of the
six correlated repayment-status columns.

**Resources**
- [Permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html)
  (scikit-learn user guide §5.2, ~15 min, verified). Covers exactly the two
  traps in this module: impurity bias and correlated features.

**Exercise type:** compare-and-reconcile: where the forest's drivers agree or
disagree with Module 2's regression, and why.

**Interview angle:** "How do you explain a black-box model (one whose internal
reasoning can't be read directly, like a forest) to a stakeholder?" / "What's
wrong with the **built-in importance ranking** a model gives you by default?"
(interviewers often phrase it as "what's wrong with feature importance?")

---

## <u>Module 4 — Evaluation Metrics under Class Imbalance</u>

**Concepts**
- Accuracy's trap: predicting "nobody defaults" is right 78% of the time here
  (because 77.9% of clients paid)
- Confusion matrix, precision ("of those flagged, how many defaulted?"),
  recall ("of those who defaulted, how many did we flag?")
- ROC-AUC vs. PR-AUC (areas under the Receiver Operating Characteristic and
  Precision-Recall curves), and why a random model's PR-AUC equals the
  prevalence (the share of defaulters)
- The cut-off that turns scores into yes/no is a business decision, separate
  from the model
- `class_weight` (a setting that makes the model count each defaulter more
  heavily while learning): what it changes (the ranking of clients barely, the
  scores a lot, which Module 5 cares about)

**Why it matters**
Most analyst modelling targets are rare events (fraud, churn, default, a
security incident). Reporting a metric that looks good regardless of the model's skill is
the evaluation version of leakage (Module 1: a result that looks good for a
reason that won't hold in real use).

**Worked example**
A prevalence sweep: the same model scored on validation sets where defaulters
are made progressively rarer (by randomly removing some of them), from 22% to
about 2%. ROC-AUC barely moves, while PR-AUC falls, because precision depends on
how rare defaulters are. Same model,
same data: a controlled demonstration of what each metric does and doesn't see.

**Resources**
- [The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0118432)
  (Saito & Rehmsmeier, PLOS ONE 2015, open access, verified). Introduction +
  figures, ~20 min.

**Exercise type:** metric-choice cases: for a given business problem and share
of defaulters, which metric and cut-off, and why.

**Interview angle:** "Why not use accuracy?" / "ROC-AUC or PR-AUC for fraud?"

---

## <u>Module 5 — Calibration: Can You Trust the Probabilities?</u>

**Concepts**
- Ranking (does the model give riskier clients higher scores?) vs. calibration (when it
  says 30%, do about 30% default?). They are different properties
- Reliability diagrams and the Brier score
- Why anything trained with `class_weight` comes out miscalibrated (forests can
  be too, though Module 3's plain forest turns out well calibrated on this data)
- Two ways to correct scores, sigmoid vs. isotonic (scikit-learn packages them as
  `CalibratedClassifierCV`), and why the correction must be learned on rows the
  model was not trained on

**Why it matters**
A risk score is used as a probability: for expected-loss arithmetic, pricing,
and "flag everyone above 20%". If the probabilities are off, every decision
built on them is off, even when the ranking is excellent.

**Worked example**
Reliability diagrams for logistic regression, Module 3's plain forest and Module 4's
balanced forest on the validation rows, then the balanced forest corrected, with
the Brier score for each. Plus a test of the rule itself: the same correction
learned on training rows vs. validation rows, for a forest that memorises and for
one that doesn't.

**Resources**
- [Probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
  (scikit-learn user guide §1.16, ~20 min, verified).

**Exercise type:** read-the-reliability-diagram drills: over/under
confident, where, and what it would cost.

**Interview angle:** "Your model says 30% risk. What does that mean, and how
would you check it?"

---

## <u>Module 6 — The Risk Score: Building It and Deciding Whether to Trust It</u>

*Checkpoint: this module builds on Modules 1–5, so it starts only after they are reviewed.*

**Concepts**
- From probability to points: a multi-factor scorecard on the log-odds scale
  ("every 20 points doubles the odds of default"), as used in credit and
  insurance scoring
- Risk bands (A–E) and the checks a score must pass: default rates rise steadily
  from band A to band E, with margins of error; the probabilities stay honest on
  the untouched test rows; the score works equally well across groups of clients
- Choosing a cut-off under explicit cost assumptions (cost of a missed default
  vs. cost of a wrongly declined client)
- Fairness: lending laws forbid scoring on sex or marital status and restrict
  the use of age (for example the US Equal Credit Opportunity Act), so the score
  leaves all three out, and is then checked for working equally well across
  those groups
- The target itself is undefined in the source data (what counts as "default" is
  never specified, found in Module 2), so the score predicts "what the bank
  labelled default", a limit to state alongside every result
- Ranges for the headline grades, from re-drawn groups of test clients (the
  bootstrap, as in Modules 1 and 3)

**Why it matters**
This is where the model becomes a decision tool. It's also the result that
needs the most scrutiny, so the results of all three of its checks are
independently verified (a fresh agent that sees only the claim and the data).

**Worked example**
The final points score evaluated once on the locked test rows: band table,
honesty check, cost-based cut-off, and checks across groups of clients, each
finding tagged.

**Resources**
- [formatpoints: format scorecard points and scaling](https://www.mathworks.com/help/finance/creditscorecard.formatpoints.html)
  (MathWorks documentation, verified, ~10 min). How "points to double the odds"
  scaling turns a model's log-odds into scorecard points.
- [Equal Credit Opportunity Act](https://www.ftc.gov/legal-library/browse/statutes/equal-credit-opportunity-act)
  (US Federal Trade Commission, verified, ~5 min). The US law behind leaving sex,
  marital status and age out of credit decisions.

**Exercise type:** a short score memo: what the score is, how well it works,
where it shouldn't be trusted.

**Interview angle:** "How would you build a risk score for X?" / "How would you
know if the score stopped working?"

---

# Part II — Clustering, Tuning and Ensembles

Part II adds the three topics Part I left out. It uses the same credit data and
the same locked split as Part I.

---

## <u>Module 7 — Clustering for Segmentation</u> *(recap)*

**Covered in:**
- Product Analytics Playbook,
  [`09_segmentation.ipynb`](https://github.com/omri-sabag83/Product-Analytics-Playbook/blob/main/09_segmentation.ipynb),
  "Part 3 — What k-means does with and without groups (simulated)" and
  "Part 4 — k-means on the store's buyers"

**Recap:** k-means splits rows into k groups, each row going to the nearest
group centre; columns are standardized first, so no column dominates the
distance. k-means always returns k groups, even when the data has none, so a
clustering gets two checks: the silhouette (how well separated the groups are)
and stability (whether different random starts give the same groups, measured
with the ARI, the adjusted Rand index). Clusters describe; they don't explain.

**Compact recompute:** k-means on the credit training rows' card-use behaviour
(credit limit, share of the limit used, share of the bill repaid, months late),
with k chosen by the two checks. Then each cluster's default rate: a column the
clustering never saw, used as an outside check that the clusters differ in
something that matters, once with months late among the clustered columns and
once without it.

---

## <u>Module 8 — Hyperparameter Tuning</u>

**Concepts**
- Settings vs. learned values: a **hyperparameter** is a setting chosen before
  training (e.g. a forest's smallest leaf), while the model learns everything else
  from the data
- **Grid search** (every combination of a short list of values) and **random search**
  (random combinations drawn from ranges), each graded by cross-validation (CV)
  on the training rows, with scikit-learn's `GridSearchCV` and
  `RandomizedSearchCV`
- The cost in computing time: every combination trains one model per CV fold
- How much the winner really beats the runner-up: differences between combinations
  compared with the fold-to-fold spread of the CV grades, and checked on the
  validation rows, which the search never used

**Why it matters**
A model with its library's default settings can be far from its best, and a
long search can also "win" by less than the noise in its own grades. A small first search, a few values against the default, shows which of the two you are in before a long search spends its cost. After any search, a winner that leads by less than the noise is not worth switching to.

**Worked example**
Module 3's forest on the credit data: the default settings, Module 3's
hand-picked setting (4 values tried on the validation rows), then a grid search
and a random search over two settings, the smallest leaf and the number of
columns each question in a tree may choose from, with the same budget of fits. The winner is then
checked on the validation rows against Module 3's forest.

**Resources**
- [Tuning the hyper-parameters of an estimator](https://scikit-learn.org/stable/modules/grid_search.html)
  (scikit-learn user guide §3.2, ~20 min, verified).
- [Random Search for Hyper-Parameter Optimization](https://www.jmlr.org/papers/v13/bergstra12a.html)
  (Bergstra & Bengio, Journal of Machine Learning Research 2012, open access,
  verified). Introduction and Figure 1, ~15 min: why random search often beats a
  grid when only a few settings matter.

**Exercise type:** is-it-worth-tuning cases: given a search's results table,
decide whether the winner really beats the starting combination, and why.

**Interview angle:** "How do you tune a model's hyperparameters?" / "Your grid
search found a better setting. How do you know it's really better?"

---

## <u>Module 9 — Ensemble Variants</u>

**Concepts**
- An **ensemble** is one model built from several models. Module 3's forest is
  one kind: many trees, each trained on its own random sample of the
  clients, with their scores averaged
- **Boosting** (scikit-learn's `HistGradientBoostingClassifier`): trees built one
  after another, each one correcting the errors of the trees before it.
  `learning_rate` sets how large each correction is. **Early stopping** stops
  adding trees once their grade on a set-aside part of the training clients
  stops improving
- Combining different models: **voting** (the average of the models' scores)
  and **stacking** (a logistic regression learns how much weight each model's
  score gets), with scikit-learn's `VotingClassifier` and `StackingClassifier`
- Judging a gain: each candidate's lead over Module 3's forest on the validation
  rows, checked on 300 made-up groups of validation clients as in Module 8, then
  one grade of the final model on the test rows

**Why it matters**
Boosting often scores best on tables like this one, and combining models looks
like free accuracy. But each adds cost: more settings to tune, more training
time, and a model that is harder to explain. A gain smaller than the noise in
its grade does not pay for that cost.

**Worked example**
On the credit data: Module 3's forest and a logistic regression as references,
boosting tuned with Module 8's random search, then voting and stacking of all
three. Each candidate's lead over the forest is checked on the validation rows,
and the final model is graded once on the test rows.

**Resources**
- [Ensembles: Gradient boosting, random forests, bagging, voting, stacking](https://scikit-learn.org/stable/modules/ensemble.html)
  (scikit-learn user guide §1.11, verified). Read §1.11.1.1 "Histogram-Based
  Gradient Boosting", §1.11.4 "Voting Classifier" and §1.11.6 "Stacked
  generalization", ~30 min.

**Exercise type:** is-the-ensemble-worth-it cases: given each candidate's
validation lead, decide which model to keep, and why.

**Interview angle:** "What's the difference between a random forest and
gradient boosting?" / "Your stacked model beats the forest by a tiny margin in AUC
(area under the receiver operating characteristic curve, Module 1). Do you ship it?"

---

# Part III — Neural Networks on Table Data

Part III adds one neural network and compares it with Part II's models. It uses
the same credit data and the same locked split as Parts I and II.

---

## <u>Module 10 — Neural Networks on Table Data</u>

**Concepts**
- A **neural network** (scikit-learn's `MLPClassifier`): the columns feed a
  layer of **hidden units**. Each unit takes a weighted sum of the columns and
  sets a negative sum to 0. The output takes a weighted sum of the units and
  turns it into a score between 0 and 1. A logistic regression is the same model
  with no hidden layer
- How a network learns: it starts from random weights, then takes many small
  steps, each one lowering its error on a small batch of training clients.
  `learning_rate_init` sets the size of the steps. The columns must be rescaled
  first (`StandardScaler`)
- Tuning a network with Module 8's random search, and how much its grade moves
  with its random starting weights alone
- Explaining a network: permutation importance (Module 3), side by side with the
  forest's
- Where an analyst meets neural networks: mostly as outputs that other teams
  build, which the analyst checks and slices, e.g. embeddings (lists of numbers
  that stand for a text's meaning), fraud scores, recommendations and labels on
  text

**Why it matters**
Neural networks power the AI tools an analyst uses and many of the scores other
teams hand over. On a table of clients and columns, though, they usually don't
beat tree models, and they take more tuning. Knowing both sides lets an analyst
answer "why didn't you use a neural network?" and check a network's output
without having built it.

**Worked example**
On the credit data: a network with and without rescaled columns, then the same
network with different random starting weights, then Module 8's random search.
The tuned network is compared on the validation rows with Module 3's forest,
Module 9's tuned boosting and Module 9's stacking. Its permutation importance is
compared with the forest's.

**Resources**
- [But what is a Neural Network?](https://www.3blue1brown.com/lessons/neural-networks)
  and [Gradient descent, how neural networks learn](https://www.3blue1brown.com/lessons/gradient-descent)
  (3Blue1Brown, Chapters 1 and 2 of the neural-network series, verified). Video
  lessons: what the weights and layers are, and how the small steps lower the
  error.
- [Neural network models (supervised)](https://scikit-learn.org/stable/modules/neural_networks_supervised.html)
  (scikit-learn user guide §1.17, verified). Read §1.17.1 "Multi-layer
  Perceptron" and §1.17.7 "Tips on Practical Use", ~15 min.
- [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815)
  (Grinsztajn, Oyallon & Varoquaux, 2022, open access, verified). Abstract and
  introduction, ~10 min: tree models against neural networks on 45 table
  datasets.

**Exercise type:** is-the-network-worth-it cases: given the network's grades
and importances, find what a statement claims beyond them.

**Interview angle:** "Why didn't you use a neural network for this?" / "Another
team hands you a neural network's fraud score. How do you check it?"
