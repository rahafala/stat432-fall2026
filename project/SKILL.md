---
name: random-forest-binary-classification
description: Use when asked to build, tune, evaluate, and interpret a random forest classifier for a binary response on a tabular dataset (rows = observations, columns = predictors plus one 0/1 or two-class response). Covers data checks, leakage-safe preprocessing in a scikit-learn pipeline, grid search with stratified cross-validation, cutoff selection on training data, a one-time test evaluation, feature-importance interpretation, and a 2-page report.
---

# Random forest for binary classification

## Scope

- **Use for:** a tabular dataset with observations (rows), predictors (columns), and a binary response, such as yes/no, 0/1, or a two-level label.
- **Do not use for:**
  - a continuous response (regression)
  - more than two classes
  - time-series forecasting
  - text or image data
- If the response is not binary, stop and tell the user.
- **Tools:** Python with pandas, numpy, scikit-learn and matplotlib.
- **State each choice and its reason.** Whenever this skill gives an option, say which one you chose and why in one sentence, in the code comments and in the report. Do not change a choice silently. If a rule here does not fit the data, flag it and ask the user.

## 1. Data preparation

### 1.1 Checks before modeling (report each)
1. **Shape:** the number of observations and predictors. Name the response column and confirm it has exactly two classes.
2. **Types:** list the numeric and the categorical predictors.
   - Treat codes stored as numbers but meaning categories (IDs, region codes, browser codes) as categorical, and say which ones.
   - Treat boolean (True/False) predictors as categorical.
   - Keep a number numeric only when its values have a real order and size (counts, durations, rates, scores such as 0–1). If the numbers are only labels, treat the predictor as categorical.
   - Convert categorical predictors with `.astype('category')`.
3. **Missing values:** the count per column.
   - If any are missing, impute inside the pipeline: the median for numeric predictors, the most frequent level for categorical ones.
   - State the method.
4. **Duplicates:** the count of duplicated rows. Keep them unless there is evidence they are errors, and state the decision.
5. **Class balance:** the count and percentage of each class.
   - If the minority class is under about 30%, say that accuracy will be misleading. This decides which metrics come first (section 3).
6. **Leakage check:** for each predictor, ask whether it would be known **before** the response happens, at the time a prediction is made.
   - Flag any predictor that is recorded after the outcome, computed from the outcome, or a near-copy of it. Also flag a single predictor that alone gives near-perfect performance or dominates the importance ranking.
   - Remove a predictor only when it clearly leaks. If it is unclear, keep it, flag it to the user, and mention it under Limitations.

### 1.2 Split first
- Split before any summary that drives a modeling decision:
  `train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)`, with a fixed integer `SEED`.
- Use the training set only for every plot, check and choice from here on. Set the test set aside until section 3.3.

### 1.3 Preprocessing: inside a pipeline, fit on training data only
Put all preprocessing in a `ColumnTransformer` inside a `Pipeline` with the model. The cross-validation then refits it within each fold, so the validation folds never leak into the preprocessing.

```python
preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
    ('num', 'passthrough', num_cols),
])
pipe = Pipeline([('prep', preprocessor),
                 ('rf', RandomForestClassifier(n_estimators=300, oob_score=True,
                                               random_state=SEED, n_jobs=-1))])
```

- **Categorical predictors:** one-hot encode them. This includes number-coded categories and booleans, because their numbers carry no meaning.
- **Rare levels:**
  - Count the levels of each categorical predictor and report the levels with very few observations (for example, fewer than 10).
  - Use `handle_unknown='ignore'` so the code does not crash when a CV fold or the test set has a level the training fold never saw. That level is then encoded as all zeros.
  - Optionally, group rare levels with `OneHotEncoder(min_frequency=...)` and state the threshold.
- **Skewness:**
  - Check the numeric predictors with histograms and `skew()`, and report the ones that are strongly right-skewed (for example, skew > 1).
  - If skew is present, transform those predictors with `FunctionTransformer(np.log1p, feature_names_out='one-to-one')` inside the pipeline, or with another method if you state it.
  - **Note:** a random forest splits on rank order, so a monotone transform like log1p does not change its splits or predictions. Say so in the report. Keep the transform only when the user requires it or for consistency with other models; otherwise skip it and give this reason.
- **Scaling:** a random forest does not need standardization. Do not scale unless the user asks.

## 2. Fitting

- **Cross-validation:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)`. Use the same folds for every tuning step and for the cutoff search.
- **Grid search:** `GridSearchCV(pipe, param_grid, scoring=<primary metric>, cv=cv, n_jobs=-1)`, fit on the training set only. Use the same `n_jobs=-1` in the forest and in the grid search.
  - With an imbalanced response, use `scoring='f1'`. With a balanced one, use `'accuracy'` or `'roc_auc'`. State which.
  - A starting grid to adjust to the data size:

    ```python
    param_grid = {
        'rf__max_features':      ['sqrt', 'log2', 0.2, 0.35, 0.5],  # predictors tried per split
        'rf__min_samples_leaf':  [1, 2, 5, 10],                     # minimum node size
        'rf__min_samples_split': [2, 5, 10, 20],
    }
    ```

  - Explain each hyperparameter in one line in the code.
  - A float `max_features` is a fraction of the encoded columns, rounded down.
  - Run the grid **once**; do not extend it. If a best value is at the edge of its grid, report it in the report and mention it under Limitations.
- **Number of trees:** fix `n_estimators=300` rather than tuning it. Check that the OOB error has levelled off.
- **Report:** `best_params_` and `best_score_` (the mean CV score at the default cutoff of 0.5).
- **OOB check:** OOB error = `1 - best_rf.oob_score_`, which is an accuracy-based error. Compare it with the CV accuracy, not the CV F1.
- **Class imbalance:** handle it with the primary metric (F1) and the tuned cutoff (section 3.2).
  - **Optional oversampling run:** a second run with random oversampling of the minority class inside an `imblearn` pipeline, so that only the training folds are resampled:
    `ImbPipeline([('prep', preprocessor), ('ros', RandomOverSampler(random_state=SEED)), ('rf', ...)])`. Repeat the grid search and cutoff search with it. Skip the OOB check for this run, because duplicated rows land in their own OOB sample.
  - **Keep the test set to one use:** choose between the plain and the oversampled model by their training CV F1 at their tuned cutoffs, **not** by the test set. Evaluate only the chosen model on the test set, and report the CV comparison.
  - State the option in the report in this form: "Class imbalance (X% positives) was handled by scoring the grid search with F1 and choosing the probability cutoff (C) that maximizes out-of-fold F1 on the training set; [no resampling was used / a random-oversampling run was compared by training CV F1 and the <plain/oversampled> model was kept], so the test set was used only once."

## 3. Evaluation

### 3.1 Metrics and why

| Metric | Computed from | Why |
|---|---|---|
| F1 (primary when imbalanced) | 0/1 predictions at the chosen cutoff | Balances precision and recall on the minority class |
| Accuracy | 0/1 predictions | Easy to read, but misleading when the classes are imbalanced. Compare it with the majority-class rate |
| ROC-AUC | predicted probabilities | Ranking quality, independent of the cutoff |
| Confusion matrix | 0/1 predictions | Shows the counts of each type of error |

### 3.2 Choose the probability cutoff on training CV only
- Get out-of-fold probabilities: `cross_val_predict(best_pipe, X_train, y_train, cv=cv, method='predict_proba')[:, 1]`.
- Scan cutoffs from 0.05 to 0.95 in steps of 0.01, and keep the cutoff that maximizes the primary metric.
- Never choose the cutoff on the test set.

### 3.3 Test set: used exactly once
- Predict the test probabilities with the refitted best pipeline, and apply the chosen cutoff.
- Report every metric in 3.1 and the confusion matrix, with rows = true class and columns = predicted class.
- Do not go back and retune after seeing the test results. If you must, say so in the report.

## 4. Interpretation

A random forest has **no coefficients or odds ratios**. Interpret it through feature importance and direction plots.

- **Impurity importance (MDI):** `best_rf.feature_importances_`, with names from `get_feature_names_out()`, computed on the encoded columns.
  - It is biased toward continuous predictors and toward variables with many levels.
  - A categorical predictor's importance is split across its dummy columns, so one variable can look weak when it is not.
- **Permutation importance:** the preferred ranking. Compute it on the test set with the same metric and cutoff:

  ```python
  def score_at_cutoff(est, X, y):
      return f1_score(y, est.predict_proba(X)[:, 1] >= best_cutoff)

  permutation_importance(best_pipe, X_test, y_test, scoring=score_at_cutoff,
                         n_repeats=5, random_state=SEED)
  ```

  This gives one value per original predictor: the drop in the score when that predictor is shuffled. Plot the top 10 with error bars. If MDI and permutation importance disagree, report the disagreement.
- **Direction:** importance says how much a predictor matters, not in which direction. For the top two or three predictors, use `PartialDependenceDisplay.from_estimator` or the class rates by level to show the direction. Cast the numeric predictors to float first (`X_train[num_cols] = X_train[num_cols].astype(float)`), because partial dependence fails on integer columns. This does not change the forest.
- **Correlated predictors:**
  - Correlated predictors share importance. Each can look weaker than it is, and shuffling one understates its effect because the other still carries the information.
  - Report the strongly correlated pairs (for example, |r| > 0.7 in a training-set correlation heatmap) and read their importances together.
- **Predictive, not causal:** write "X is associated with / predictive of the response", never "X causes" or "increasing X will raise the response". The data are observational.
- **Scale:**
  - Tree splits do not depend on scale, so importances can be compared without standardizing.
  - MDI still favors predictors with many possible split points. Do not compare MDI across a 0/1 dummy and a continuous variable as if they were on equal footing.
  - Permutation importance is on the metric's scale (the F1 drop) and is comparable across predictors.

## 5. Output: report template (2 pages maximum)

Write a short report with these sections. Use one or two sentences per bullet. Include only the figures and tables that support a decision or a main result, each referenced in the text. Do not add a figure for every measure: put numbers in tables and combine them where possible (for example, F1, accuracy and ROC-AUC in one metrics table, not separate plots).

1. **Problem:** what is predicted, and why it matters (two sentences).
2. **Data:** the number of observations and predictors, the response and its class balance, the numeric and categorical predictors, and the results of the missing-value and duplicate checks.
3. **Preparation:** the split, the encoding, rare levels, skewness, imbalance handling and the leakage check. Give one reason per choice.
   - *Support:* a class-balance table, or a histogram of a skewed predictor.
4. **Model and tuning:** the grid, the CV scheme, the best hyperparameters, the CV score and the OOB error.
5. **Results:** the chosen cutoff, the test metrics table, and the confusion matrix.
   - *Support:* the metrics table and the confusion matrix.
6. **Interpretation:** the top predictors from permutation importance, their direction, and notes on correlated predictors.
   - *Support:* the permutation-importance bar plot.
7. **Limitations:** for example, imbalance, rare levels, observational data (no causal claims), a single test split, importance bias, and any choice that was not tuned.

## Checklist before finishing
- [ ] The response is binary, and the checks in 1.1 (including the leakage check) are reported.
- [ ] The data were split before any modeling decision; the split is stratified with a fixed seed.
- [ ] All preprocessing is inside the pipeline, with `handle_unknown='ignore'`.
- [ ] The skewness check is reported, and the transform decision is stated with its reason.
- [ ] The grid search was run once with stratified CV, and any best value at the edge of its grid is reported.
- [ ] The cutoff was chosen on training out-of-fold predictions; the test set was used once.
- [ ] F1, accuracy, ROC-AUC, and the confusion matrix are all reported.
- [ ] Interpretation uses permutation importance and predictive (not causal) language.
- [ ] The report is at most 2 pages and has a limitations section.
