## JumpForests: Random forests for jump processes using R

Martin Bladt and Rasmus Frigaard Lemvig

### Introduction

`JumpForests` is an R package for fitting random forests for regression, classification, survival and multi-state models, the latter being the main contribution. Regression and classification forests are implemented as in (Breiman, 2001), while Random Survival Forests are implemented as in (Ishwaran et al., 2008).
The package is written using C++ via `Rcpp`.

### Installation

To install the R package, run the command

```R
remotes::install_github("martinbladt/JumpForests")
```

We expect the package to be available on CRAN in the near future. 

### Usage

Using the package is very similar to other implementations such as `randomForestSRC` (Ishwaran and Kogalur, 2023) and `ranger` (Wright and Ziegler, 2017). The primary function is `jfforest`. Fitting forests for regression, classification and survival is done as follows.

```R
# regression
data("BostonHousing", package = "mlbench")
housing_forest <- jfforest(medv ~ ., data = BostonHousing)

# classification
data("Zoo", package = "mlbench")
zoo_forest <- jfforest(type ~ ., data = Zoo)

# survival
data(veteran, package = "randomForestSRC")
veteran_forest <- jfforest(Surv(time, status) ~ ., data = veteran)
```

The function `jfforest.predict` is used for prediction. If no new data is supplied, the function simply returns internal predictions if these are already computed during fitting. If not (`save_predictions = FALSE` in `jfforest`), the internal predictions are computed from scratch. If a new dataset is supplied, predictions on this new data are computed and returned. The function `jfforest.error` works in the same way, reporting internal error when no new data is supplied and computing the error based on new data if this is supplied. For variable importance (VIMP), use the function `jfforest.vimp`. Single survival and multi-state trees (`jftree`) take the same `save_predictions` option: with `save_predictions = FALSE`, `jftree.predict` and `jftree.error` without new data compute the training predictions, censoring estimates and training errors on request, which saves memory on large data.

The main contribution of the `JumpForests` package is the extension of random forests to general multi-state models. We illustrate this using the `ebmt3` data from the `mstate` package (Putter et al., 2024). In order to fit the jump forest, the data needs to be separated into jump data and feature data.
The feature data is simply a `data.frame` of the covariates as usual. The jump data needs to be a list of lists, each containing two vectors, `states` and `times`. The `times` vector starts with the entry time (0.0 unless the observation is left-truncated, see below) and contains all jump times, while `states` contains the states the individual resides in at the corresponding time.
Right-censoring is handled by repeating the final observed state. The following code block prepares the `ebmt3` data to be used by `JumpForests`.

```R
data("ebmt3", package = "mstate")

# Convert the four event-history columns to the trajectory representation used
# by aalen_johansen() and JumpForests. The states are
#   1 = transplant (Tx), 2 = platelet recovery (PR),
#   3 = relapse or death (RelDeath).
jump_data <- lapply(seq_len(nrow(ebmt3)), function(i) {
    states <- 1L
    times <- 0

    # platelet recovery definitely takes place
    if (ebmt3$prstat[i] == 1) {
        states <- c(states, 2L)
        times <- c(times, as.numeric(ebmt3$prtime[i]))
    }
    if (ebmt3$rfsstat[i] == 1) {
        # relapse/death is an observed transition from the current state
        states <- c(states, 3L)
    } else {
        # repeating the current state at the endpoint denotes censoring
        states <- c(states, tail(states, 1L))
    }
    times <- c(times, as.numeric(ebmt3$rfstime[i]))

    list(times = times, states = states)
})

feature_data <- ebmt3[, 6:9]
```

We fit a jump forest using a minimum terminal node size of 100 and the `taroneware` splitting rule.

```R
ebmt3_forest <- jfforest(MM ~ ., data = jump_data, feature_data = feature_data, splitrule = "taroneware", min_node_size = 100)
```

To obtain error estimates as well as other relevant information about a forest, we recommend the function `print_forest`:

```R
print_forest(ebmt3_forest)
```

#### Left truncation

Observations that only enter the study after time zero (delayed entry) are supplied by replacing the initial time 0.0 with the entry time `L` and the first state with the state occupied at `L`. For example, an individual entering at time 2.5 in state 2 and censored at time 7 is given by

```R
list(times = c(2.5, 7), states = c(2L, 2L))
```

Such an observation is at risk on `(L, R]`, so its first jump or censoring time must be strictly after `L`. An individual absorbed before its entry time is kept in the data with a single time and state, e.g. `list(times = 2.5, states = 3L)`. The Nelson-Aalen estimators and the splitting rules account for the delayed entry. The initial distribution in a leaf is estimated from the observations entering at time zero; a leaf without such observations uses the estimate of its nearest ancestor. If no observation enters at time zero, supply a known initial distribution, e.g. `initial_distribution = c(1, 0, 0)`, to obtain initial distributions and occupation probabilities.

Prediction errors and variable importance weight each observation by the inverse of its estimated probability of being observed. An individual is scored from its entry time on, with weight `1 / H(t)` while under observation and unabsorbed, where `H(t) = P(L <= t < R | x)` is the probability of being under observation, and weight `1 / H(T-)` after an observed absorption at time `T`. In every leaf, `H(t) = Y(t+) / (n S(t))` with `Y(t+)` the number under observation and unabsorbed just after `t`, `n` the number of observations in the leaf and `S` the delayed-entry Kaplan-Meier estimator of the time to absorption. No assumption on the dependence between entry and censoring times is needed, and without left truncation `H` is exactly the Kaplan-Meier estimator of the censoring survival function, so the errors coincide with the usual inverse probability of censoring weighted errors. These errors need observations entering at time zero.

Survival data with delayed entry are given in the counting-process form `Surv(entry, time, status)`, with the columns of `Surv()` taken in the order of the formula:

```R
truncated_forest <- jfforest(Surv(entry, time, status) ~ x1 + x2, data = survival_data)
```

An observation is at risk on `(entry, time]`. Survival is the two-state (alive to dead) special case of the multi-state model with known initial distribution `c(1, 0)`, and the survival forests handle delayed entry exactly as the corresponding two-state forests: the cumulative hazards, the log-rank splitting rules, the probabilities of being under observation and the Brier and Kullback-Leibler errors and importance agree. The C-index compares a pair only if the longer-lived observation entered before the earlier event time; it remains available without observations entering at time zero, while the Brier and Kullback-Leibler errors are then `NA`.

#### Aggregation

By default (`aggregation = "estimator"`), a survival or multi-state forest averages the estimators of the leaves containing an observation, so every tree stores Nelson-Aalen estimators (and censoring curves) on the full time grid in each of its leaves. With `aggregation = "component"`, the trees store only which training observations make up each leaf, and a prediction is the leaf estimator of the training sample weighted by the forest weights `w_i(x) = (1 / B) sum_b c_ib(x) / |L_b(x)|`: the weighted Nelson-Aalen estimator, initial distribution and censoring curve (probability of being under observation with left truncation). This needs memory proportional to the number of trees times the sample size instead of the number of leaves times the length of the time grid, at the cost of computing the weighted estimators at prediction time:

```R
component_forest <- jfforest(MM ~ ., data = jump_data, feature_data = feature_data, aggregation = "component")
weights <- jfforest.weights(component_forest)   # the OOB forest weights, one row per positive weight
```

The trees are the same under both aggregations, a forest of one tree predicts the same, and variable importance, which is computed tree by tree, does not depend on the aggregation. `jfforest.weights` returns the out-of-bag weights of the training observations (used by the out-of-bag predictions and errors), the weights of all trees (`oob = FALSE`), or the weights of new observations. Under both aggregations, the survival and multi-state errors (`jfforest.error`, `jftree.error`) are computed a block of observations at a time, without a matrix of predictions for all observations.

For more in-depth examples of how to use the package for multi-state models, see [Example.html](Example/Example.html) or [Example.rmd](Example/Example.rmd).

### References

* Breiman, L. (2001). Random forests. Machine Learning, 45:5-32.
* Ishwaran, H., Kogalur, U. B., Blackstone, E. H., & Lauer, M. S. (2008). Random survival forests. Annals of Applied Statistics 2:841-860.
* Ishwaran H. and Kogalur U.B. (2023). Fast Unified Random Forests for Survival, Regression, and Classification (RF-SRC), R package version 3.2.0.
* Wright M. N. and Ziegler A. (2017). ranger: A Fast Implementation of Random Forests for High Dimensional Data in C++ and R, Journal of Statistical Software 77, 1.
* Putter H. et al. (2024). mstate: Data Preparation, Estimation and Prediction in Multi-State Models, R package version 0.3.3.

