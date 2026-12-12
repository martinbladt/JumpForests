#nolint start: line_length_linter

#' Fit a JumpForests tree
#'
#' Fits a single regression, classification, survival, or multi-state tree.
#'
#' @param formula Model formula: `y ~ x1 + x2` for regression or classification,
#'   `Surv(time, status) ~ x1 + x2` for survival, `Surv(entry, time, status) ~
#'   x1 + x2` for survival data with delayed entry (see the section on left
#'   truncation), or `MM ~ x1 + x2` for multi-state models. The arguments of
#'   `Surv()` are column names of `data`, taken in the order of the formula
#'   whatever the order of the columns; with `~ .`, every other column is a
#'   feature. Survival times must be finite and non-negative. As in
#'   `survival::Surv()`, the status is numeric `0`/`1` (`1` for an event, `0`
#'   for censoring), numeric `1`/`2` (`2` for an event; assumed when its largest
#'   value is `2`), or logical (`TRUE` for an event); missing values and other
#'   codings, such as factors, are errors. A numeric
#'   response selects regression; a factor, character, or logical response
#'   selects classification. Convert numeric class labels to a factor to fit
#'   a classification tree. Numeric features are treated as continuous;
#'   factor, character, and logical features are treated as categorical.
#' @param data Training data. A data.frame including both responses and features for regression,
#'   classification and survival. For multi-state models, a list of lists (one for each
#'   observation), each containing two vectors, `"times"` (observed jump times) and
#'   `"states"` (the state occupied at the corresponding time). The states must be encoded
#'   as integers `1, ..., K`. Repetition of the final state indicates censoring. The first
#'   time is the entry time: zero for an observation followed from time zero and the
#'   left-truncation time `L > 0` otherwise, with the state occupied at `L` as the first
#'   state. Times must be non-decreasing, and the first jump or censoring time must be
#'   strictly after the entry time. See the section on left truncation below.
#' @param feature_data Feature data as a data.frame. Only required for multi-state models.
#' @param splitrule Splitting rule. `NULL` uses the model-specific defaults
#'   below. For regression, choose `"mse"` (default),
#'   `"variance"` (an alias for `"mse"`), `"mae"`, `"binomial"`,
#'   `"negativebinomial"`, `"poisson"`, `"gamma"`, `"inversegaussian"`,
#'   `"tweedie"`, or `"huber"`. Binomial responses must lie in `[0, 1]`;
#'   negative-binomial and Poisson responses must be non-negative integers;
#'   Gamma and inverse-Gaussian responses must be positive. Tweedie support
#'   follows its power: real for \eqn{\xi \le 0}, non-negative counts at
#'   \eqn{\xi = 1}, non-negative for \eqn{1 < \xi < 2}, and positive for
#'   \eqn{\xi \ge 2}. For classification, choose `"gini"` (default), `"entropy"`,
#'   `"misc"`, `"twoing"` or `"hellinger"`. For survival, choose `"logrank"`
#'   (default), `"approxlogrank"` or `"conserve"`. For multi-state models,
#'   choose `"logrank"` (default), `"gehan"`, `"taroneware"`, `"approxlogrank"`,
#'   `"conserve"`, `"petoprentice"` or `"flemingharrington"`. Choosing `"flemingharrington"`
#'   allows for specifying the weights, see the options `"fh_weights_a"` and
#'   `"fh_weights_b"`. For survival and multi-state models, a split whose
#'   log-rank type statistic is zero, showing no difference between the
#'   daughters, is not made.
#' @param splitrule_par Numeric scalar for parameterised regression rules:
#'   negative-binomial size \eqn{k > 0} (default 1), Tweedie power
#'   \eqn{\xi \le 0} or \eqn{\xi \ge 1}, or Huber threshold
#'   \eqn{\delta > 0}. It is required for Tweedie and Huber and must be `NULL`
#'   for every other rule and model type. The default is `NULL`.
#' @param mtry Number of randomly selected candidate features at each split.
#'   `NULL` uses `ceiling(sqrt(p))`, where `p` is the number of features.
#' @param min_node_size Minimum number of observations required in each
#'   daughter node for a split, at least 1. For honest trees, it counts the
#'   estimation observations (see `honest`). `NULL` uses 5 for regression, 1
#'   for classification, 15 for survival, and 20 for multi-state models.
#' @param max_depth Maximum depth of the tree, where the root has depth zero.
#'   `NULL` (the default) imposes no depth limit.
#' @param nsplits Number of randomly sampled candidate thresholds per
#'   continuous feature, or candidate partitions per categorical feature.
#'   Defaults to 10; fewer candidates are used if fewer distinct splits exist.
#' @param honest Whether to split the observations into approximately equal
#'   sets for choosing splits and estimating leaf predictions. Defaults to
#'   `FALSE`, which uses the same observations for both tasks. In an honest
#'   tree, `min_node_size` applies to the estimation observations: a split is
#'   made only if each daughter keeps at least `min_node_size` estimation
#'   observations and at least one observation for choosing splits, so every
#'   leaf estimates from at least `min_node_size` observations.
#' @param seed Random seed. `NULL` draws a seed using R's current random-number
#'   state; supply a seed for reproducible fitting.
#' @param num_event_times Maximum number of times in the prediction grid for
#'   survival and multi-state models. The default, 0, retains the full grid.
#'   A positive value coarsens the grid when necessary; the resulting times
#'   are stored in `unique.event.times`.
#' @param state_weights Numeric vector of finite non-negative weights, one
#'   per state in the order `1, ..., num_states`, for multi-state error
#'   calculations. Supplied weights are used directly for all scores and are
#'   not normalised. `NULL` uses `1 / num_states` per state for Brier and
#'   spherical scores and 1 per state for Kullback-Leibler loss. These weights
#'   affect error calculations, not splitting or prediction.
#' @param fh_weights_a Optional finite non-negative Fleming--Harrington
#'   a-exponents, one for each state `1, ..., num_states`. `NULL` uses one for
#'   every state. Only valid for multi-state trees with
#'   `splitrule = "flemingharrington"`. A transition from state `s` is weighted
#'   at event time \eqn{t} by \eqn{p_s(t-)^{a_s}(1-p_s(t-))^{b_s}}, where
#'   \eqn{p_s(t-)} is the estimated occupation probability of state `s`
#'   in the parent node just before \eqn{t}.
#' @param fh_weights_b Optional finite non-negative Fleming--Harrington
#'   b-exponents, with the same ordering and default as `fh_weights_a`.
#' @param initial_distribution Optional known initial distribution for
#'   multi-state models: a vector of probabilities, one per state in the order
#'   `1, ..., num_states`, summing to one. It is used in every leaf instead of
#'   the estimated initial distribution (for example `c(1, 0, 0)` when every
#'   individual starts in state 1 for a three-state model), also without left 
#'   truncation. `NULL` (the default) estimates the initial distribution from
#'   the observations entering at time zero.
#' @param save_predictions Whether to compute and store the training
#'   predictions, censoring estimates and training errors when fitting
#'   survival and multi-state trees. Defaults to `TRUE`. `FALSE` defers these
#'   calculations: the corresponding fields are `NULL`, and
#'   [jftree.predict()] and [jftree.error()] without `new_data` compute them
#'   on request, with the same results as an eagerly fitted tree. This saves
#'   memory and time on large data: the stored training censoring estimates
#'   alone have one row per observation and one column per time in
#'   `censoring.times` (every distinct entry, event and censoring time), and
#'   the training errors need the same. Regression and classification trees
#'   always store predictions and errors, regardless of this flag.
#'
#' @section Left truncation:
#'   Multi-state observations may enter after time zero (delayed entry). An
#'   observation with entry time `L` and censoring time `R` is at risk on
#'   `(L, R]`, which is how the Nelson--Aalen estimators and the splitting rules
#'   handle left truncation; entry and censoring times must be independent of
#'   the jump process given the features. Observations absorbed before their
#'   entry time are kept in the data, entering in their absorbing state (a
#'   path with a single time and state).
#'
#'   The initial distribution in a leaf is estimated from the leaf's observations
#'   entering at time zero, as the share of them starting in each state. A leaf
#'   without such observations uses the estimate of its nearest ancestor which has
#'   some; for honest trees, only the estimation observations are used. If no
#'   training observation enters at time zero, the initial distribution cannot be
#'   estimated: `init.available` is then `FALSE` and initial distributions and
#'   occupation probabilities are unavailable unless `initial_distribution` is
#'   supplied. The fitted object reports `left.truncation`, `num.zero.entries`,
#'   `init.available`, `initial.distribution` and `init.leaf.sources`, the number
#'   of leaves whose initial distribution is estimated, inherited from an ancestor,
#'   supplied or unavailable (summed over trees for forests). Forest predictions
#'   average the initial distributions of the trees whose leaves have one.
#'
#'   Prediction errors and variable importance weight each observation by the
#'   inverse of its estimated probability of being observed. An observation is
#'   scored from its entry time on; while unabsorbed and under observation at
#'   time `t` its weight is `1 / H(t)`, with `H(t) = P(L <= t < R | x)` the
#'   probability of being under observation, and after an observed absorption at
#'   time `T` its weight is `1 / H(T-)`. An observation entering in an absorbing
#'   state after time zero gets no weight. `H` is estimated in every leaf as
#'   `H(t) = Y(t+) / (n S(t))`, where `n` is the number of estimation
#'   observations in the leaf (including those entering in an absorbing state),
#'   `Y(t+)` the number of them under observation and unabsorbed just after `t`,
#'   and `S` the product-limit (delayed-entry Kaplan--Meier) estimator of the time
#'   to absorption. This requires no assumption on how entry and censoring times
#'   depend on each other. Without left truncation, `H` is exactly the leaf
#'   Kaplan--Meier estimator of the censoring survival function, so the errors are
#'   the usual inverse probability of censoring weighted errors. A leaf without
#'   observations entering at time zero uses the estimate of its nearest ancestor
#'   which has some, and errors are unavailable if no training observation enters
#'   at time zero. The weighted splitting rules `"petoprentice"` and
#'   `"flemingharrington"` need some observation entering at time zero or a
#'   supplied `initial_distribution`.
#'
#'   Survival observations may enter after time zero as well, with the entry
#'   times given as the first argument of `Surv(entry, time, status)`: an
#'   observation is at risk on `(entry, time]`, so entry times must be finite
#'   and non-negative and every time must exceed its entry time. Survival is the
#'   two-state (alive to dead) multi-state model with the known initial
#'   distribution `c(1, 0)`, and its Nelson--Aalen estimators, log-rank splitting
#'   rules, error weights and variable importance are those of that two-state
#'   model as described above (`"conserve"` uses the same statistic, evaluated on
#'   all observed times rather than only the event times). The C-index compares
#'   a pair only if the longer-lived observation entered before the earlier
#'   event time. Without observations entering at time zero, the C-index is
#'   still available, but the Brier and Kullback--Leibler errors are `NA` and
#'   their variable importance is unavailable. The fitted object reports
#'   `left.truncation` and `num.zero.entries`; entry times all at zero give the
#'   same model as `Surv(time, status)`.
#'
#' @return A fitted tree object as a list with class `jf_tree`. Use `print()`
#'   for a summary and `predict()` for predictions. Multi-state prediction
#'   lists print compact summaries. Training predictions are stored in
#'   `predictions`. For survival and multi-state trees, `censoring` contains
#'   leaf Kaplan-Meier estimates of the censoring survival probability, with
#'   one row per observation on `unique.event.times`. The estimates on the
#'   full censoring-time grid are in `censoring.full`, with times in
#'   `censoring.times`. For left-truncated survival and multi-state data, these
#'   are instead the leaf estimates of the probability of being under
#'   observation used by the error weights (see the section on left
#'   truncation), which reduce to
#'   the censoring survival probabilities without truncation; `NaN` marks times
#'   at which a leaf cannot estimate it. For survival and multi-state trees
#'   fitted with `save_predictions = FALSE`, the prediction, censoring and
#'   training-error fields are `NULL`; see `save_predictions`.
#' @md
#' @export
#'
# the main function for fitting trees (feature_data is only relevant for multi-state trees in which case data is a list and not a data.frame)
jftree <- function(formula, data, feature_data = NULL, splitrule = NULL, mtry = NULL, min_node_size = NULL, max_depth = NULL, nsplits = 10,
                   honest = FALSE, seed = NULL, num_event_times = 0, state_weights = NULL, fh_weights_a = NULL, fh_weights_b = NULL, splitrule_par = NULL,
                   initial_distribution = NULL, save_predictions = TRUE) {
  if (!is.logical(save_predictions) || length(save_predictions) != 1L || is.na(save_predictions)) {
    stop("save_predictions must be TRUE or FALSE")
  }
  lhs <- as.character(formula[[2]])
  splitrule_par <- normalize_splitrule_par(splitrule_par)
  max_depth <- normalize_max_depth(max_depth)
  if (lhs[1] != "MM" && (!is.null(fh_weights_a) || !is.null(fh_weights_b))) {
    stop("fh_weights_a and fh_weights_b are only valid for multi-state models")
  }
  if (lhs[1] != "MM" && !is.null(initial_distribution)) {
    stop("initial_distribution is only valid for multi-state models")
  }
  if (lhs[1] %in% c("MM", "Surv") && length(splitrule_par) > 0) {
    stop("splitrule_par is only valid for regression models")
  }
  # if seed is not set, generate a random one
  if (is.null(seed)) {
    seed <- runif(n = 1, min = 1, max = 10^6)
  }

  # if left hand side is of length 1, classification, regression or multi-state
  if (length(lhs) == 1 && lhs[1] != "MM") {
    # preprocess the entire dataset
    processed_data <- preprocess_data(data)
    response_index <- which(names(data) %in% as.character(formula[[2]])[1]) - 1
    if (formula[[3]] == ".") {
      covariates <- names(data)[-(response_index + 1)]
    } else {
      covariates <- attr(terms(formula), "term.labels")
    }
    feature_indices <- which(names(data) %in% covariates) - 1

    # by default, the number of variables tried at each split is the
    # square root of the number of covariates
    if (is.null(mtry)) {
      mtry <- ceiling(sqrt(length(covariates)))
    }

    # if the response is categorical, classification, otherwise regression
    if (processed_data$categorical[response_index + 1]) {
      if (length(splitrule_par) > 0) {
        stop("splitrule_par is only valid for regression models")
      }
      # for classification, the default minimal node size is 1
      if (is.null(min_node_size)) {
        min_node_size <- 1
      }
      # set default splitting rule
      if (is.null(splitrule)) {
        splitrule <- "gini"
      }
      result <- JFCppTree(2, processed_data$data, mtry, min_node_size, max_depth, nsplits, splitrule, honest,
                          response_index, feature_indices, processed_data$categorical,
                          processed_data$unique_values, seed, 0, splitrule_par)
      result$categorical.levels <- processed_data$categorical_levels
      result$class.levels <- processed_data$categorical_levels[[response_index + 1]]
      if (is.null(result$class.levels)) {
        result$class.levels <- paste0("class.", seq_len(result$num.classes))
      }
      colnames(result$predictions.prob) <- result$class.levels
      names(result$misc.error) <- result$class.levels
      dimnames(result$confusion) <- list(
        observations = result$class.levels,
        predicted = result$class.levels
      )
      class(result) <- c("jf_tree", "list")
      return(result)
    } else {
      # for regression, the default minimal node size is 5
      if (is.null(min_node_size)) {
        min_node_size <- 5
      }
      # set default splitting rule (mean squared error for regression)
      if (is.null(splitrule)) {
        splitrule <- "mse"
      }

      result <- JFCppTree(1, processed_data$data, mtry, min_node_size, max_depth, nsplits, splitrule, honest,
                          response_index, feature_indices, processed_data$categorical,
                          processed_data$unique_values, seed, 0, splitrule_par)
      result$categorical.levels <- processed_data$categorical_levels
      class(result) <- c("jf_tree", "list")
      return(result)
    }
    
  }
  # if left hand side is "Surv(time, status)" or "Surv(entry, time, status)", survival
  else if (lhs[1] == "Surv") {
    # the response columns in the order (time, status[, entry]), zero-based for C++
    response <- parse_surv_response(formula, data, "jftree")
    response_indices <- response$indices
    data <- response$data
    inform_survival_left_truncation(data, response_indices)
    # preprocess the entire dataset
    processed_data <- preprocess_data(data)
    
    # formula determines the type of tree, the features and the response. if the
    # user supplies ~ ., all covariates are used
    if (formula[[3]] == ".") {
      covariates <- names(data)[-(response_indices + 1)]
    } else {
      covariates <- attr(terms(formula), "term.labels")
    }
    feature_indices <- which(names(data) %in% covariates) - 1

    # by default, the number of variables tried at each split is the
    # square root of the number of covariates
    if (is.null(mtry)) {
      mtry <- ceiling(sqrt(length(covariates)))
    }
    # for survival, the default minimal node size is 15
    if (is.null(min_node_size)) {
      min_node_size <- 15
    }
    # set default splitting rule (log-rank for survival)
    if (is.null(splitrule)) {
      splitrule <- "logrank"
    }

    result <- JFCppTree(3, processed_data$data, mtry, min_node_size, max_depth, nsplits, splitrule, honest,
                        response_indices, feature_indices, processed_data$categorical,
                        processed_data$unique_values, seed, num_event_times, splitrule_par, save_predictions)
    result$categorical.levels <- processed_data$categorical_levels
    class(result) <- c("jf_tree", "list")
    return(result)
  }
  # if the left hand side is "MM", multi-state
  else if (lhs[1] == "MM") {
    if (formula[[3]] == ".") {
      covariates <- names(feature_data)
    } else {
      covariates <- attr(terms(formula), "term.labels")
    }
    feature_indices <- which(names(feature_data) %in% covariates) - 1

    # by default, the number of variables tried at each split is the
    # square root of the number of covariates
    if (is.null(mtry)) {
      mtry <- ceiling(sqrt(length(covariates)))
    }
    # for multi-states, the default minimal node size is 20
    if (is.null(min_node_size)) {
      min_node_size <- 20
    }
    # set default splitting rule (log-rank for multi-states so far)
    if (is.null(splitrule)) {
      splitrule <- "logrank"
    }

    # for multi-state trees, we need to process the feature data
    if (is.null(feature_data)) {
      stop("For multi-state trees, features have to be provided in feature_data")
    } else {
      processed_data <- preprocess_data(feature_data)
    }

    # validate the jump data and determine the number of states, max_response_length and the entry times
    jump <- validate_jump_data(data, nrow(feature_data), "jftree")
    data <- jump$data
    max_response_length <- jump$max_response_length
    num_states <- jump$num_states
    initial_distribution <- validate_supplied_initial_distribution(initial_distribution, num_states, "jftree")
    check_weighted_splitrule_initial(splitrule, jump, initial_distribution, "jftree")
    if (is.null(state_weights)) {
      state_weights <- numeric(0)
    }
    fh_weights_a <- normalize_fh_weights(fh_weights_a, "fh_weights_a")
    fh_weights_b <- normalize_fh_weights(fh_weights_b, "fh_weights_b")

    # data here is jump data, a list of lists, each containing a vector 'times' and a vector 'states'
    result <- JFCppTreeMultistate(data, max_response_length, num_states, processed_data$data,
                          mtry, min_node_size, max_depth, nsplits, splitrule, honest, feature_indices,
                          processed_data$categorical, processed_data$unique_values, seed,
                          state_weights, num_event_times, fh_weights_a, fh_weights_b, initial_distribution,
                          save_predictions)
    inform_left_truncation(jump, initial_distribution)
    if (!save_predictions) {
      # the training errors computed on request use the weights supplied here, as eager fitting does
      result$state.weights <- state_weights
    }
    result$categorical.levels <- processed_data$categorical_levels
    result$num.states <- num_states
    result$predictions <- as_jf_multistate_predictions(
      result$predictions, result$unique.event.times, num_states, model_type = "tree")
    class(result) <- c("jf_multistate_tree", "jf_tree", "list")
    return(result)

  } else {
    stop("Type of tree not recognised from the formula.")
  }
}

#' Predict from a fitted tree
#'
#' @param tree_list A fitted tree object from [jftree()].
#' @param new_data Optional data.frame containing all fitted feature names,
#'   with the same variable types as the training data. Response columns are
#'   not needed; extra columns are ignored. Non-missing categorical values
#'   must occur in the training levels. Missing feature values are sent to the
#'   right daughter at each split on that feature. `NULL` returns
#'   training predictions, computed on request (only the requested estimates)
#'   for a tree fitted with `save_predictions = FALSE`.
#' @param compute_censoring Whether to return censoring survival probabilities
#'   estimated by leaf Kaplan-Meier estimators (for left-truncated data, the
#'   probabilities of being under observation; see [jftree()]). Defaults to
#'   `FALSE`; only valid for survival and multi-state trees. For survival trees this flag
#'   applies when `new_data` is supplied; for multi-state trees it also applies
#'   to training predictions.
#' @param compute_initial Should predicted initial distributions also be returned?
#'   With left truncation, a leaf without observations entering at time zero
#'   uses its nearest ancestor's estimate; an initial distribution that cannot be
#'   estimated at all is `NA`. Requesting initial distributions from a model with
#'   `init.available = FALSE` is an error.
#'   Defaults to `FALSE`; only valid for multi-state trees.
#'
#' @return Regression: A numeric vector with one predicted response per training
#'   observation. With `new_data`, a numeric matrix with one column and one
#'   row per observation.
#'
#'   Classification: A numeric vector of predicted class codes for training
#'   observations. With `new_data`, a numeric matrix whose first column,
#'   `prediction`, contains the class codes and whose remaining columns contain
#'   class probabilities, named by `tree_list$class.levels`. Class codes index
#'   these class levels. Training class probabilities are stored separately in
#'   `tree_list$predictions.prob`.
#'
#'   Survival: A matrix of estimated cumulative hazards (Nelson-Aalen
#'   estimators), with one row per observation and one column per time in
#'   `tree_list$unique.event.times`. With `new_data` and
#'   `compute_censoring = TRUE`, a list containing this matrix in `predictions`
#'   and censoring Kaplan-Meier estimates on the same grid in `censoring`.
#'   The list also contains `censoring.full`, a matrix of censoring estimates
#'   on the censoring-time grid given by `censoring.times`. Without `new_data`,
#'   the returned object is the cumulative hazard matrix; stored training
#'   censoring estimates can be accessed through `tree_list$censoring` and
#'   `tree_list$censoring.full`.
#'
#'   Multi-state: Predictions are a list of individuals when both optional
#'   estimates are disabled; access one individual with `result[[i]]`.
#'   Otherwise, `result$predictions` contains the Nelson-Aalen estimators.
#'   The fields `init` and `censoring` contain the optional estimates when
#'   requested. Censoring estimates are Kaplan-Meier censoring survival
#'   probabilities, with one row per individual and one column per time in
#'   `tree_list$unique.event.times`. When requested, `censoring.full` and
#'   `censoring.times` also provide the full censoring-time grid.
#'   Multi-state results print compact summaries.
#' @md
#' @export
#'
# the main function for predicting with trees
jftree.predict <- function(tree_list, new_data = NULL, compute_censoring = FALSE, compute_initial = FALSE) {
  if (tree_list$tree.type == "Multi-state") {
    stop_if_initial_unavailable(tree_list, compute_initial, "jftree.predict")
    num_states <- tree_list$num.states
    if (is.null(num_states)) {
      num_states <- length(tree_list$init[[1]])
    }
  }
  # if data is not supplied, return predictions based on training data
  if (is.null(new_data)) {
    # a survival or multi-state tree fitted with save_predictions = FALSE computes the requested estimates now
    deferred <- tree_list$tree.type %in% c("Survival", "Multi-state") && is.null(tree_list$predictions)
    if (tree_list$tree.type == "Multi-state") {
      if (deferred) {
        training <- JFCppTreePredictTraining(tree_list, compute_initial, compute_censoring)
        training_init <- training[["predictions.init"]]
      } else {
        training <- tree_list
        training_init <- tree_list[["init"]]
      }
      predictions <- as_jf_multistate_predictions(
        training[["predictions"]], tree_list$unique.event.times, num_states, model_type = "tree")
      if (!compute_initial && !compute_censoring) {
        return(predictions)
      }
      result <- list(predictions = predictions)
      if (compute_initial) {
        result$init <- training_init
      }
      if (compute_censoring) {
        result$censoring <- training[["censoring"]]
        result$censoring.full <- training[["censoring.full"]]
        result$censoring.times <- training[["censoring.times"]]
      }
      return(as_jf_multistate_prediction_result(result, model_type = "tree"))
    } else if (deferred) {
      return(JFCppTreePredictTraining(tree_list, FALSE, FALSE)$predictions)
    } else {
      return(tree_list$predictions)
    }
  }

  # when new data is supplied
  if (inherits(new_data, "data.frame")) {
    # if new data is supplied, start by preprocessing the data and
    # extracting relevant columns
    covariates <- tree_list$feature.names
    if (ncol(new_data) > 1) {
      new_data <- new_data[, covariates, drop = FALSE]  # ensures the columns have the same order as the original dataset
    }
    feature_indices <- which(names(new_data) %in% covariates) - 1
    processed_data <- preprocess_data(new_data, tree_list$categorical.levels)

    # may need to be adapted when more types of trees are implemented
    if (tree_list$tree.type != "Multi-state") {
      if (compute_censoring) {
        return(JFCppTreePredictCensoring(tree_list, processed_data$data, feature_indices,
                            processed_data$categorical, processed_data$unique_values))
      } else {
        predictions <- JFCppTreePredict(tree_list, processed_data$data, feature_indices,
                            processed_data$categorical, processed_data$unique_values)
        if (tree_list$tree.type == "Classification") {
          colnames(predictions) <- c("prediction", tree_list$class.levels)
        }
        return(predictions)
      }
    } else {
      result <- JFCppTreePredictMultistate(tree_list, processed_data$data, feature_indices, processed_data$categorical,
             processed_data$unique_values, compute_initial, compute_censoring)
      if (compute_initial || compute_censoring) {
        result$predictions <- as_jf_multistate_predictions(
          result$predictions, tree_list$unique.event.times, num_states, model_type = "tree")
        return(as_jf_multistate_prediction_result(result, model_type = "tree"))
      }
      return(as_jf_multistate_predictions(result, tree_list$unique.event.times, num_states, model_type = "tree"))
    }
  } else {
    cat("Error: If new_data is supplied, it must be a data.frame with the same names as the original dataset \n")
  }
}

#' Compute tree prediction error
#'
#' @param tree_list A fitted tree object from [jftree()].
#' @param new_data Optional evaluation data.frame. For regression,
#'   classification, and survival, include all fitted feature and response
#'   columns. For multi-state models, include the features here and supply
#'   responses in `jump_data`. Variable types and categorical levels must
#'   match the training data; responses must be fully observed apart from
#'   the model's censoring representation. `NULL` returns stored training
#'   errors.
#' @param jump_data Multi-state response paths in the same format as
#'   `jftree()`'s `data`, with one path per row of `new_data` in the same order.
#'   Required only for evaluating multi-state models on new data; defaults
#'   to `NULL`.
#' @param state_weights Multi-state error weights as described in [jftree()].
#'   With new data, `NULL` uses the loss-specific defaults, regardless of
#'   weights used during fitting. Without new data, the training errors use
#'   the weights supplied when fitting and this argument is ignored.
#'
#' @details Without `new_data`, errors are the stored training errors, which
#'   a survival or multi-state tree fitted with `save_predictions = FALSE`
#'   computes on request. With
#'   `new_data`, predictions and errors are computed on those observations.
#'   Survival and multi-state probability scores account for censoring using
#'   inverse censoring probability weights estimated by the fitted tree.
#'   Survival and multi-state errors are computed a block of observations at a
#'   time, without a matrix of predictions for all observations.
#'
#'   For left-truncated data, the weights are inverse probabilities of being
#'   observed, as described in the section on left truncation in [jftree()];
#'   without truncation they are the usual inverse censoring probability
#'   weights. Evaluation paths may enter after time zero and are scored from
#'   their entry time on. They are weighted by the probabilities of being under
#'   observation estimated from the training data, which assumes that the
#'   evaluation data have the same entry and censoring mechanism; a warning is
#'   given if exactly one of the two data sets is left-truncated. Errors are
#'   unavailable for a model fitted to left-truncated data without observations
#'   entering at time zero, and every prediction needs an initial distribution.
#'   For survival models, evaluation data of a model fitted with
#'   `Surv(entry, time, status)` need the entry column; their C-index is always
#'   available, and their Brier and Kullback--Leibler errors are `NA` when
#'   unavailable.
#'
#' @return A named list of error metrics. Smaller losses are better; larger
#'   `R2` is better.
#'
#'   * Regression: `mse.error` is mean squared error. `R2` is
#'     \eqn{1 - \mathrm{MSE}/\mathrm{Var}(y)}{1 - MSE / Var(y)}, using the empirical variance
#'     with divisor `n` on the evaluated responses; it can be negative.
#'   * Classification: `BS.error` is the squared class-probability error
#'     averaged over observations and classes. `normalised.BS.error` divides
#'     this by the score for uniform class probabilities, so 1 is the uniform
#'     baseline. `misclassification.error.total` is the overall proportion
#'     of wrong labels; `misclassification.error` gives this proportion within
#'     each observed class (or `NA` if that class is absent).
#'     `confusion.matrix` contains counts, with observed classes in rows and
#'     predicted classes in columns.
#'   * Survival: `C.error` is `1 - C-index`, so smaller values mean better
#'     concordance; with left truncation, a pair is compared only if the
#'     longer-lived observation entered before the earlier event time.
#'     `IBS.error` is the integrated Brier score for survival
#'     probabilities; `IKL.error` is the integrated Kullback-Leibler
#'     (logarithmic) loss. Their time-normalised counterparts are
#'     `normalised.IBS.error` and `normalised.IKL.error`.
#'   * Multi-state: `IBS.error`, `IKL.error`, and `IS.error` are the integrated
#'     Brier, Kullback-Leibler, and spherical losses for state occupation
#'     probabilities, with state weights as specified above. The corresponding
#'     fields are `normalised.IBS.error`, `normalised.IKL.error`, and
#'     `normalised.IS.error`.
#'
#'   Integrated scores use trapezoidal integration on the fitted event-time
#'   grid. Their `normalised.*` versions divide by the grid's final time,
#'   giving an average loss over time; normalisation
#'   does not guarantee a value between zero and one. This differs from the
#'   uniform-probability normalisation used for classification Brier scores.
#' @md
#' @export
#'
jftree.error <- function(tree_list, new_data = NULL, jump_data = NULL, state_weights = NULL) {
  # if data is not supplied, return the error based on training data
  if (is.null(new_data)) {
    if (tree_list$tree.type == "Regression") {
      return(list("mse.error" = tree_list$mse.error, "R2" = tree_list$R2))
    }
    if (tree_list$tree.type == "Classification") {
      return(list("BS.error" = tree_list$bs, "normalised.BS.error" = tree_list$bs.normalised,
                  "misclassification.error.total" = tree_list$misc.error.total , "misclassification.error" = tree_list$misc.error,
                  "confusion.matrix" = tree_list$confusion))
    }
    if (tree_list$tree.type == "Survival") {
      # a tree fitted with save_predictions = FALSE computes its training errors now
      if (is.null(tree_list$C.error)) {
        return(JFCppTreeErrorTraining(tree_list, numeric(0)))
      }
      return(list("C.error" = tree_list$C.error, "IBS.error" = tree_list$ibs, "normalised.IBS.error" = tree_list$ibs.normalised,
                  "IKL.error" = tree_list$ikl, "normalised.IKL.error" = tree_list$ikl.normalised))
    }
    if (tree_list$tree.type == "Multi-state") {
      stop_if_observation_unestimable(tree_list, "jftree.error", "Training errors")
      # a tree fitted with save_predictions = FALSE computes its training errors now, with the weights used when fitting
      if (is.null(tree_list$ibs)) {
        weights <- tree_list$state.weights
        if (is.null(weights)) {
          weights <- numeric(0)
        }
        errors <- JFCppTreeErrorTraining(tree_list, weights)
        tree_list$ibs <- errors$IBS.error
        stop_if_observation_unestimable(tree_list, "jftree.error", "Training errors")
        return(errors)
      }
      return(list("IBS.error" = tree_list$ibs, "normalised.IBS.error" = tree_list$ibs.normalised,
                  "IKL.error" = tree_list$ikl, "normalised.IKL.error" = tree_list$ikl.normalised,
                  "IS.error" = tree_list$is, "normalised.IS.error" = tree_list$is.normalised))
    }
  }

  # we need both jump data and feature data, so we need to check if the user has supplied a list of jump data and a data.frame of feature data
  covariates <- tree_list$feature.names
  if (tree_list$tree.type == "Multi-state") {
    if (is.null(jump_data) || !is.data.frame(new_data)) {
      stop("For multi-state trees, jump_data and feature_data must be supplied.")
    }

    missing_columns <- setdiff(covariates, names(new_data))
    if (length(missing_columns) > 0) {
      stop("new_data is missing column(s): ", paste(missing_columns, collapse = ", "))
    }

    # ensures the response and features have the same order as the original dataset
    new_data <- new_data[, covariates, drop = FALSE]
    feature_indices <- which(names(new_data) %in% covariates) - 1
    processed_data <- preprocess_data(new_data, tree_list$categorical.levels)

    # validate the evaluation paths and determine the response dimensions
    num_states <- tree_list$num.states
    if (is.null(num_states)) {
      num_states <- length(tree_list$init[[1]])
    }
    jump <- validate_jump_data(jump_data, nrow(new_data), "jftree.error", max_states = num_states)
    stop_if_observation_unestimable(tree_list, "jftree.error", "Prediction errors")
    warn_entry_mismatch(tree_list, jump, "jftree.error")
    jump_data <- jump$data
    max_response_length <- jump$max_response_length
    if (is.null(state_weights)) {
      state_weights <- numeric(0)
    }

    return(JFCppTreeErrorMultistate(tree_list, max_response_length, num_states, jump_data, processed_data$data, feature_indices,
                      processed_data$categorical, processed_data$unique_values, state_weights))
  }

  # if new_data is supplied, compute predictions and error from scratch
  response <- tree_list$response.names
  missing_columns <- setdiff(c(response, covariates), names(new_data))
  if (length(missing_columns) > 0) {
    stop("new_data is missing column(s): ", paste(missing_columns, collapse = ", "))
  }
  if (tree_list$tree.type == "Survival") {
    new_data <- check_survival_new_data(tree_list, new_data, "jftree.error")
  }

  # ensures the response and features have the same order as the original dataset
  new_data <- new_data[, c(response, covariates), drop = FALSE]
  response_indices <- which(names(new_data) %in% response) - 1
  feature_indices <- which(names(new_data) %in% covariates) - 1
  processed_data <- preprocess_data(new_data, tree_list$categorical.levels)
  result <- JFCppTreeError(tree_list, processed_data$data, feature_indices,
                           processed_data$categorical, processed_data$unique_values, response_indices)
  if (tree_list$tree.type == "Classification") {
    names(result$misclassification.error) <- tree_list$class.levels
    dimnames(result$confusion.matrix) <- list(
      observations = tree_list$class.levels,
      predicted = tree_list$class.levels
    )
  }
  return(result)
}

#' Fit a JumpForests forest
#'
#' Fits a random forest for regression, classification, survival, or multi-state data.
#'
#' @param formula Model formula: `y ~ x1 + x2` for regression or classification,
#'   `Surv(time, status) ~ x1 + x2` for survival, `Surv(entry, time, status) ~
#'   x1 + x2` for survival data with delayed entry (see the section on left
#'   truncation), or `MM ~ x1 + x2` for multi-state models. The arguments of
#'   `Surv()` are column names of `data`, taken in the order of the formula
#'   whatever the order of the columns; with `~ .`, every other column is a
#'   feature. Survival times must be finite and non-negative. As in
#'   `survival::Surv()`, the status is numeric `0`/`1` (`1` for an event, `0`
#'   for censoring), numeric `1`/`2` (`2` for an event; assumed when its largest
#'   value is `2`), or logical (`TRUE` for an event); missing values and other
#'   codings, such as factors, are errors. A numeric
#'   response selects regression; a factor, character, or logical response
#'   selects classification. Convert numeric class labels to a factor to fit
#'   a classification forest. Numeric features are treated as continuous;
#'   factor, character, and logical features are treated as categorical.
#' @param data Training data. A data.frame including both responses and features for regression,
#'   classification and survival. For multi-state models, a list of lists (one for each
#'   observation), each containing two vectors, `"times"` (observed jump times) and
#'   `"states"` (the state occupied at the corresponding time). The states must be encoded
#'   as integers `1, ..., K`. Repetition of the final state indicates censoring. The first
#'   time is the entry time: zero for an observation followed from time zero and the
#'   left-truncation time `L > 0` otherwise, with the state occupied at `L` as the first
#'   state. Times must be non-decreasing, and the first jump or censoring time must be
#'   strictly after the entry time. See the section on left truncation below.
#' @param feature_data Feature data as a data.frame. Only required for multi-state models.
#' @param splitrule Splitting rule. `NULL` uses the model-specific defaults
#'   below. For regression, choose `"mse"` (default),
#'   `"variance"` (an alias for `"mse"`), `"mae"`, `"binomial"`,
#'   `"negativebinomial"`, `"poisson"`, `"gamma"`, `"inversegaussian"`,
#'   `"tweedie"`, or `"huber"`. Binomial responses must lie in `[0, 1]`;
#'   negative-binomial and Poisson responses must be non-negative integers;
#'   Gamma and inverse-Gaussian responses must be positive. Tweedie support
#'   follows its power: real for \eqn{\xi \le 0}, non-negative counts at
#'   \eqn{\xi = 1}, non-negative for \eqn{1 < \xi < 2}, and positive for
#'   \eqn{\xi \ge 2}. For classification, choose `"gini"` (default), `"entropy"`,
#'   `"misc"`, `"twoing"` or `"hellinger"`. For survival, choose `"logrank"`
#'   (default), `"approxlogrank"` or `"conserve"`. For multi-state models,
#'   choose `"logrank"` (default), `"gehan"`, `"taroneware"`, `"approxlogrank"`,
#'   `"conserve"`, `"petoprentice"` or `"flemingharrington"`. Choosing `"flemingharrington"`
#'   allows for specifying the weights, see the options `"fh_weights_a"` and
#'   `"fh_weights_b"`. For survival and multi-state models, a split whose
#'   log-rank type statistic is zero, showing no difference between the
#'   daughters, is not made.
#' @param splitrule_par Numeric scalar for parameterised regression rules:
#'   negative-binomial size \eqn{k > 0} (default 1), Tweedie power
#'   \eqn{\xi \le 0} or \eqn{\xi \ge 1}, or Huber threshold
#'   \eqn{\delta > 0}. It is required for Tweedie and Huber and must be `NULL`
#'   for every other rule and model type. The default is `NULL`.
#' @param mtry Number of randomly selected candidate features at each split.
#'   `NULL` uses `ceiling(sqrt(p))`, where `p` is the number of features.
#' @param min_node_size Minimum number of observations required in each
#'   daughter node for a split, at least 1. For honest trees, it counts the
#'   estimation observations (see `honest`). `NULL` uses 5 for regression, 1
#'   for classification, 15 for survival, and 20 for multi-state models.
#' @param max_depth Maximum depth allowed for each tree, where the root has
#'   depth zero. `NULL` (the default) imposes no depth limit.
#' @param nsplits Number of randomly sampled candidate thresholds per
#'   continuous feature, or candidate partitions per categorical feature.
#'   Defaults to 10; fewer candidates are used if fewer distinct splits exist.
#' @param ntrees Number of trees. `NULL` uses 1000 for regression and
#'   classification, and 500 for survival and multi-state models.
#' @param honest Whether to use separate sets for choosing splits and
#'   estimating leaf predictions, each approximately half of the tree's
#'   sample. Defaults to `FALSE`, which uses the same observations for both
#'   tasks. See `double_bootstrap` for how these sets are sampled. In an
#'   honest tree, `min_node_size` applies to the estimation observations,
#'   counted with their multiplicities in the sample: a split is made only if
#'   each daughter keeps at least `min_node_size` of them and at least one
#'   observation for choosing splits.
#' @param swr Whether to sample with replacement. Defaults to `FALSE`.
#' @param sample_rate Fraction of observations sampled for each tree, in
#'   `(0, 1]`. `NULL` uses 0.7 without replacement (`swr = FALSE`) and 1 with
#'   replacement (`swr = TRUE`). With `honest = TRUE` and
#'   `double_bootstrap = TRUE`, the rate applies to each half separately.
#' @param double_bootstrap Only relevant when `honest = TRUE`. If `TRUE`,
#'   first partition the training observations into disjoint halves, then
#'   sample separately within each half for splitting and leaf estimation.
#'   If `FALSE` (the default), sample first and then partition the sample
#'   into halves. With replacement, the latter can put copies of the same
#'   observation in both halves.
#' @param seed Random seed. `NULL` draws a seed using R's current random-number
#'   state; supply a seed for reproducible fitting.
#' @param nworkers Number of worker threads. The default, 0, uses all
#'   hardware threads reported by the system.
#' @param save_predictions Whether to compute and store ordinary training
#'   predictions, OOB predictions, and errors during fitting for survival and
#'   multi-state forests. Defaults to `TRUE`; `FALSE` defers these calculations
#'   until needed. Regression and classification currently always store
#'   predictions and errors, regardless of this flag.
#' @param num_event_times Maximum number of times in the prediction grid for
#'   survival and multi-state models. The default, 0, retains the full grid.
#'   A positive value coarsens the grid when necessary; the resulting times
#'   are stored in `unique.event.times`.
#' @param state_weights Numeric vector of finite non-negative weights, one
#'   per state in the order `1, ..., num_states`, for multi-state error
#'   calculations. Supplied weights are used directly for all scores and are
#'   not normalised. `NULL` uses `1 / num_states` per state for Brier and
#'   spherical scores and 1 per state for Kullback-Leibler loss. These weights
#'   affect error calculations, not splitting or prediction.
#' @param fh_weights_a Optional finite non-negative Fleming--Harrington
#'   a-exponents, one for each state `1, ..., num_states`. `NULL` uses one for
#'   every state. Only valid for multi-state forests with
#'   `splitrule = "flemingharrington"`. A transition from state `s` is weighted
#'   at event time \eqn{t} by \eqn{p_s(t-)^{a_s}(1-p_s(t-))^{b_s}}, where
#'   \eqn{p_s(t-)} is the estimated occupation probability of state `s`
#'   in the parent node just before \eqn{t}.
#' @param fh_weights_b Optional finite non-negative Fleming--Harrington
#'   b-exponents, with the same ordering and default as `fh_weights_a`.
#' @param initial_distribution Optional known initial distribution for
#'   multi-state models: a vector of probabilities, one per state in the order
#'   `1, ..., num_states`, summing to one. It is used in every leaf instead of
#'   the estimated initial distribution (for example `c(1, 0, 0)` when every
#'   individual starts in state 1 for a three-state model), also without left 
#'   truncation. `NULL` (the default) estimates the initial distribution from
#'   the observations entering at time zero.
#'
#' @param aggregation How a survival or multi-state forest combines its trees;
#'   see the section on aggregation. `"estimator"` (the default) averages the
#'   leaf estimators of the trees, and `"component"` averages their components
#'   through forest weights. Only `"estimator"` is valid for regression and
#'   classification.
#'
#' @section Aggregation:
#'   With `aggregation = "estimator"`, the prediction for an observation `x` is
#'   the average over the trees of the estimators in the leaves containing `x`:
#'   the Nelson--Aalen estimators (cumulative hazards for survival), the initial
#'   distributions and the censoring curves (probabilities of being under
#'   observation with left truncation). Each tree stores these curves for all
#'   its leaves.
#'
#'   With `aggregation = "component"`, the trees store which training
#'   observations make up each leaf instead, and the forest combines the counts
#'   behind the leaf estimators. Training observation `i` gets the forest weight
#'   \deqn{w_i(x) = \frac{1}{B} \sum_{b=1}^{B} \frac{c_{ib}(x)}{|L_b(x)|},}{w_i(x) = (1 / B) sum_b c_ib(x) / |L_b(x)|,}
#'   where \eqn{L_b(x)}{L_b(x)} is the leaf of `x` in tree `b`,
#'   \eqn{c_{ib}(x)}{c_ib(x)} the number of times `i` belongs to the estimation
#'   sample of that leaf (its holdout sample for honest trees, with bootstrap
#'   multiplicities) and \eqn{|L_b(x)|}{|L_b(x)|} the size of that sample, so the
#'   weights sum to one. The forest estimators are the leaf estimators of the
#'   weighted sample: the Nelson--Aalen increments
#'   \eqn{\sum_i w_i dN_{ijk}(t) / \sum_i w_i Y_{ij}(t)}{sum_i w_i dN_ijk(t) / sum_i w_i Y_ij(t)}
#'   for the transitions from state `j` to `k` (or the deaths of survival data),
#'   with \eqn{N_{ijk}}{N_ijk} counting transitions and \eqn{Y_{ij}}{Y_ij}
#'   indicating being at risk in state `j`; the initial distribution, the
#'   weighted share of the observations entering at time zero in each state;
#'   and the weighted censoring curve or probability of being under
#'   observation, computed as in the leaves. A leaf weights its observations
#'   equally, so a forest of one tree predicts the same under both
#'   aggregations, and with left truncation a weighted sample without
#'   observations entering at time zero uses the nearest ancestors of the leaves
#'   with such observations, as a leaf does. Out-of-bag predictions and errors
#'   use the weights of the out-of-bag trees, and the weights are available
#'   through [jfforest.weights()].
#'
#'   The trees are grown in the same way, and a seed gives the same trees under
#'   both aggregations. Component aggregation needs much less memory for
#'   forests with many leaves and a long time grid: each tree stores its
#'   estimation sample once (one integer per observation and copy), instead of
#'   curves of `length(unique.event.times)` values (times `num_states^2` for
#'   multi-state models) in every leaf, while predictions take more work, as
#'   the weighted estimators are computed for every predicted observation.
#'   Variable importance is computed tree by tree from the leaf estimators,
#'   and is therefore the same under both aggregations (see [jfforest.vimp()]).
#'
#' @section Left truncation:
#'   Multi-state observations may enter after time zero (delayed entry). An
#'   observation with entry time `L` and censoring time `R` is at risk on
#'   `(L, R]`, which is how the Nelson--Aalen estimators and the splitting rules
#'   handle left truncation; entry and censoring times must be independent of
#'   the jump process given the features. Observations absorbed before their
#'   entry time are kept in the data, entering in their absorbing state (a
#'   path with a single time and state).
#'
#'   The initial distribution in a leaf is estimated from the leaf's observations
#'   entering at time zero, as the share of them starting in each state. A leaf
#'   without such observations uses the estimate of its nearest ancestor which has
#'   some; for honest trees, only the estimation observations are used. If no
#'   training observation enters at time zero, the initial distribution cannot be
#'   estimated: `init.available` is then `FALSE` and initial distributions and
#'   occupation probabilities are unavailable unless `initial_distribution` is
#'   supplied. The fitted object reports `left.truncation`, `num.zero.entries`,
#'   `init.available`, `initial.distribution` and `init.leaf.sources`, the number
#'   of leaves whose initial distribution is estimated, inherited from an ancestor,
#'   supplied or unavailable (summed over trees for forests). Forest predictions
#'   average the initial distributions of the trees whose leaves have one (with
#'   `aggregation = "estimator"`; see the section on aggregation for
#'   `aggregation = "component"`).
#'
#'   Prediction errors and variable importance weight each observation by the
#'   inverse of its estimated probability of being observed. An observation is
#'   scored from its entry time on; while unabsorbed and under observation at
#'   time `t` its weight is `1 / H(t)`, with `H(t) = P(L <= t < R | x)` the
#'   probability of being under observation, and after an observed absorption at
#'   time `T` its weight is `1 / H(T-)`. An observation entering in an absorbing
#'   state after time zero gets no weight. `H` is estimated in every leaf as
#'   `H(t) = Y(t+) / (n S(t))`, where `n` is the number of estimation
#'   observations in the leaf (including those entering in an absorbing state),
#'   `Y(t+)` the number of them under observation and unabsorbed just after `t`,
#'   and `S` the product-limit (delayed-entry Kaplan--Meier) estimator of the time
#'   to absorption. This requires no assumption on how entry and censoring times
#'   depend on each other. Without left truncation, `H` is exactly the leaf
#'   Kaplan--Meier estimator of the censoring survival function, so the errors are
#'   the usual inverse probability of censoring weighted errors. A leaf without
#'   observations entering at time zero uses the estimate of its nearest ancestor
#'   which has some, and errors are unavailable if no training observation enters
#'   at time zero. The weighted splitting rules `"petoprentice"` and
#'   `"flemingharrington"` need some observation entering at time zero or a
#'   supplied `initial_distribution`.
#'
#'   Survival observations may enter after time zero as well, with the entry
#'   times given as the first argument of `Surv(entry, time, status)`: an
#'   observation is at risk on `(entry, time]`, so entry times must be finite
#'   and non-negative and every time must exceed its entry time. Survival is the
#'   two-state (alive to dead) multi-state model with the known initial
#'   distribution `c(1, 0)`, and its Nelson--Aalen estimators, log-rank splitting
#'   rules, error weights and variable importance are those of that two-state
#'   model as described above (`"conserve"` uses the same statistic, evaluated on
#'   all observed times rather than only the event times). The C-index compares
#'   a pair only if the longer-lived observation entered before the earlier
#'   event time. Without observations entering at time zero, the C-index is
#'   still available, but the Brier and Kullback--Leibler errors are `NA` and
#'   their variable importance is unavailable. The fitted object reports
#'   `left.truncation` and `num.zero.entries`; entry times all at zero give the
#'   same model as `Surv(time, status)`.
#'
#' @return A fitted forest object as a list with class `jf_forest`. Use
#'   `print()` for a summary and `predict()` for predictions. When saved,
#'   `predictions` contains ordinary training predictions using all trees,
#'   and `oob.predictions` contains OOB predictions. Classification also
#'   stores the corresponding probability matrices in `predictions.prob`
#'   and `oob.predictions.prob`. For survival and multi-state forests,
#'   `censoring.oob` contains OOB estimates of the censoring survival
#'   probability obtained by averaging leaf Kaplan-Meier estimators, with
#'   one row per observation and one column per time in `unique.event.times`.
#'   For left-truncated survival and multi-state data, it instead averages the
#'   leaf estimates of the probability of being under observation (see the
#'   section on left truncation) over the trees in which they are available.
#'   With `aggregation = "component"`, these are instead the estimates of the
#'   weighted OOB sample (see the section on aggregation). OOB estimates
#'   require OOB trees for the observation. With `save_predictions = FALSE`,
#'   survival and multi-state prediction and error fields are initially
#'   `NULL`. Survival and multi-state forests report their `aggregation`.
#' @md
#' @export
#'
# the main function for fitting forests (feature_data is only relevant for multi-state trees in which case data is a list and not a data.frame)
jfforest <- function(formula, data, feature_data = NULL, splitrule = NULL, mtry = NULL, min_node_size = NULL, max_depth = NULL, nsplits = 10,
                     ntrees = NULL, honest = FALSE, swr = FALSE, sample_rate = NULL, double_bootstrap = FALSE, 
                     seed = NULL, nworkers = 0, save_predictions = TRUE, num_event_times = 0, state_weights = NULL,
                     fh_weights_a = NULL, fh_weights_b = NULL, splitrule_par = NULL, initial_distribution = NULL,
                     aggregation = "estimator") {
  lhs <- as.character(formula[[2]])
  aggregation <- normalize_aggregation(aggregation)
  if (aggregation == "component" && !(lhs[1] %in% c("MM", "Surv"))) {
    stop("aggregation = \"component\" is only available for survival and multi-state forests")
  }
  component_aggregation <- aggregation == "component"
  splitrule_par <- normalize_splitrule_par(splitrule_par)
  max_depth <- normalize_max_depth(max_depth)
  if (lhs[1] != "MM" && (!is.null(fh_weights_a) || !is.null(fh_weights_b))) {
    stop("fh_weights_a and fh_weights_b are only valid for multi-state models")
  }
  if (lhs[1] != "MM" && !is.null(initial_distribution)) {
    stop("initial_distribution is only valid for multi-state models")
  }
  if (lhs[1] %in% c("MM", "Surv") && length(splitrule_par) > 0) {
    stop("splitrule_par is only valid for regression models")
  }

  # if seed is not set, generate a random one
  if (is.null(seed)) {
    seed <- runif(n = 1, min = 1, max = 10^6)
  }

  if (is.null(sample_rate)) {
    if (swr) {
      sample_rate <- 1.0
    } else {
      sample_rate <- 0.7
    }
  }

  # check that sample_rate is in (0, 1]
  if (sample_rate > 1 || sample_rate <= 0) {
    if (swr) {
      cat("sample_rate should be in (0, 1], setting sample_rate to default for sampling with replacement (1)")
      sample_rate <- 1.0
    } else {
      cat("sample_rate should be in (0, 1], setting sample_rate to default for sampling without replacement (0.7)")
      sample_rate <- 0.7
    }
  }

  # if left hand side is of length 1, classification, regression or multi-state
  if (length(lhs) == 1 && lhs[1] != "MM") {
    # preprocess the entire dataset
    processed_data <- preprocess_data(data)
    response_index <- which(names(data) %in% as.character(formula[[2]])[1]) - 1
    # formula determines the type of tree, the features and the response. if the
    # user supplies ~ ., all covariates are used
    if (formula[[3]] == ".") {
      covariates <- names(data)[-(response_index + 1)]
    } else {
      covariates <- attr(terms(formula), "term.labels")
    }
    feature_indices <- which(names(data) %in% covariates) - 1

    # by default, the number of variables tried at each split is the
    # square root of the number of covariates
    if (is.null(mtry)) {
      mtry <- ceiling(sqrt(length(covariates)))
    }

    # if the response is categorical, classification, otherwise regression
    if (processed_data$categorical[response_index + 1]) {
      if (length(splitrule_par) > 0) {
        stop("splitrule_par is only valid for regression models")
      }
      # for classification, the default minimal node size is 1
      if (is.null(min_node_size)) {
        min_node_size <- 1
      }
      # for classification, the default number of trees is 1000
      if (is.null(ntrees)) {
        ntrees <- 1000
      }
      # set default splitting rule
      if (is.null(splitrule)) {
        splitrule <- "gini"
      }
      result <- JFCppForest(2, processed_data$data, mtry, min_node_size, max_depth, nsplits, splitrule, ntrees, honest, swr,
                            sample_rate, double_bootstrap, response_index, feature_indices, processed_data$categorical,
                            processed_data$unique_values, seed, nworkers, save_predictions, 0, splitrule_par)
      result$categorical.levels <- processed_data$categorical_levels
      result$class.levels <- processed_data$categorical_levels[[response_index + 1]]
      if (is.null(result$class.levels)) {
        result$class.levels <- paste0("class.", seq_len(result$num.classes))
      }
      colnames(result$predictions.prob) <- result$class.levels
      names(result$misc.error) <- result$class.levels
      dimnames(result$confusion) <- list(
        observations = result$class.levels,
        predicted = result$class.levels
      )
      class(result) <- c("jf_forest", "list")
      return(result)
    } else {
      # for regression, the default minimal node size is 5
      if (is.null(min_node_size)) {
        min_node_size <- 5
      }
      # for regression, the default number of trees is 1000
      if (is.null(ntrees)) {
        ntrees <- 1000
      }
      # for regression, the default splitting rule is mean squared error
      if (is.null(splitrule)) {
        splitrule <- "mse"
      }
      result <- JFCppForest(1, processed_data$data, mtry, min_node_size, max_depth, nsplits, splitrule, ntrees, honest, swr,
                            sample_rate, double_bootstrap, response_index, feature_indices, processed_data$categorical,
                            processed_data$unique_values, seed, nworkers, save_predictions, 0, splitrule_par)
      result$categorical.levels <- processed_data$categorical_levels
      class(result) <- c("jf_forest", "list")
      return(result)
    }

  }
  # if left hand side is "Surv(time, status)" or "Surv(entry, time, status)", survival
  else if (lhs[1] == "Surv") {
    # the response columns in the order (time, status[, entry]), zero-based for C++
    response <- parse_surv_response(formula, data, "jfforest")
    response_indices <- response$indices
    data <- response$data
    inform_survival_left_truncation(data, response_indices)
    processed_data <- preprocess_data(data)

    # formula determines the type of tree, the features and the response. if the
    # user supplies ~ ., all covariates are used
    if (formula[[3]] == ".") {
      covariates <- names(data)[-(response_indices + 1)]
    } else {
      covariates <- attr(terms(formula), "term.labels")
    }
    feature_indices <- which(names(data) %in% covariates) - 1

    # by default, the number of variables tried at each split is the
    # square root of the number of covariates
    if (is.null(mtry)) {
      mtry <- ceiling(sqrt(length(covariates)))
    }
    # for survival, the default minimal node size is 15
    if (is.null(min_node_size)) {
      min_node_size <- 15
    }
    # for survival, the default number of trees is 500
    if (is.null(ntrees)) {
      ntrees <- 500
    }
    # for survival, the default splitting rule is log-rank
    if (is.null(splitrule)) {
      splitrule <- "logrank"
    }

    result <- JFCppForest(3, processed_data$data, mtry, min_node_size, max_depth, nsplits, splitrule, ntrees, honest, swr,
                          sample_rate, double_bootstrap, response_indices, feature_indices, processed_data$categorical,
                          processed_data$unique_values, seed, nworkers, save_predictions, num_event_times,
                          splitrule_par, component_aggregation)
    result$categorical.levels <- processed_data$categorical_levels
    class(result) <- c("jf_forest", "list")
    return(result)
  }
  # if the left hand side is "MM(...)", multi-state
  else if (lhs[1] == "MM") {
    if (formula[[3]] == ".") {
      covariates <- names(feature_data)
    } else {
      covariates <- attr(terms(formula), "term.labels")
    }
    feature_indices <- which(names(feature_data) %in% covariates) - 1

    # by default, the number of variables tried at each split is the
    # square root of the number of covariates
    if (is.null(mtry)) {
      mtry <- ceiling(sqrt(length(covariates)))
    }
    # for multi-states, the default minimal node size is 20
    if (is.null(min_node_size)) {
      min_node_size <- 20
    }
    # use the same default forest size as survival forests
    if (is.null(ntrees)) {
      ntrees <- 500
    }
    # set default splitting rule (log-rank for multi-states so far)
    if (is.null(splitrule)) {
      splitrule <- "logrank"
    }

    # for multi-state trees, we need to process the feature data
    if (is.null(feature_data)) {
      stop("For multi-state trees, features have to be provided in feature_data")
    } else {
      processed_data <- preprocess_data(feature_data)
    }

    # validate the jump data and determine the number of states, max_response_length and the entry times
    jump <- validate_jump_data(data, nrow(feature_data), "jfforest")
    data <- jump$data
    max_response_length <- jump$max_response_length
    num_states <- jump$num_states
    initial_distribution <- validate_supplied_initial_distribution(initial_distribution, num_states, "jfforest")
    check_weighted_splitrule_initial(splitrule, jump, initial_distribution, "jfforest")
    if (is.null(state_weights)) {
      state_weights <- numeric(0)
    }
    fh_weights_a <- normalize_fh_weights(fh_weights_a, "fh_weights_a")
    fh_weights_b <- normalize_fh_weights(fh_weights_b, "fh_weights_b")

    result <- JFCppForestMultistate(data, max_response_length, num_states, processed_data$data, mtry, min_node_size,
                            max_depth, nsplits, splitrule, ntrees, honest, swr, sample_rate, double_bootstrap, feature_indices,
                            processed_data$categorical, processed_data$unique_values, seed, nworkers, save_predictions, 
                            state_weights, num_event_times, fh_weights_a, fh_weights_b, initial_distribution,
                            component_aggregation)
    inform_left_truncation(jump, initial_distribution)
    if (!save_predictions) {
      # the OOB errors computed on request use the weights supplied here, as eager fitting does
      result$state.weights <- state_weights
    }
    result$categorical.levels <- processed_data$categorical_levels
    result$predictions <- as_jf_multistate_predictions(result$predictions, result$unique.event.times, result$num.states)
    result$oob.predictions <- as_jf_multistate_predictions(result$oob.predictions, result$unique.event.times, result$num.states)
    class(result) <- c("jf_multistate_forest", "jf_forest", "list")
    return(result)

  } else {
    stop("Type of tree not recognised from the formula.")
  }
}

# Validates multi-state jump data and returns it in the form expected by the C++ code (each trajectory a list whose
# first two elements are `times` and `states`), together with its dimensions and entry (left-truncation) information.
# The first time of a trajectory is its entry time L (zero without left truncation), and the trajectory is at risk on
# (L, R], so its first jump or censoring time must be strictly after L. `max_states` bounds the states in new data.
validate_jump_data <- function(jump_data, num_obs, caller, max_states = NULL) {
  fail <- function(...) stop(paste0(caller, "(): ", ...), call. = FALSE)
  which_text <- function(indices) {
    shown <- utils::head(indices, 5L)
    paste0(paste(shown, collapse = ", "), if (length(indices) > length(shown)) ", ..." else "")
  }
  if (!is.list(jump_data) || is.data.frame(jump_data) || length(jump_data) == 0L) {
    fail("the jump data must be a non-empty list with one trajectory per observation, each a list with ",
         "elements `times` and `states`.")
  }
  if (!is.null(num_obs) && length(jump_data) != num_obs) {
    fail("the jump data contain ", length(jump_data), " trajectories, but the feature data have ", num_obs,
         " rows. Supply one trajectory per row of the feature data.")
  }

  # trajectories are read by name, falling back on position for unnamed lists
  component <- function(path, name, position) {
    if (!is.list(path)) {
      return(NULL)
    }
    path_names <- names(path)
    if (!is.null(path_names) && name %in% path_names) {
      return(path[[name]])
    }
    if ((is.null(path_names) || all(path_names == "")) && length(path) >= position) {
      return(path[[position]])
    }
    NULL
  }
  times_list <- lapply(jump_data, component, name = "times", position = 1L)
  states_list <- lapply(jump_data, component, name = "states", position = 2L)
  missing_parts <- which(vapply(times_list, is.null, logical(1)) | vapply(states_list, is.null, logical(1)))
  if (length(missing_parts) > 0L) {
    fail("every trajectory must be a list with elements `times` and `states`; observation(s) ",
         which_text(missing_parts), " do not.")
  }

  lens <- lengths(times_list)
  if (any(lens == 0L)) {
    fail("every trajectory needs at least an entry time and state; observation(s) ", which_text(which(lens == 0L)),
         " are empty.")
  }
  if (any(lens != lengths(states_list))) {
    fail("`times` and `states` must have the same length; they differ for observation(s) ",
         which_text(which(lens != lengths(states_list))), ".")
  }
  if (any(lens > 255L)) {
    fail("a trajectory may contain at most 255 times and states; observation(s) ", which_text(which(lens > 255L)),
         " contain more.")
  }

  all_times <- unlist(times_list, use.names = FALSE)
  all_states <- unlist(states_list, use.names = FALSE)
  if (!is.numeric(all_times) || any(!is.finite(all_times))) {
    fail("all times must be finite numbers.")
  }
  if (!is.numeric(all_states) || anyNA(all_states) || any(all_states != floor(all_states)) ||
      any(all_states < 1) || any(all_states > 255)) {
    fail("states must be coded as integers 1, 2, ..., K (at most 255 states).")
  }
  num_states <- as.integer(max(all_states))
  if (!is.null(max_states)) {
    max_states <- as.integer(max_states)   # fitted forests store the number of states as a raw byte
  }
  if (!is.null(max_states) && num_states > max_states) {
    fail("the jump data contain state ", num_states, ", but the fitted model has only ", max_states, " states.")
  }

  path_ids <- rep.int(seq_along(lens), lens)
  ends <- cumsum(lens)
  starts <- ends - lens + 1L
  entry_times <- all_times[starts]
  if (any(entry_times < 0)) {
    fail("entry times (the first time of each trajectory) must be non-negative; observation(s) ",
         which_text(which(entry_times < 0)), " start before time zero.")
  }
  if (length(all_times) > 1L) {
    steps <- diff(all_times)
    same_path <- path_ids[-1L] == path_ids[-length(path_ids)]
    decreasing <- unique(path_ids[-1L][same_path & steps < 0])
    if (length(decreasing) > 0L) {
      fail("times must be non-decreasing within each trajectory; observation(s) ", which_text(decreasing), " are not.")
    }
  }
  followed <- which(lens >= 2L)
  at_entry <- followed[all_times[starts[followed] + 1L] <= entry_times[followed]]
  if (length(at_entry) > 0L) {
    fail("the first jump or censoring time must be strictly after the entry time (the first time), since a ",
         "trajectory is at risk on (entry time, censoring time]; observation(s) ", which_text(at_entry), " are not.")
  }

  # the C++ code reads the first two elements of each trajectory by position
  canonical <- vapply(jump_data, function(path) {
    path_names <- names(path)
    length(path) >= 2L && (is.null(path_names) || all(path_names == "") ||
                             identical(path_names[1:2], c("times", "states")))
  }, logical(1))
  if (!all(canonical)) {
    jump_data[!canonical] <- Map(function(times, states) list(times = times, states = states),
                                 times_list[!canonical], states_list[!canonical])
  }

  list(data = jump_data, max_response_length = max(lens), num_states = num_states,
       left_truncated = any(entry_times > 0), num_zero_entries = sum(entry_times == 0))
}

# Validates a known initial distribution supplied when fitting a multi-state model (NULL means "estimate it").
validate_supplied_initial_distribution <- function(initial_distribution, num_states, caller) {
  if (is.null(initial_distribution)) {
    return(numeric(0))
  }
  fail <- function(...) stop(paste0(caller, "(): ", ...), call. = FALSE)
  if (!is.numeric(initial_distribution) || is.complex(initial_distribution) || !is.null(dim(initial_distribution))) {
    fail("`initial_distribution` must be a numeric vector with one probability per state, such as c(1, 0, 0).")
  }
  if (length(initial_distribution) != num_states) {
    fail("`initial_distribution` must contain ", num_states, " probabilities (one per state); received ",
         length(initial_distribution), ".")
  }
  if (any(!is.finite(initial_distribution)) || any(initial_distribution < 0 | initial_distribution > 1)) {
    fail("`initial_distribution` must contain finite probabilities between zero and one.")
  }
  if (abs(sum(initial_distribution) - 1) > sqrt(.Machine$double.eps)) {
    fail("the probabilities in `initial_distribution` must sum to one.")
  }
  as.numeric(initial_distribution)
}

# Parses the survival response of a formula: Surv(time, status), or Surv(entry, time, status) for left-truncated data
# (the counting-process form: an observation entering at time `entry` is at risk on (entry, time]). The arguments must
# name columns of data and are taken in the order of the formula, whatever the order of the columns in data. Returns
# the zero-based column indices in the order (time, status[, entry]) used by the C++ code and data with the status
# coded 0/1 (see validate_surv_response).
parse_surv_response <- function(formula, data, caller) {
  fail <- function(...) stop(caller, "(): ", ..., call. = FALSE)
  arguments <- as.list(formula[[2]])[-1]
  if (!length(arguments) %in% c(2, 3) || any(nzchar(names(arguments)))) {
    fail("the survival response must be Surv(time, status) or, for left-truncated data, Surv(entry, time, status), ",
         "with unnamed arguments.")
  }
  if (!all(vapply(arguments, is.name, logical(1)))) {
    fail("the arguments of Surv() must be column names of data.")
  }
  columns <- vapply(arguments, as.character, character(1))
  if (anyDuplicated(columns) > 0) {
    fail("the arguments of Surv() must be distinct columns.")
  }
  missing_columns <- setdiff(columns, names(data))
  if (length(missing_columns) > 0) {
    fail("data is missing column(s) of the survival response: ", paste(missing_columns, collapse = ", "))
  }
  if (length(columns) == 3) {
    columns <- columns[c(2, 3, 1)]
  }
  data <- validate_surv_response(data, columns, caller)
  list(indices = match(columns, names(data)) - 1, data = data)
}

# Validates the survival response columns of data, named in the order (time, status[, entry]), and returns data with
# the status coded 0 (censored) / 1 (event) as in survival::Surv: a logical status is TRUE for an event, and a numeric
# status is coded 0/1 or 1/2 (1/2 if its largest value is 2, with 2 for an event). A numeric 0/1 status is returned
# unchanged.
validate_surv_response <- function(data, columns, caller) {
  time <- data[[columns[1]]]
  if (!is.numeric(time) || any(!is.finite(time)) || any(time < 0)) {
    stop(caller, "(): the survival times (column `", columns[1], "`) must be finite and non-negative.", call. = FALSE)
  }
  data[[columns[2]]] <- normalise_surv_status(data[[columns[2]]], columns[2], caller)
  if (length(columns) == 3) {
    validate_surv_entry(time, data[[columns[3]]], caller)
  }
  data
}

# The status of survival data coded 0 (censored) / 1 (event), see validate_surv_response.
normalise_surv_status <- function(status, column, caller) {
  fail <- function(...) {
    stop(caller, "(): the status (column `", column, "`) ", ..., " It must be coded 0/1 (1 = event), 1/2 (2 = event) ",
         "or as a logical (TRUE = event).", call. = FALSE)
  }
  if (is.logical(status)) {
    if (anyNA(status)) {
      fail("must not be missing.")
    }
    return(as.numeric(status))
  }
  if (!is.numeric(status) || !is.null(dim(status))) {
    fail("is neither numeric nor logical.")
  }
  if (anyNA(status)) {
    fail("must not be missing.")
  }
  if (length(status) > 0 && max(status) == 2) {
    status <- status - 1
  }
  if (any(status != 0 & status != 1)) {
    fail("contains values other than those of a status coding.")
  }
  status
}

# Validates the entry times of left-truncated survival data: an observation is at risk on (entry, time].
validate_surv_entry <- function(time, entry, caller) {
  if (!is.numeric(entry) || any(!is.finite(entry)) || any(entry < 0)) {
    stop(caller, "(): the entry times (the first argument of Surv(entry, time, status)) must be finite and ",
         "non-negative.", call. = FALSE)
  }
  if (!is.numeric(time) || !isTRUE(all(time > entry))) {
    stop(caller, "(): every time must be strictly after its entry time, since an observation is at risk on ",
         "(entry, time].", call. = FALSE)
  }
}

# Informs about consequences of the entry times when fitting a survival model.
inform_survival_left_truncation <- function(data, response_indices) {
  if (length(response_indices) == 3) {
    entry <- data[[response_indices[3] + 1]]
    if (any(entry > 0) && !any(entry == 0)) {
      message("The survival data are left-truncated and no observation enters at time zero, so the probability of ",
              "being under observation cannot be estimated: the Brier and Kullback-Leibler errors (IBS and IKL) and ",
              "their variable importance are unavailable. The C-index is available.")
    }
  }
}

# Validates the survival response of new data for prediction errors (see validate_surv_response), warns when exactly
# one of the training and evaluation data is left-truncated (see warn_entry_mismatch), and returns new_data with the
# status coded 0/1.
check_survival_new_data <- function(model, new_data, caller) {
  response <- model$response.names
  new_data <- validate_surv_response(new_data, response, caller)
  if (length(response) == 3) {
    warn_entry_mismatch(model, list(left_truncated = any(new_data[[response[3]]] > 0)), caller)
  }
  new_data
}

# Informs about consequences of the entry times when fitting a multi-state model.
inform_left_truncation <- function(jump, initial_distribution) {
  if (jump$left_truncated && jump$num_zero_entries == 0) {
    message("The jump data are left-truncated and no trajectory enters at time zero, so the probability of being ",
            "under observation cannot be estimated: prediction errors and variable importance are unavailable, ",
            "and no errors were computed.")
  }
  if (jump$num_zero_entries == 0 && length(initial_distribution) == 0) {
    message("No trajectory enters at time zero, so the initial distribution cannot be estimated ",
            "(init.available = FALSE): initial distributions (compute_initial = TRUE) and occupation ",
            "probabilities are unavailable. Supply a known `initial_distribution` to obtain them.")
  }
}

# The occupation-probability weighted splitting rules need some initial distribution to compute occupation
# probabilities. Nodes without entries at time zero use their nearest ancestor's (or the pooled) distribution.
check_weighted_splitrule_initial <- function(splitrule, jump, initial_distribution, caller) {
  if (isTRUE(splitrule %in% c("petoprentice", "flemingharrington")) && jump$num_zero_entries == 0 &&
      length(initial_distribution) == 0) {
    stop(caller, "(): the ", splitrule, " splitting rule weights by occupation probabilities, which need an ",
         "initial distribution, but no trajectory enters at time zero. Supply a known `initial_distribution` ",
         "or choose another splitting rule.", call. = FALSE)
  }
}

# Refuses error and importance calculations when the probability of being under observation cannot be estimated,
# i.e. for left-truncated training data without trajectories entering at time zero (see inform_left_truncation).
# Stored errors are also missing when no estimation sample of the tree(s) has such trajectories (an honest tree whose
# holdout sample has none); the C++ code reports this case when the errors are recomputed.
stop_if_observation_unestimable <- function(model, caller, what = "Prediction errors") {
  if (isTRUE(model$left.truncation) && isTRUE(model$num.zero.entries == 0)) {
    stop(caller, "(): ", what, " are unavailable because no training trajectory enters at time zero: the ",
         "probability of being under observation of left-truncated data is estimated from time zero on.",
         call. = FALSE)
  }
  if (what == "Training errors" && isTRUE(model$left.truncation) && isTRUE(is.na(model$ibs))) {
    stop(caller, "(): ", what, " are unavailable because the tree's estimation sample (the holdout sample of an ",
         "honest tree) has no trajectory entering at time zero.", call. = FALSE)
  }
}

# Errors on new data weight the evaluation paths by the observation probabilities estimated from the training data,
# which assumes that both are observed in the same way. A visible difference in delayed entry deserves a warning.
warn_entry_mismatch <- function(model, jump, caller) {
  model_truncated <- isTRUE(model$left.truncation)
  if (model_truncated != isTRUE(jump$left_truncated)) {
    warning(caller, "(): the ", if (model_truncated) "training" else "evaluation", " data are left-truncated but the ",
            if (model_truncated) "evaluation" else "training", " data are not. The error weights use the ",
            "probabilities of being under observation estimated from the training data, which assumes that both ",
            "data sets have the same entry and censoring mechanism.", call. = FALSE)
  }
}

# Refuses compute_initial = TRUE when no initial distribution can be estimated or was supplied.
stop_if_initial_unavailable <- function(model, compute_initial, caller) {
  if (compute_initial && isFALSE(model$init.available)) {
    stop(caller, "(): the initial distribution is unavailable because no training trajectory enters at time ",
         "zero (init.available = FALSE). Refit with a known `initial_distribution` to obtain it.", call. = FALSE)
  }
}

normalize_fh_weights <- function(weights, argument_name) {
  if (is.null(weights)) {
    return(numeric(0))
  }
  if (!is.numeric(weights) || !is.null(dim(weights))) {
    stop(argument_name, " must be a numeric vector")
  }
  as.numeric(weights)
}

normalize_splitrule_par <- function(splitrule_par) {
  if (is.null(splitrule_par)) {
    return(numeric(0))
  }
  if (!is.numeric(splitrule_par) || !is.null(dim(splitrule_par)) ||
      length(splitrule_par) != 1) {
    stop("splitrule_par must be a single numeric value")
  }
  as.numeric(splitrule_par)
}

# validates the aggregation argument of jfforest() and returns "estimator" or "component"
normalize_aggregation <- function(aggregation) {
  if (!is.character(aggregation) || length(aggregation) != 1 || is.na(aggregation) ||
      !(aggregation %in% c("estimator", "component"))) {
    stop("aggregation must be \"estimator\" or \"component\"")
  }
  aggregation
}

normalize_max_depth <- function(max_depth) {
  if (is.null(max_depth)) {
    return(Inf)
  }
  if (!is.numeric(max_depth) || !is.null(dim(max_depth)) ||
      length(max_depth) != 1L || is.na(max_depth) || max_depth < 0 ||
      (!is.infinite(max_depth) && max_depth != floor(max_depth))) {
    stop("max_depth must be a non-negative whole number or Inf")
  }
  as.numeric(max_depth)
}

#' Predict from a fitted forest
#'
#' @param forest_list A fitted forest object from [jfforest()].
#' @param new_data Optional data.frame containing all fitted feature names,
#'   with the same variable types as the training data. Response columns are
#'   not needed; extra columns are ignored. Non-missing categorical values
#'   must occur in the training levels. Missing feature values are sent to the
#'   right daughter at each split on that feature. `NULL` returns ordinary
#'   training predictions using all trees. Stored OOB predictions are in
#'   `forest_list$oob.predictions`.
#' @param compute_censoring Should the censoring survival distribution also be
#'   estimated? For multi-state forests, returns out-of-bag estimates for
#'   training data and ordinary estimates for `new_data`. For survival forests,
#'   this applies when `new_data` is supplied. Defaults to `FALSE`; only
#'   valid for survival and multi-state forests. Estimates are averages of
#'   leaf Kaplan-Meier censoring survival probabilities (for left-truncated
#'   data, of the leaf probabilities of being under observation over the trees
#'   in which they are available; see [jfforest()]), or with
#'   `aggregation = "component"` the corresponding estimates of the weighted
#'   sample.
#' @param compute_initial Should predicted initial distributions also be returned?
#'   With left truncation, a leaf without observations entering at time zero
#'   uses its nearest ancestor's estimate; an initial distribution that cannot be
#'   estimated at all is `NA`. Requesting initial distributions from a model with
#'   `init.available = FALSE` is an error.
#'   For multi-state forests with deferred predictions, this also controls
#'   whether they are computed during the prediction call. Defaults to
#'   `FALSE`; only valid for multi-state forests.
#'
#' @details With `new_data = NULL`, returned predictions (and multi-state
#'   initial distributions when requested) use all trees. OOB predictions
#'   are stored separately in `forest_list$oob.predictions`; training
#'   censoring estimates use OOB trees. With `new_data`, all returned
#'   estimates use all trees. Training censoring estimates require OOB trees
#'   for the observation. With deferred predictions, this call
#'   computes the requested estimates; use the returned object to access them.
#'   A forest fitted with `aggregation = "component"` computes its estimates
#'   from the forest weights of each predicted observation (see the section on
#'   aggregation in [jfforest()]).
#'
#' @return Regression: A numeric vector with one predicted response per training
#'   observation. With `new_data`, a numeric matrix with one column and one
#'   row per observation.
#'
#'   Classification: A numeric vector of predicted class codes for training
#'   observations. With `new_data`, a numeric matrix whose first column,
#'   `prediction`, contains the class codes and whose remaining columns contain
#'   class probabilities, named by `forest_list$class.levels`. Class codes index
#'   these class levels. Training class probabilities are stored separately in
#'   `forest_list$predictions.prob`.
#'
#'   Survival: A matrix of estimated cumulative hazards (Nelson-Aalen
#'   estimators), with one row per observation and one column per time in
#'   `forest_list$unique.event.times`. With `new_data` and
#'   `compute_censoring = TRUE`, a list containing this matrix in `predictions`
#'   and censoring Kaplan-Meier estimates on the same grid in `censoring`.
#'   Without `new_data`, the returned object is the cumulative hazard matrix;
#'   stored out-of-bag censoring estimates, when available, can be accessed
#'   through `forest_list$censoring.oob`.
#'
#'   Multi-state: Predictions are a list of subjects when both optional
#'   estimates are disabled; access one subject with `result[[subject]]`.
#'   Otherwise, `result$predictions` contains the subject predictions. With
#'   `compute_initial = TRUE`, the result also has `init`. With
#'   `compute_censoring = TRUE`, it has `censoring`, a subject-by-event-time
#'   matrix. Training censoring estimates use out-of-bag trees; new-data
#'   estimates use all trees. The names `initial` for new-data initial
#'   distributions and `censoring.oob` for training censoring estimates are
#'   retained as aliases.
#' @md
#' @export
#'
# the main function for predicting with forests
jfforest.predict <- function(forest_list, new_data = NULL, compute_censoring = FALSE, compute_initial = FALSE) {
  if (forest_list$tree.type == "Multi-state") {
    stop_if_initial_unavailable(forest_list, compute_initial, "jfforest.predict")
  }
  # if new data is not supplied and predictions are already computed, return predictions based on training data
  if (is.null(new_data) & !is.null(forest_list$predictions)) {
    if (forest_list$tree.type != "Multi-state") {
      return(forest_list$predictions)
    } else {
      predictions <- as_jf_multistate_predictions(forest_list$predictions, forest_list$unique.event.times, forest_list$num.states)
      if (!compute_initial && !compute_censoring) {
        return(predictions)
      }
      result <- list("predictions" = predictions)
      if (compute_initial) {
        result$init <- forest_list$init
      }
      if (compute_censoring) {
        result$censoring.oob <- forest_list$censoring.oob
      }
      return(as_jf_multistate_prediction_result(result))
    }
  }
  # if new data is not supplied and predictions are not computed, compute the predictions based on the training data (in-bag and oob)
  if (is.null(new_data) & is.null(forest_list$predictions)) {
    cat("Computing predictions...\n")
    forest_list <- JFCppForestPredictTraining(forest_list, compute_initial, compute_censoring) # computes predictions from scratch
    if (forest_list$tree.type != "Multi-state") {
      return(forest_list$predictions)
    } else {
      predictions <- as_jf_multistate_predictions(forest_list$predictions, forest_list$unique.event.times, forest_list$num.states)
      if (!compute_initial && !compute_censoring) {
        return(predictions)
      }
      result <- list("predictions" = predictions)
      if (compute_initial) {
        result$init <- forest_list$init
      }
      if (compute_censoring) {
        result$censoring.oob <- forest_list$censoring.oob
      }
      return(as_jf_multistate_prediction_result(result))
    }
  }

  # when new data is supplied
  if (inherits(new_data, "data.frame")) {
    # if new data is supplied, start by preprocessing the data and
    # extracting relevant columns
    covariates <- forest_list$feature.names
    if (ncol(new_data) > 1) {
      new_data <- new_data[, covariates, drop = FALSE]  # ensures the columns have the same order as the original dataset
    }
    feature_indices <- which(names(new_data) %in% covariates) - 1
    processed_data <- preprocess_data(new_data, forest_list$categorical.levels)
    if (forest_list$tree.type != "Multi-state") {
      if (compute_censoring) {
        return(JFCppForestPredictCensoring(forest_list, processed_data$data, feature_indices,
                            processed_data$categorical, processed_data$unique_values))
      } else {
        predictions <- JFCppForestPredict(forest_list, processed_data$data, feature_indices,
                            processed_data$categorical, processed_data$unique_values)
        if (forest_list$tree.type == "Classification") {
          colnames(predictions) <- c("prediction", forest_list$class.levels)
        }
        return(predictions)
      }
    } else {
      result <- JFCppForestPredictMultistate(forest_list, processed_data$data, feature_indices,
                            processed_data$categorical, processed_data$unique_values, compute_initial, compute_censoring)
      if (compute_initial || compute_censoring) {
        result$predictions <- as_jf_multistate_predictions(result$predictions, forest_list$unique.event.times, forest_list$num.states)
        return(as_jf_multistate_prediction_result(result))
      }
      return(as_jf_multistate_predictions(result, forest_list$unique.event.times, forest_list$num.states))
    }
  } else {
    cat("Error: If new_data is supplied, it must be a data.frame with the same names as the original dataset \n")
  }
}

#' Compute forest prediction error
#'
#' @param forest_list A fitted forest object from [jfforest()].
#' @param new_data Optional evaluation data.frame. For regression,
#'   classification, and survival, include all fitted feature and response
#'   columns. For multi-state models, include the features here and supply
#'   responses in `jump_data`. Variable types and categorical levels must
#'   match the training data; responses must be fully observed apart from
#'   the model's censoring representation. `NULL` requests OOB errors.
#' @param jump_data Multi-state response paths in the same format as
#'   `jfforest()`'s `data`, with one path per row of `new_data` in the same order.
#'   Required only for evaluating multi-state models on new data; defaults
#'   to `NULL`.
#' @param state_weights Multi-state error weights as described in [jfforest()].
#'   Without new data, `NULL` gives the OOB errors with the weights used
#'   during fitting (stored, or computed on request for a forest fitted with
#'   `save_predictions = FALSE`), and supplied weights recompute the OOB errors
#'   with those weights; the forest and its stored errors are not changed.
#'   With new data, `NULL` uses the loss-specific defaults, regardless of the
#'   weights used during fitting.
#'
#' @details Without `new_data`, this function returns OOB errors, computing
#'   deferred survival or multi-state errors when needed. With `new_data`,
#'   predictions use all trees and errors are evaluated on those observations.
#'   Survival and multi-state probability scores account for censoring using
#'   inverse censoring probability weights. Training errors use OOB censoring
#'   estimates; new-data errors use censoring estimates from all trees.
#'   Survival and multi-state errors are computed a block of observations at a
#'   time, without a matrix of predictions for all observations, and computing
#'   errors does not change the forest.
#'
#'   For left-truncated data, the weights are inverse probabilities of being
#'   observed, as described in the section on left truncation in [jfforest()];
#'   without truncation they are the usual inverse censoring probability
#'   weights. The leaf estimates of the probability of being under observation
#'   are averaged over the (OOB) trees in which they are available (with
#'   `aggregation = "component"`, the probability is estimated from the
#'   weighted (OOB) sample instead). OOB errors
#'   leave out observations whose OOB trees have no initial distribution, as
#'   they leave out observations without OOB trees. Evaluation paths may enter
#'   after time zero and are scored from their entry time on. They are weighted
#'   by the probabilities of being under observation estimated from the
#'   training data, which assumes that the evaluation data have the same entry
#'   and censoring mechanism; a warning is given if exactly one of the two data
#'   sets is left-truncated. Errors are unavailable for a forest fitted to
#'   left-truncated data without observations entering at time zero, and every
#'   new-data prediction needs an initial distribution. For survival forests,
#'   evaluation data of a forest fitted with `Surv(entry, time, status)` need
#'   the entry column; their C-index is always available, and their Brier and
#'   Kullback--Leibler errors are `NA` when unavailable.
#'
#' @return A named list of error metrics. Smaller losses are better; larger
#'   `R2` is better.
#'
#'   * Regression: `mse.error` for OOB evaluation, or `error.mse` with new
#'     data, is mean squared error. `R2` is
#'     \eqn{1 - \mathrm{MSE}/\mathrm{Var}(y)}{1 - MSE / Var(y)}, using the empirical variance
#'     with divisor `n` on the evaluated responses; it can be negative.
#'   * Classification: `BS.error` is the squared class-probability error
#'     averaged over observations and classes. `normalised.BS.error` divides
#'     this by the score for uniform class probabilities, so 1 is the uniform
#'     baseline. `misclassification.error.total` is the overall proportion
#'     of wrong labels; `misclassification.error` gives this proportion within
#'     each observed class (or `NA` if that class is absent).
#'     `confusion.matrix` contains counts, with observed classes in rows and
#'     predicted classes in columns.
#'   * Survival: `C.error` is `1 - C-index`, so smaller values mean better
#'     concordance; with left truncation, a pair is compared only if the
#'     longer-lived observation entered before the earlier event time.
#'     `IBS.error` is the integrated Brier score for survival
#'     probabilities; `IKL.error` is the integrated Kullback-Leibler
#'     (logarithmic) loss. Their time-normalised counterparts are
#'     `normalised.IBS.error` and `normalised.IKL.error`.
#'   * Multi-state: `IBS.error`, `IKL.error`, and `IS.error` are the integrated
#'     Brier, Kullback-Leibler, and spherical losses for state occupation
#'     probabilities, with state weights as specified above. The corresponding
#'     fields are `normalised.IBS.error`, `normalised.IKL.error`, and
#'     `normalised.IS.error`.
#'
#'   Integrated scores use trapezoidal integration on the fitted event-time
#'   grid. Their `normalised.*` versions divide by the grid's final time,
#'   giving an average loss over time; normalisation
#'   does not guarantee a value between zero and one. This differs from the
#'   uniform-probability normalisation used for classification Brier scores.
#' @md
#' @export
#'
jfforest.error <- function(forest_list, new_data = NULL, jump_data = NULL, state_weights = NULL) {
  # if data is not supplied and error metrics are already computed, return the error based on OOB data
  if (is.null(new_data)) {
    if (forest_list$tree.type == "Regression") {
      return(list("mse.error" = forest_list$mse.error, "R2" = forest_list$R2))
    }
    if (forest_list$tree.type == "Classification") {
      return(list("BS.error" = forest_list$bs, "normalised.BS.error" = forest_list$bs.normalised,
                  "misclassification.error.total" = forest_list$misc.error.total , "misclassification.error" = forest_list$misc.error,
                  "confusion.matrix" = forest_list$confusion))
    }
    if (forest_list$tree.type == "Survival") {
      # if the errors are already computed and saved, simply return them, otherwise compute them from scratch
      if (!is.null(forest_list$C.error)) {
        return(list("C.error" = forest_list$C.error, "IBS.error" = forest_list$ibs, "normalised.IBS.error" = forest_list$ibs.normalised,
                    "IKL.error" = forest_list$ikl, "normalised.IKL.error" = forest_list$ikl.normalised))
      } else {
        # compute the errors from the forest, a block of observations at a time (forest_list is not changed)
        return(JFCppForestErrorSurvivalExternal(forest_list))
      }
    }
    if (forest_list$tree.type == "Multi-state") {
      stop_if_observation_unestimable(forest_list, "jfforest.error", "OOB prediction errors")
      if (!is.null(forest_list$ibs) && !isTRUE(is.na(forest_list$ibs)) && is.null(state_weights)) {
        return(list("IBS.error" = forest_list$ibs,
                    "normalised.IBS.error" = forest_list$ibs.normalised,
                    "IKL.error" = forest_list$ikl,
                    "normalised.IKL.error" = forest_list$ikl.normalised,
                    "IS.error" = forest_list$is,
                    "normalised.IS.error" = forest_list$is.normalised))
      } else {
        # errors computed on request use the weights supplied when fitting, as the stored errors do
        if (is.null(state_weights)) {
          state_weights <- forest_list$state.weights
        }
        if (is.null(state_weights)) {
          state_weights <- numeric(0)
        }
        return(JFCppForestErrorMultistateExternal(forest_list, state_weights))
      }
    }
  }

  # if new_data is supplied, compute predictions and error from scratch
  covariates <- forest_list$feature.names
  if (forest_list$tree.type == "Multi-state") {
    if (is.null(jump_data) || !is.data.frame(new_data)) {
      stop("For multi-state forests, jump_data and feature data must be supplied.")
    }
    if (length(jump_data) != nrow(new_data)) {
      stop("jump_data and new_data must contain the same number of observations.")
    }

    missing_columns <- setdiff(covariates, names(new_data))
    if (length(missing_columns) > 0) {
      stop("new_data is missing column(s): ", paste(missing_columns, collapse = ", "))
    }

    new_data <- new_data[, covariates, drop = FALSE]
    feature_indices <- which(names(new_data) %in% covariates) - 1
    processed_data <- preprocess_data(new_data, forest_list$categorical.levels)
    num_states <- forest_list$num.states
    jump <- validate_jump_data(jump_data, nrow(new_data), "jfforest.error", max_states = num_states)
    stop_if_observation_unestimable(forest_list, "jfforest.error", "Prediction errors")
    warn_entry_mismatch(forest_list, jump, "jfforest.error")
    jump_data <- jump$data
    max_response_length <- jump$max_response_length
    if (is.null(num_states)) {
      num_states <- jump$num_states
    }
    if (is.null(state_weights)) {
      state_weights <- numeric(0)
    }

    return(JFCppForestErrorMultistate(
      forest_list, max_response_length, num_states, jump_data, processed_data$data,
      feature_indices, processed_data$categorical, processed_data$unique_values, state_weights
    ))
  }

  response <- forest_list$response.names
  missing_columns <- setdiff(c(response, covariates), names(new_data))
  if (length(missing_columns) > 0) {
    stop("new_data is missing column(s): ", paste(missing_columns, collapse = ", "))
  }
  if (forest_list$tree.type == "Survival") {
    new_data <- check_survival_new_data(forest_list, new_data, "jfforest.error")
  }

  # ensures the response and features have the same order as the original dataset
  new_data <- new_data[, c(response, covariates), drop = FALSE]
  response_indices <- which(names(new_data) %in% response) - 1
  feature_indices <- which(names(new_data) %in% covariates) - 1
  processed_data <- preprocess_data(new_data, forest_list$categorical.levels)
  result <- JFCppForestError(forest_list, processed_data$data, feature_indices,
                             processed_data$categorical, processed_data$unique_values, response_indices)
  if (forest_list$tree.type == "Classification") {
    names(result$misclassification.error) <- forest_list$class.levels
    dimnames(result$confusion.matrix) <- list(
      observations = forest_list$class.levels,
      predicted = forest_list$class.levels
    )
  }
  return(result)
}

#' Variable importance for a fitted forest
#'
#' @param forest_list A fitted forest object from [jfforest()].
#' @param feature Name of one fitted feature, or `NULL` (the default) to
#'   compute importance for every feature.
#' @param seed Random seed for the perturbations. `NULL` draws a seed using
#'   R's current random-number state; supply a seed for reproducible results.
#' @param method Importance method. `"permute"` (the default) shuffles the
#'   selected feature among each tree's OOB observations. `"random"` sends
#'   observations to a random daughter whenever that feature is used for a
#'   split, with probabilities proportional to the daughter node sizes.
#' @param loss Loss function for importance: `"mse"` for regression,
#'   `"misc"` or `"brier"` for classification, and `"concordance"`, `"brier"`,
#'   or `"kl"` for survival; and `"brier"`, `"kl"`, or `"spherical"` for
#'   multi-state forests. `"default"` (the default) selects `"mse"`, `"misc"`,
#'   `"concordance"`, or `"brier"` for regression, classification, survival,
#'   or multi-state forests, respectively.
#'
#' @details Importance compares each tree's OOB loss before and after
#'   perturbing the selected feature, without refitting the tree. Positive
#'   values mean that perturbing the feature worsens predictions; values near
#'   zero indicate little change, and negative values mean that perturbation
#'   improves predictions on the OOB observations. Values are signed loss
#'   differences, not percentages, and depend on the selected loss and method.
#'
#'   Tree contributions are averaged over trees with a defined OOB loss.
#'   For survival with `method = "random"` and `loss = "concordance"`, the
#'   average is weighted by each tree's OOB observation count. Concordance
#'   importance uses the decrease in C-index, equivalently the increase in
#'   `1 - C-index`.
#'
#'   Regression uses mean squared error, and classification uses
#'   misclassification rate or the normalised Brier scale described in
#'   [jfforest.error()]. Survival and multi-state probability scores use
#'   censoring weights and time-normalised integrated losses. Multi-state
#'   scores evaluate state occupation probabilities derived from leaf
#'   Nelson-Aalen estimators and initial distributions; their state weights
#'   are always `1 / num_states` for Brier and spherical scores and 1 for
#'   Kullback-Leibler loss, regardless of `state_weights` used during fitting.
#'   The censoring weight of an OOB observation in a tree is the same for the
#'   unperturbed and the perturbed predictions, and it does not depend on the
#'   leaf of that tree: it uses the observation's probability of being under
#'   observation averaged over its other OOB trees (leave-one-tree-out).
#'   Weights from the observation's own leaf would be estimated from the same
#'   in-bag sample as the unperturbed prediction, which biases the importance
#'   of a feature without effect (upwards under left truncation, downwards
#'   under right censoring). An observation that is out of bag in no other
#'   tree keeps the weight of its own leaf, so a one-tree forest uses its leaf
#'   weights. Without censoring and truncation all weights are one over the
#'   OOB sample size and the choice does not matter.
#'
#'   For survival and multi-state forests fitted to left-truncated data, the
#'   weights are the inverse probabilities of being observed described in
#'   [jfforest()], and observations are scored from their entry time on. Trees
#'   without observations entering at time zero in their estimation sample
#'   cannot estimate these probabilities and are left out of the average.
#'   Importance is unavailable if no training observation enters at time zero,
#'   except survival concordance importance, whose C-index compares a pair
#'   only if the longer-lived observation entered before the earlier event
#'   time.
#'
#'   The forest must have OOB observations; sampling without replacement at
#'   `sample_rate = 1` leaves none. Survival concordance also needs comparable
#'   survival pairs, and probability scores need observed event times.
#'   Required leaf estimates are computed when needed, so fitting with
#'   `save_predictions = FALSE` does not prevent VIMP calculation. Importance
#'   is computed tree by tree, so it does not depend on the aggregation of the
#'   forest: with the same seeds, a forest fitted with
#'   `aggregation = "component"` gives the same importance as one fitted with
#'   `aggregation = "estimator"`. Such a forest computes the leaf estimates of
#'   all its trees from its leaf memberships for the call, which temporarily
#'   needs the memory of an estimator-aggregated forest, and frees them
#'   afterwards.
#'   For an all-feature call, separate seeds are generated for each feature;
#'   a single-feature call with the same seed need not give the identical value.
#'
#' @return A VIMP-only list with class `jf_vimp`, for both single-feature and
#'   all-feature calls. Its `vimp` field is a named list of numeric importance
#'   values. Use `result$vimp` for all computed values or
#'   `result$vimp[["feature_name"]]` for one feature. Printing displays the
#'   first 20 values; use `print(result, n = Inf)` to display all values.
#' @md
#' @export
#'
jfforest.vimp <- function(forest_list, feature = NULL, seed = NULL, method = "permute", loss = "default") {
  if (forest_list$tree.type == "Multi-state") {
    stop_if_observation_unestimable(forest_list, "jfforest.vimp", "Variable importance measures")
  }
  if (is.null(seed)) {
    seed <- runif(n = 1, min = 1, max = 10^6)
  }
  # if no feature is supplied, compute VIMP for all features in the forest
  if (is.null(feature)) {
    values <- JFCppForestVIMP(forest_list, seed, method, loss)
  } else {
    value <- JFCppForestVIMPFeature(forest_list, feature, seed, method, loss)
    values <- list(value)
    names(values) <- feature
  }
  as_jf_vimp(values)
}

#' Forest weights of a component-aggregated forest
#'
#' @param forest_list A survival or multi-state forest fitted by [jfforest()]
#'   with `aggregation = "component"`.
#' @param new_data Optional data.frame containing all fitted feature names, as
#'   for [jfforest.predict()]. `NULL` (the default) returns the weights of the
#'   training observations.
#' @param oob For the training observations, whether to use only the trees in
#'   which an observation is out of bag (`TRUE`, the default), as the OOB
#'   predictions and errors do, or all trees, as the training predictions do.
#'   Ignored with `new_data`, whose weights use all trees.
#'
#' @details The forest weight of training observation `i` for an observation
#'   `x` is
#'   \deqn{w_i(x) = \frac{1}{B} \sum_{b=1}^{B} \frac{c_{ib}(x)}{|L_b(x)|},}{w_i(x) = (1 / B) sum_b c_ib(x) / |L_b(x)|,}
#'   with the sum over the `B` trees used, \eqn{L_b(x)}{L_b(x)} the leaf of `x`
#'   in tree `b`, \eqn{c_{ib}(x)}{c_ib(x)} the number of times `i` belongs to the
#'   estimation sample of that leaf (its holdout sample for honest trees, with
#'   bootstrap multiplicities) and \eqn{|L_b(x)|}{|L_b(x)|} the size of that
#'   sample. The weights of an observation sum to one, and the predictions of
#'   the forest are the leaf estimators of the weighted sample (see the section
#'   on aggregation in [jfforest()]). A training observation without out-of-bag
#'   trees has no out-of-bag weights.
#'
#' @return A data.frame with one row for every positive weight, sorted by `row`
#'   and `observation`: `row` is the observation `x` (a row of the training
#'   data, or of `new_data`), `observation` the training observation `i` and
#'   `weight` the weight \eqn{w_i(x)}{w_i(x)}.
#' @md
#' @export
#'
jfforest.weights <- function(forest_list, new_data = NULL, oob = TRUE) {
  if (!(forest_list$tree.type %in% c("Survival", "Multi-state"))) {
    stop("Forest weights are only available for survival and multi-state forests")
  }
  if (forest_aggregation(forest_list) != "component") {
    stop("Forest weights need a forest fitted with aggregation = \"component\"")
  }
  if (!is.logical(oob) || length(oob) != 1 || is.na(oob)) {
    stop("oob must be TRUE or FALSE")
  }
  if (is.null(new_data)) {
    weights <- JFCppForestWeightsTraining(forest_list, oob)
  } else {
    if (!is.data.frame(new_data)) {
      stop("new_data must be a data.frame containing the fitted features")
    }
    covariates <- forest_list$feature.names
    missing_columns <- setdiff(covariates, names(new_data))
    if (length(missing_columns) > 0) {
      stop("new_data is missing column(s): ", paste(missing_columns, collapse = ", "))
    }
    new_data <- new_data[, covariates, drop = FALSE]
    feature_indices <- which(names(new_data) %in% covariates) - 1
    processed_data <- preprocess_data(new_data, forest_list$categorical.levels)
    weights <- JFCppForestWeights(forest_list, processed_data$data, feature_indices, processed_data$categorical,
                                  processed_data$unique_values)
  }
  data.frame(row = weights$row, observation = weights$observation, weight = weights$weight)
}

# the aggregation of a fitted survival or multi-state forest ("estimator" for forests fitted before the option existed)
forest_aggregation <- function(forest_list) {
  if (is.null(forest_list$aggregation)) "estimator" else forest_list$aggregation
}

#' Print information about a fitted JumpForests tree
#'
#' Displays summary information about a fitted tree, including tree type,
#' data info, and training/prediction errors. Can optionally print full tree details.
#'
#' @param tree_list A fitted tree object returned by \code{\link{jftree}}.
#' @param full If `TRUE`, also prints the full tree structure with all split
#'   thresholds and feature IDs. Default is `FALSE`.
#'
#' @return Invisible NULL. Prints information to console as a side effect.
#' @export
#'
print_tree <- function(tree_list, full = FALSE) {
  # print type of tree
  if (tree_list$tree.type == "Regression") {
    cat("Type of tree: Regression\n")
  }
  if (tree_list$tree.type == "Classification") {
    cat("Type of tree: Classification\n")
  }
  if (tree_list$tree.type == "Survival") {
    cat("Type of tree: Survival\n")
  }
  if (tree_list$tree.type == "Multi-state") {
    cat("Type of tree: Multi-state\n")
  }

  # print basic data info
  cat("Number of observations:", tree_list$num.obs, "\n")
  cat("Number of features:", tree_list$num.features, "\n")

  if (tree_list$tree.type == "Regression") {
    cat("Training error (MSE):",tree_list$mse.error, "\n")
    cat("Training error (R^2):",tree_list$R2, "\n")
  }
  if (tree_list$tree.type == "Classification") {
    cat("Training error (overall misclassification):",tree_list$misc.error.total, "\n")
    cat("Training error (Brier score):", tree_list$bs, "\n")
    if (!is.null(tree_list$bs.normalised)) {
      cat("Training error (normalised Brier score):", tree_list$bs.normalised, "\n")
    }
    cat("Training error (class-wise misclassification):\n")
    print(tree_list$misc.error)
    cat("Confusion matrix:\n")
    confusion <- tree_list$confusion
    if (is.null(dimnames(confusion)) && !is.null(tree_list$class.levels)) {
      dimnames(confusion) <- list(
        observations = tree_list$class.levels,
        predicted = tree_list$class.levels
      )
    }
    print(confusion)
  }
  if (tree_list$tree.type == "Survival") {
    cat("Number of deaths:", tree_list$num.deaths, "\n")
    if (length(tree_list$unique.event.times) <= 20) {
      cat("Unique event times:", tree_list$unique.event.times, "\n")
    }
    print_survival_entry_information(tree_list)
    if (is.null(tree_list$C.error)) {
      cat("Training errors: not computed (save_predictions = FALSE); see jftree.error()\n")
    } else if (isTRUE(tree_list$left.truncation) && isTRUE(is.na(tree_list$ibs))) {
      cat("Training error (C-index):",tree_list$C.error, "\n")
      cat("Training errors (IBS, IKL): unavailable (no observation in the estimation sample enters at time zero)\n")
    } else {
      cat("Training error (C-index):",tree_list$C.error, "\n")
      cat("Training error (IBS):", tree_list$ibs, "\n")
      cat("Training error (normalised IBS):", tree_list$ibs.normalised, "\n")
      cat("Training error (IKL):", tree_list$ikl, "\n")
      cat("Training error (normalised IKL):", tree_list$ikl.normalised, "\n")
    }
  }
  if (tree_list$tree.type == "Multi-state") {
    if (length(tree_list$unique.event.times) <= 20) {
      cat("Unique event times:", tree_list$unique.event.times, "\n")
    }
    print_entry_information(tree_list)
    if (isTRUE(tree_list$left.truncation) && isTRUE(tree_list$num.zero.entries == 0)) {
      cat("Training errors: unavailable (no trajectory enters at time zero)\n")
    } else if (is.null(tree_list$ibs)) {
      cat("Training errors: not computed (save_predictions = FALSE); see jftree.error()\n")
    } else {
      cat("Training error (IBS):", tree_list$ibs, "\n")
      cat("Training error (normalised IBS):", tree_list$ibs.normalised, "\n")
      cat("Training error (IKL):", tree_list$ikl, "\n")
      cat("Training error (normalised IKL):", tree_list$ikl.normalised, "\n")
      cat("Training error (IS):", tree_list$is, "\n")
      cat("Training error (normalised IS):", tree_list$is.normalised, "\n")
    }
  }

  # print hyperparameters
  cat("Minimal node size:", tree_list$min.node.size, "\n")
  cat("Maximum tree depth:", tree_list$max.depth, "\n")
  cat("Number of selected features in each split:", tree_list$mtry, "\n")
  cat("Number of possible splits considered for each feature:", tree_list$nsplits, "\n")
  cat("Splitting rule:", tree_list$splitrule, "\n")
  if (!is.null(tree_list$splitrule.par)) {
    cat("Splitting-rule parameter:", tree_list$splitrule.par, "\n")
  }
  if (tree_list$honest) {
    cat("Honest: Yes \n")
  } else {
    cat("Honest: No \n")
  }

  # print info about the tree itself
  cat("Number of nodes:", tree_list$num.nodes, "\n")
  cat("Number of terminal nodes:", tree_list$num.terminal.nodes, "\n")
  cat("Tree depth:", tree_list$tree.depth, "\n")

  if (full) {
    full_info <- getTreeTable(tree_list$Tree)
    # determine categorical status
    categorical_features <- full_info$categorical
    categorical <- rep(0, tree_list$num.nodes)
    for (i in 1:tree_list$num.nodes) {
      categorical[i] <- categorical_features[full_info$feature.IDs[i] + 1]
    }
    table <- data.frame(NodeID = 0:(tree_list$num.nodes-1),
                        LeftDaughter = full_info$left.daughters,
                        RightDaughter = ifelse(full_info$left.daughters == 0, 0, full_info$left.daughters + 1),
                        FeatureID = full_info$feature.IDs,
                        Thresholds = sapply(full_info$thresholds, function(x) {paste0("{", paste(x, collapse = ", "), "}")}),
                        Categorical = categorical,
                        NodeDepth = full_info$depths)
    print(table)
  }
}

#' Print information about a fitted JumpForests forest
#'
#' Displays summary information about a fitted random forest, including forest type,
#' data info, and out-of-bag errors (only available if predictions are computed and
#' saved in the forest, i.e. if save_predictions = `TRUE`)
#'
#' @param forest_list A fitted forest object returned by \code{\link{jfforest}}.
#'
#' @return Invisible NULL. Prints information to console as a side effect.
#' @export
#'
print_forest <- function(forest_list) {
  # print type of forest
  if (forest_list$tree.type == "Regression") {
    cat("Type of tree: Regression\n")
  }
  if (forest_list$tree.type == "Classification") {
    cat("Type of tree: Classification\n")
  }
  if (forest_list$tree.type == "Survival") {
    cat("Type of tree: Survival\n")
  }
  if (forest_list$tree.type == "Multi-state") {
    cat("Type of tree: Multi-state\n")
  }

  # print basic data info
  cat("Number of observations:", forest_list$num.obs, "\n")
  cat("Number of features:", forest_list$num.features, "\n")

  if (forest_list$tree.type == "Regression") {
    cat("OOB error (MSE):", forest_list$mse.error, "\n")
    cat("OOB error (R2:)", forest_list$R2, "\n")
  }
  if (forest_list$tree.type == "Classification") {
    cat("OOB error (overall misclassification)", forest_list$misc.error.total, "\n")
    cat("OOB error (Brier score)", forest_list$bs, "\n")
    if (!is.null(forest_list$bs.normalised)) {
      cat("OOB error (normalised Brier score):", forest_list$bs.normalised, "\n")
    }
    cat("OOB error (class-wise misclassification):\n")
    print(forest_list$misc.error)
    confusion <- forest_list$confusion
    if (is.null(dimnames(confusion)) && !is.null(forest_list$class.levels)) {
      dimnames(confusion) <- list(
        observations = forest_list$class.levels,
        predicted = forest_list$class.levels
      )
    }
    print(confusion)
  }
  if (forest_list$tree.type == "Survival") {
    cat("Number of deaths:", forest_list$num.deaths, "\n")
    if (length(forest_list$unique.event.times) <= 20) {
      cat("Unique event times:", forest_list$unique.event.times, "\n")
    }
    print_survival_entry_information(forest_list)
    if (!is.null(forest_list$C.error)) {
      cat("OOB error (C-index):", forest_list$C.error, "\n")
    }
    if (isTRUE(forest_list$left.truncation) && isTRUE(is.na(forest_list$ibs))) {
      cat("OOB errors (IBS, IKL): unavailable (no observation in the estimation samples enters at time zero)\n")
    } else if (!is.null(forest_list$ibs)) {
      cat("OOB error (IBS):", forest_list$ibs, "\n")
      cat("OOB error (normalised IBS):", forest_list$ibs.normalised, "\n")
      cat("OOB error (IKL):", forest_list$ikl, "\n")
      cat("OOB error (normalised IKL):", forest_list$ikl.normalised, "\n")
    }
  }
  if (forest_list$tree.type == "Multi-state") {
    if (length(forest_list$unique.event.times) <= 20) {
      cat("Unique event times:", forest_list$unique.event.times, "\n")
    }
    print_entry_information(forest_list)
    if (isTRUE(forest_list$left.truncation) && isTRUE(forest_list$num.zero.entries == 0)) {
      cat("OOB errors: unavailable (no trajectory enters at time zero)\n")
    } else if (!is.null(forest_list$ibs)) {
      cat("OOB error (IBS):", forest_list$ibs, "\n")
      cat("OOB error (normalised IBS):", forest_list$ibs.normalised, "\n")
      cat("OOB error (IKL):", forest_list$ikl, "\n")
      cat("OOB error (normalised IKL):", forest_list$ikl.normalised, "\n")
      cat("OOB error (IS):", forest_list$is, "\n")
      cat("OOB error (normalised IS):", forest_list$is.normalised, "\n")
    }
  }

  # print hyperparameters
  if (forest_list$sampling.type) {
    cat("Subsampling scheme: With replacement \n")
  } else {
    cat("Subsampling scheme: Without replacement \n")
  }
  cat("Minimal node size:", forest_list$min.node.size, "\n")
  cat("Maximum depth allowed:", forest_list$max.depth, "\n")
  cat("Number of selected features in each split:", forest_list$mtry, "\n")
  cat("Number of possible splits considered for each feature:", forest_list$nsplits, "\n")
  cat("Splitting rule:", forest_list$splitrule, "\n")
  if (!is.null(forest_list$splitrule.par)) {
    cat("Splitting-rule parameter:", forest_list$splitrule.par, "\n")
  }
  if (forest_list$honest) {
    cat("Honest: Yes \n")
    cat("Resample size used to grow trees:", floor(forest_list$subsample.size/2), "(approx.)", "\n")
    if (forest_list$double.bootstrap) {
      cat("Double bootstrap: Yes", "\n")
    } else {
      cat("Double bootstrap: No", "\n")
    }
  } else {
    cat("Honest: No \n")
    cat("Resample size used to grow trees:", forest_list$subsample.size, "\n")
  }

  # print info about the forest itself
  cat("Number of trees:", forest_list$num.trees,"\n")
  if (forest_list$tree.type %in% c("Survival", "Multi-state")) {
    cat("Aggregation:", forest_aggregation(forest_list), "\n")
  }
  cat("Average number of nodes:", forest_list$avg.num.nodes, "\n")
  cat("Average number of terminal nodes:", forest_list$avg.num.terminal.nodes, "\n")
  cat("Average tree depth:", forest_list$avg.tree.depth, "\n")
}

# prints left-truncation and initial-distribution information for multi-state models (nothing for ordinary data)
print_entry_information <- function(model) {
  if (isTRUE(model$left.truncation)) {
    cat("Left truncation: Yes (", model$num.zero.entries, " of ", model$num.obs,
        " trajectories enter at time zero)\n", sep = "")
  }
  if (!is.null(model$initial.distribution)) {
    cat("Initial distribution: supplied (", paste(format(model$initial.distribution), collapse = ", "), ")\n", sep = "")
  } else if (isFALSE(model$init.available)) {
    cat("Initial distribution: unavailable (no trajectory enters at time zero)\n")
  } else if (isTRUE(model$left.truncation)) {
    sources <- model$init.leaf.sources
    num_leaves <- sum(sources)
    leaves <- if (is.null(model$num.trees)) " leaves" else " leaves (across all trees)"
    cat("Initial distribution: estimated from trajectories entering at time zero; ",
        sources[["ancestor"]], " of ", num_leaves, leaves, " use their nearest ancestor", sep = "")
    if (sources[["unavailable"]] > 0) {
      cat(" and ", sources[["unavailable"]], " have none", sep = "")
    }
    cat("\n")
  }
}

# Prints the entry information of a left-truncated survival model (nothing without truncation).
print_survival_entry_information <- function(model) {
  if (isTRUE(model$left.truncation)) {
    cat("Left truncation: Yes (", model$num.zero.entries, " of ", model$num.obs,
        " observations enter at time zero)\n", sep = "")
  }
}

# prepares the DataFrame data to be processed by the C++ struct Data
# it is up to the user to make sure that categorical variables are supplied
# either as a Factor, chr or as Booleans, while continuous variables should
# be numeric
preprocess_data <- function(data, categorical_levels = NULL) {
  categorical <- rep(0, ncol(data))
  unique_values <- rep(0, ncol(data))
  new_categorical_levels <- vector("list", ncol(data))
  names(new_categorical_levels) <- names(data)

  for (i in 1:ncol(data)) {
    current_levels <- categorical_levels[[names(data)[i]]]
    has_training_levels <- !is.null(current_levels)
    if (has_training_levels || inherits(data[, i], "character") || inherits(data[, i], "factor")) {
      if (is.null(current_levels) && inherits(data[, i], "factor")) {
        current_levels <- levels(data[, i])
      } else if (is.null(current_levels)) {
        current_levels <- sort(unique(data[, i]))
      }
      encoded <- match(as.character(data[, i]), current_levels)
      unknown <- is.na(encoded) & !is.na(data[, i])
      if (any(unknown)) {
        stop("New categorical value(s) in ", names(data)[i], " not seen in the training data.")
      }
      data[, i] <- encoded
      categorical[i] <- 1
      unique_values[i] <- length(current_levels)
      new_categorical_levels[[i]] <- current_levels
    } else if (inherits(data[, i], "logical")) {
      current_levels <- c("FALSE", "TRUE")
      encoded <- match(as.character(data[, i]), current_levels)
      unknown <- is.na(encoded) & !is.na(data[, i])
      if (any(unknown)) {
        stop("New categorical value(s) in ", names(data)[i], " not seen in the training data.")
      }
      data[, i] <- encoded
      categorical[i] <- 1
      unique_values[i] <- length(current_levels)
      new_categorical_levels[[i]] <- current_levels
    }
  }
  list(data = data, unique_values = unique_values, categorical = categorical,
       categorical_levels = new_categorical_levels)
}

# function for computing the Aalen-Johansen estimator from a Nelson-Aalen estimator
# na is the Nelson-Aalen estimator, a list of matrices
# a0 is the initial value for the AJ estimator (assumed to be the identity if a0 is not supplied)
aj <- function(na, a0 = NULL) {
  res <- list()
  if(is.null(a0)) {
    a0 = diag(dim(na[[1]])[1])
  }
  res[[1]] <- a0
  for (i in seq_along(na)[-1L]) {
    Delta <- na[[i]] - na[[i - 1]]
    res[[i]] <- res[[i - 1]] + as.vector(res[[i - 1]] %*% Delta) - res[[i - 1]] * rowSums((Delta))
  }
  res
}

#' Compute occupation probabilities from initial distribution and Nelson-Aalen estimator
#'
#' Computes state occupation probabilities by combining the initial state distribution
#' with the Aalen-Johansen estimator derived from the Nelson-Aalen estimator.
#'
#' @param init A finite numeric vector of initial state probabilities, one per
#'   state. Probabilities must be between zero and one and sum to one.
#' @param na The Nelson-Aalen estimator for one individual: a non-empty list of
#'   equally sized square numeric cumulative intensity matrices in time order.
#'   The first matrix must be zero. Diagonal entries must equal the negative
#'   sum of the off-diagonal entries in their row.
#'
#' @details Pass `predictions[[i]]` when both optional prediction flags are
#'   disabled, or `result$predictions[[i]]` otherwise. With
#'   `compute_initial = TRUE`, use `result$init[[i]]` for `init`.
#'   Invalid inputs or intensity increments that cannot produce valid
#'   probabilities raise an informative error.
#'
#' @return A list of occupation probability matrices.
#' @export
#'
occupation_prob <- function(init, na) {
  if (missing(init)) {
    jf_probability_error("occupation_prob", "`init` is missing. Supply an initial distribution, such as c(1, 0, 0), or result$init[[i]].")
  }
  if (missing(na)) {
    jf_probability_error("occupation_prob", "`na` is missing. Supply the Nelson-Aalen estimator for one individual.")
  }
  num_states <- validate_jf_nelson_aalen(na, "occupation_prob")
  validate_jf_initial_distribution(init, num_states, "occupation_prob")
  lapply(checked_jf_aalen_johansen(na, "occupation_prob"), function(z) init %*% z)
}

#' Compute transition probabilities via the Aalen-Johansen estimator from a
#' Nelson-Aalen estimator by directly applying the product integral. Only valid
#' for Markov models.
#'
#' @param na The Nelson-Aalen estimator for one individual: a non-empty list of
#'   equally sized square numeric cumulative intensity matrices in time order.
#'   The first matrix must be zero. Diagonal entries must equal the negative
#'   sum of the off-diagonal entries in their row.
#'
#' @details Pass `predictions[[i]]` when both optional prediction flags are
#'   disabled, or `result$predictions[[i]]` otherwise. Invalid inputs or
#'   intensity increments that cannot produce valid probabilities raise an
#'   informative error.
#'
#' @return A list of Aalen-Johansen estimator matrices.
#' @export
transition_prob <- function(na) {
  if (missing(na)) {
    jf_probability_error("transition_prob", "`na` is missing. Supply the Nelson-Aalen estimator for one individual.")
  }
  validate_jf_nelson_aalen(na, "transition_prob")
  checked_jf_aalen_johansen(na, "transition_prob")
}

jf_probability_error <- function(caller, message) {
  stop(paste0(caller, "(): ", message), call. = FALSE)
}

validate_jf_nelson_aalen <- function(na, caller) {
  individual_hint <- "Supply one individual's estimator: predictions[[i]] or result$predictions[[i]]."
  if (is.null(na)) {
    jf_probability_error(caller, paste("`na` is NULL.", individual_hint))
  }
  if (inherits(na, "jf_multistate_prediction_result")) {
    jf_probability_error(caller, "`na` is a complete prediction result. Use result$predictions[[i]] for one individual.")
  }
  if (inherits(na, "jf_multistate_forest") || inherits(na, "jf_multistate_tree")) {
    jf_probability_error(caller, "`na` is a fitted model. Use fitted_model$predictions[[i]] for one individual.")
  }
  if (inherits(na, "jf_multistate_predictions")) {
    jf_probability_error(caller, "`na` contains predictions for all individuals. Use predictions[[i]] for one individual.")
  }
  if (!is.list(na) || is.data.frame(na) || length(na) == 0L) {
    jf_probability_error(caller, paste("`na` must be a non-empty list of square numeric matrices, one per event time.", individual_hint))
  }

  tolerance <- sqrt(.Machine$double.eps)
  num_states <- NULL
  previous <- NULL
  for (i in seq_along(na)) {
    current <- na[[i]]
    label <- paste0("`na[[", i, "]]`")
    if (!is.matrix(current) || !is.numeric(current) || is.complex(current)) {
      jf_probability_error(caller, paste(label, "must be a square numeric matrix.", individual_hint))
    }
    if (nrow(current) == 0L || nrow(current) != ncol(current)) {
      jf_probability_error(caller, paste(label, "must be a non-empty square matrix."))
    }
    if (is.null(num_states)) {
      num_states <- nrow(current)
      off_diagonal <- row(current) != col(current)
    } else if (nrow(current) != num_states) {
      jf_probability_error(caller, paste0(label, " must have ", num_states, " rows and columns, matching na[[1]]."))
    }
    if (any(!is.finite(current))) {
      jf_probability_error(caller, paste(label, "contains NA, NaN or infinite values. All intensities must be finite."))
    }
    if (any(current[off_diagonal] < -tolerance)) {
      jf_probability_error(caller, paste(label, "has negative off-diagonal intensities. Cumulative transition intensities must be non-negative."))
    }
    row_totals <- rowSums(current)
    if (any(!is.finite(row_totals)) ||
        any(abs(row_totals) > tolerance * pmax(1, rowSums(abs(current))))) {
      jf_probability_error(caller, paste(label, "has an invalid diagonal. Each diagonal entry must equal the negative sum of the other entries in its row."))
    }
    if (i == 1L) {
      if (any(abs(current) > tolerance)) {
        jf_probability_error(caller, "`na[[1]]` must be a zero matrix at time zero. Prepend a zero matrix to an estimator that starts at its first event.")
      }
    } else {
      increment <- current - previous
      if (any(!is.finite(increment))) {
        jf_probability_error(caller, paste("The intensity increment at", label, "is not finite. Check the cumulative intensity values."))
      }
      if (any(increment[off_diagonal] < -tolerance)) {
        jf_probability_error(caller, paste(label, "has decreasing cumulative intensities. Check that the matrices are in event-time order."))
      }
      diag(increment) <- 0
      if (any(rowSums(increment) > 1 + tolerance)) {
        jf_probability_error(caller, paste(label, "has a total outgoing intensity increment greater than one. These increments cannot produce valid transition probabilities."))
      }
    }
    previous <- current
  }
  num_states
}

validate_jf_initial_distribution <- function(init, num_states, caller) {
  if (is.null(init)) {
    jf_probability_error(caller, "`init` is NULL. Supply an initial distribution or predict with compute_initial = TRUE and use result$init[[i]].")
  }
  if (!is.numeric(init) || is.complex(init) || !is.null(dim(init))) {
    jf_probability_error(caller, "`init` must be a numeric vector with one probability per state, such as c(1, 0, 0).")
  }
  if (length(init) != num_states) {
    jf_probability_error(caller, paste0("`init` must contain ", num_states,
      " probabilities, matching the number of states in `na`; received ", length(init), "."))
  }
  if (any(!is.finite(init))) {
    jf_probability_error(caller, "`init` contains NA, NaN or infinite values. All probabilities must be finite.")
  }
  if (any(init < 0 | init > 1)) {
    jf_probability_error(caller, "Every probability in `init` must be between zero and one.")
  }
  if (abs(sum(init) - 1) > sqrt(.Machine$double.eps)) {
    jf_probability_error(caller, "The probabilities in `init` must sum to one.")
  }
  invisible(NULL)
}

checked_jf_aalen_johansen <- function(na, caller) {
  probabilities <- tryCatch(aj(na), error = function(error) {
    jf_probability_error(caller, paste("Could not compute the Aalen-Johansen estimator:", conditionMessage(error)))
  })
  tolerance <- sqrt(.Machine$double.eps)
  for (i in seq_along(probabilities)) {
    current <- probabilities[[i]]
    if (any(!is.finite(current)) || any(current < -tolerance | current > 1 + tolerance) ||
        any(abs(rowSums(current) - 1) > tolerance)) {
      jf_probability_error(caller, paste0("`na` does not produce valid transition probabilities at time index ", i,
        ". Check the cumulative intensity matrices and their increments."))
    }
  }
  probabilities
}

# Add a print class to the existing list of subject-by-time Nelson--Aalen matrices.
# The nested lists and matrices retain their original indexing and values.
as_jf_multistate_predictions <- function(predictions, event_times, num_states, model_type = "forest") {
  if (is.null(predictions)) {
    return(NULL)
  }
  structure(predictions, class = c("jf_multistate_predictions", "list"),
            event_times = event_times, num_states = num_states, model_type = model_type)
}

as_jf_multistate_prediction_result <- function(result, model_type = "forest") {
  # Use the same explicit field names for training and new data. Retain the
  # existing names as aliases, sharing the underlying lists and matrices.
  initial <- result[["initial", exact = TRUE]]
  if (is.null(initial)) {
    initial <- result[["predictions.init", exact = TRUE]]
  }
  if (!is.null(initial)) {
    result$init <- initial
  }
  censoring_oob <- result[["censoring.oob", exact = TRUE]]
  if (!is.null(censoring_oob)) {
    result$censoring <- censoring_oob
  }
  class(result) <- c("jf_multistate_prediction_result", "list")
  attr(result, "model_type") <- model_type
  result
}

print_jf_multistate_prediction_summary <- function(x) {
  cat("  Number of observations:", length(x), "\n")
  cat("  Event times:", length(attr(x, "event_times")), "\n")
  cat("  States:", as.integer(attr(x, "num_states")), "\n")
}

jf_multistate_prediction_output <- function(compute_initial, compute_censoring, model_type = "forest") {
  prediction_function <- if (identical(model_type, "tree")) "jftree.predict" else "jfforest.predict"
  if (compute_initial && compute_censoring) {
    return(paste(
      "Output: A list containing a list of Nelson-Aalen estimators, a list of initial distributions and a matrix of the censoring Kaplan-Meier estimators.",
      "To access the Nelson-Aalen estimator for individual i, use $predictions[[i]], for the initial distribution, use $init[[i]] and for the censoring, $censoring[i,]."
    ))
  }
  if (compute_initial) {
    return(paste(
      "Output: A list containing a list of Nelson-Aalen estimators and the estimated initial distribution.",
      "To obtain the former for individual i, use $predictions[[i]], for the latter, $init[[i]].",
      paste0("To also obtain censoring estimates, add compute_censoring = TRUE in ", prediction_function, ".")
    ))
  }
  if (compute_censoring) {
    return(paste(
      "Output: A list containing a list of Nelson-Aalen estimators and the censoring Kaplan-Meier estimators, the latter a matrix with a row for each individual.",
      "To obtain the Nelson-Aalen estimator for individual i, use $predictions[[i]], for the censoring, $censoring[i,].",
      paste0("To also obtain the initial distribution, add compute_initial = TRUE in ", prediction_function, ".")
    ))
  }
  paste(
    "Output: A list of Nelson-Aalen estimators for every individual.",
    "To access the Nelson--Aalen estimator for individual i, use [[i]].",
    paste0("Add compute_initial = TRUE in ", prediction_function,
      " to also obtain initial distribution estimates and compute_censoring = TRUE in ",
      prediction_function, " to obtain censoring estimates.")
  )
}

#' @export
print.jf_multistate_predictions <- function(x, ...) {
  cat("Multi-state Nelson--Aalen predictions\n")
  print_jf_multistate_prediction_summary(x)
  cat("  ", jf_multistate_prediction_output(FALSE, FALSE, attr(x, "model_type")), "\n", sep = "")
  invisible(x)
}

#' @export
print.jf_multistate_prediction_result <- function(x, ...) {
  model_type <- attr(x, "model_type")
  if (is.null(model_type)) {
    model_type <- "forest"
  }
  cat("Multi-state", model_type, "prediction result\n")
  print_jf_multistate_prediction_summary(x$predictions)
  compute_initial <- !is.null(x[["init", exact = TRUE]]) ||
    !is.null(x[["initial", exact = TRUE]])
  compute_censoring <- !is.null(x[["censoring", exact = TRUE]]) ||
    !is.null(x[["censoring.oob", exact = TRUE]])
  cat("  ", jf_multistate_prediction_output(compute_initial, compute_censoring, model_type), "\n", sep = "")
  invisible(x)
}

#' Print a fitted JumpForests forest
#'
#' @param x A fitted forest returned by [jfforest()].
#' @param ... Additional arguments, currently unused.
#' @return The fitted forest, invisibly. Prints the summary from [print_forest()].
#' @export
print.jf_forest <- function(x, ...) {
  print_forest(x)
  invisible(x)
}

#' @rdname print.jf_forest
#' @export
print.jf_multistate_forest <- print.jf_forest

#' Print a fitted JumpForests tree
#'
#' @param x A fitted tree returned by [jftree()].
#' @param full If `TRUE`, also print the full tree structure.
#' @param ... Additional arguments, currently unused.
#' @return The fitted tree, invisibly. Prints the summary from [print_tree()].
#' @export
print.jf_tree <- function(x, full = FALSE, ...) {
  print_tree(x, full = full)
  invisible(x)
}

#' @rdname print.jf_tree
#' @export
print.jf_multistate_tree <- print.jf_tree

#' Predict from a fitted JumpForests forest
#'
#' @param object A fitted forest returned by [jfforest()].
#' @param newdata Optional data frame for prediction. If omitted or `NULL`,
#'   return ordinary training-data predictions using all trees. Feature names,
#'   types, and categorical levels must meet the `new_data` requirements in
#'   [jfforest.predict()]; responses are not required.
#' @param ... Arguments passed to [jfforest.predict()], including
#'   `compute_initial` and `compute_censoring`. The existing `new_data`
#'   spelling is also accepted when `newdata` is omitted.
#' @inherit jfforest.predict return
#' @md
#' @export
#' @importFrom stats predict
predict.jf_forest <- function(object, newdata = NULL, ...) {
  if (missing(newdata)) {
    return(jfforest.predict(object, ...))
  }
  jfforest.predict(object, new_data = newdata, ...)
}

#' @rdname predict.jf_forest
#' @export
predict.jf_multistate_forest <- predict.jf_forest

#' Predict from a fitted JumpForests tree
#'
#' @param object A fitted tree returned by [jftree()].
#' @param newdata Optional data frame for prediction. If omitted or `NULL`,
#'   return training-data predictions. Feature names, types, and categorical
#'   levels must meet the `new_data` requirements in [jftree.predict()];
#'   responses are not required.
#' @param ... Arguments passed to [jftree.predict()], including
#'   `compute_initial` and `compute_censoring`. The existing `new_data`
#'   spelling is also accepted when `newdata` is omitted.
#' @inherit jftree.predict return
#' @md
#' @export
predict.jf_tree <- function(object, newdata = NULL, ...) {
  if (missing(newdata)) {
    return(jftree.predict(object, ...))
  }
  jftree.predict(object, new_data = newdata, ...)
}

#' @rdname predict.jf_tree
#' @export
predict.jf_multistate_tree <- predict.jf_tree

as_jf_vimp <- function(values) {
  structure(list(vimp = values), class = c("jf_vimp", "list"))
}

#' Print forest variable importance
#'
#' @param x A VIMP result returned by [jfforest.vimp()].
#' @param n Maximum number of feature values to display. Defaults to 20.
#'   Use `Inf` to display all computed values.
#' @param ... Additional arguments passed to [print.data.frame()].
#' @return The VIMP result, invisibly. Prints a table of importance values
#'   and instructions for accessing them.
#' @export
print.jf_vimp <- function(x, n = 20L, ...) {
  if (!is.numeric(n) || is.complex(n) || length(n) != 1L || is.na(n) ||
      n < 0 || (!is.infinite(n) && n != floor(n))) {
    stop("`n` must be a non-negative whole number or Inf.", call. = FALSE)
  }
  values <- x$vimp
  num_features <- length(values)
  num_displayed <- min(n, num_features)
  displayed <- seq_len(num_displayed)
  cat("Forest variable importance\n")
  cat("  Number of features:", num_features, "\n")
  if (num_displayed > 0L) {
    table <- data.frame(
      Feature = names(values)[displayed],
      VIMP = vapply(values[displayed], as.numeric, numeric(1)),
      row.names = NULL
    )
    print(table, row.names = FALSE, ...)
  }
  if (num_displayed < num_features) {
    cat("  Showing", num_displayed, "of", num_features,
        "values. Use print(result, n = Inf) to display all computed values.\n")
  }
  cat(paste0(
    "  Output: A list containing the computed variable importance values. ",
    "To access all values, use $vimp; for feature x, use $vimp[[\"x\"]] ",
    "or $vimp$x. Use unlist(result$vimp) to obtain a named numeric vector.\n"
  ))
  invisible(x)
}

# for tests: the observation-probability curve of the sample `indices` (one-based, repeats allowed) on the censoring
# grid of a model fitted to `jump_data`
test_observation_probability_curve <- function(jump_data, feature_data, indices, num_event_times = 0) {
  jump <- validate_jump_data(jump_data, nrow(feature_data), "test_observation_probability_curve")
  processed_data <- preprocess_data(feature_data)
  testObservationProbabilityCurve(jump$data, jump$max_response_length, jump$num_states, processed_data$data,
                                  seq_len(ncol(feature_data)) - 1, processed_data$categorical,
                                  processed_data$unique_values, as.integer(indices), num_event_times)
}
