#include "JumpForests.h"

namespace {

vector<double> eventTimesAtIDs(const vector<double>& event_times, const vector<size_t>& ids) {
  vector<double> selected_event_times;
  selected_event_times.reserve(ids.size());
  for (size_t id : ids) {
    selected_event_times.push_back(event_times[id]);
  }
  return selected_event_times;
}

List scoresByTime(const vector<double>& scores, size_t num_event_times) {
  if (num_event_times == 0) {
    return List(0);
  }
  if (scores.size() % num_event_times != 0) {
    throw runtime_error("The score vector cannot be divided across the event times");
  }

  size_t scores_per_time = scores.size() / num_event_times;
  List result(num_event_times);
  for (size_t t = 0; t < num_event_times; ++t) {
    auto first = scores.begin() + t * scores_per_time;
    result[t] = NumericVector(first, first + scores_per_time);
  }
  return result;
}

struct MultistateScoreWeights {
  vector<double> brier;
  vector<double> kl;
  vector<double> spherical;
};

MultistateScoreWeights multistateScoreWeights(const NumericVector& state_weights, size_t num_states) {
  if (state_weights.size() == 0) {
    /*
      Brier averages its contributions over every state, whereas categorical KL contributes only for the observed state.
      Keeping separate defaults makes a two-state multi-state model agree with the corresponding survival model for both.
      The weights for Spherical error are the same as for the Brier score
    */
    return {
      vector<double>(num_states, 1 / static_cast<double>(num_states)),
      vector<double>(num_states, 1.0),
      vector<double>(num_states, 1 / static_cast<double>(num_states))
    };
  }
  if (static_cast<size_t>(state_weights.size()) != num_states) {
    throw runtime_error("The length of state_weights must be equal to the number of states");
  }

  vector<double> state_weights_cpp = as<vector<double>>(state_weights);
  for (double weight : state_weights_cpp) {
    if (!R_finite(weight) || weight < 0) {
      throw runtime_error("state_weights must contain finite non-negative values");
    }
  }
  // explicitly supplied state weights retain their previous meaning for all scores
  return {state_weights_cpp, state_weights_cpp, state_weights_cpp};
}

struct FlemingHarringtonWeights {
  shared_ptr<const vector<double>> a;
  shared_ptr<const vector<double>> b;
};

vector<double> validateFlemingHarringtonExponents(const NumericVector& values, size_t num_states,
                                                  const string& argument_name) {
  if (values.size() == 0) {
    return vector<double>(num_states, 1.0);
  }
  if (static_cast<size_t>(values.size()) != num_states) {
    throw runtime_error(
      argument_name + " must have length " + to_string(num_states) +
      " (one exponent per state); got " + to_string(values.size()));
  }

  vector<double> result = as<vector<double>>(values);
  for (size_t i = 0; i < result.size(); ++i) {
    if (!R_finite(result[i]) || result[i] < 0) {
      throw runtime_error(
        argument_name + "[" + to_string(i + 1) + "] must be finite and non-negative");
    }
  }
  return result;
}

FlemingHarringtonWeights flemingHarringtonWeights(
    const string& splitrule, const NumericVector& weights_a, const NumericVector& weights_b,
    size_t num_states) {
  if (splitrule != "flemingharrington") {
    if (weights_a.size() != 0 || weights_b.size() != 0) {
      throw runtime_error(
        "fh_weights_a and fh_weights_b may only be supplied when "
        "splitrule = \"flemingharrington\"");
    }
    return {};
  }

  return {
    make_shared<const vector<double>>(
      validateFlemingHarringtonExponents(weights_a, num_states, "fh_weights_a")),
    make_shared<const vector<double>>(
      validateFlemingHarringtonExponents(weights_b, num_states, "fh_weights_b"))
  };
}

void saveFlemingHarringtonMetadata(List& result, const FlemingHarringtonWeights& weights) {
  if (weights.a == nullptr || weights.b == nullptr) {
    return;
  }

  result["fh.weights.a"] = wrap(*weights.a);
  result["fh.weights.b"] = wrap(*weights.b);
}

/*
  validates a user-supplied (known) initial distribution, which replaces the leaf estimator in every leaf. An empty
  vector means that no distribution is supplied and the initial distribution is estimated from the data
*/
shared_ptr<const vector<double>> suppliedInitialDistribution(const NumericVector& values, size_t num_states) {
  if (values.size() == 0) {
    return nullptr;
  }
  if (static_cast<size_t>(values.size()) != num_states) {
    throw runtime_error(
      "initial_distribution must have length " + to_string(num_states) +
      " (one probability per state); got " + to_string(values.size()));
  }
  vector<double> result = as<vector<double>>(values);
  double total = 0;
  for (double probability : result) {
    if (!R_finite(probability) || probability < 0 || probability > 1) {
      throw runtime_error("initial_distribution must contain finite probabilities between zero and one");
    }
    total += probability;
  }
  if (abs(total - 1.0) > sqrt(numeric_limits<double>::epsilon())) {
    throw runtime_error("The probabilities in initial_distribution must sum to one");
  }
  return make_shared<const vector<double>>(std::move(result));
}

// counts the leaves by the source of their initial distribution (see InitialDistributionSource)
void countInitialSources(const vector<uint8_t>& sources, vector<size_t>& counts) {
  for (uint8_t source : sources) {
    if (source != static_cast<uint8_t>(InitialDistributionSource::InternalNode) && source < counts.size()) {
      ++counts[source];
    }
  }
}

IntegerVector initialSourceSummary(const vector<size_t>& counts) {
  IntegerVector summary = IntegerVector::create(
    Named("estimated") = static_cast<int>(counts[static_cast<size_t>(InitialDistributionSource::Estimated)]),
    Named("ancestor") = static_cast<int>(counts[static_cast<size_t>(InitialDistributionSource::Ancestor)]),
    Named("supplied") = static_cast<int>(counts[static_cast<size_t>(InitialDistributionSource::Supplied)]),
    Named("unavailable") = static_cast<int>(counts[static_cast<size_t>(InitialDistributionSource::Unavailable)])
  );
  return summary;
}

/*
  saves how the trajectories enter and where the initial distributions come from. The initial distribution can be
  estimated if and only if some trajectory enters at time zero, unless a known distribution is supplied
*/
void saveEntryMetadata(List& result, const Data& data, const shared_ptr<const vector<double>>& supplied_initial_distribution,
                       const vector<size_t>& initial_source_counts) {
  result["left.truncation"] = data.isLeftTruncated();
  result["num.zero.entries"] = static_cast<double>(data.getNumberOfZeroEntries());
  result["init.available"] = supplied_initial_distribution != nullptr || data.getNumberOfZeroEntries() > 0;
  if (supplied_initial_distribution != nullptr) {
    result["initial.distribution"] = wrap(*supplied_initial_distribution);
  } else {
    result["initial.distribution"] = R_NilValue;
  }
  result["init.leaf.sources"] = initialSourceSummary(initial_source_counts);
}

/*
  The multi-state errors (and VIMP) weight every observation by the inverse of its estimated probability of being
  observed. With left truncation, the probability of being under observation, P(L <= t < R | x), is estimated through
  the product-limit estimator of the absorption time, which starts at time zero and therefore needs training
  trajectories entering at time zero (without truncation every trajectory does)
*/
bool observationProbabilitiesEstimable(const Data& data) {
  return !data.isLeftTruncated() || data.getNumberOfZeroEntries() > 0;
}

void ensureObservationProbabilitiesEstimable(const Data& data, const string& what) {
  if (!observationProbabilitiesEstimable(data)) {
    throw runtime_error(what + " for left-truncated data need training trajectories entering at time zero, since the "
                        "probability of being under observation cannot be estimated otherwise");
  }
}

/*
  whether a tree's leaves have observation-probability curves. They all have one, or none of them has: with left
  truncation, a tree whose estimation sample (the holdout sample of an honest tree) has no entry at time zero has none
*/
bool observationCurvesAvailable(const MultistateTree& tree) {
  return tree.observationCurvesAvailable();
}

bool observationCurvesAvailable(const MultistateForest& forest) {
  for (const unique_ptr<Tree>& tree : forest.getTrees()) {
    if (observationCurvesAvailable(*static_cast<const MultistateTree*>(tree.get()))) {
      return true;
    }
  }
  return false;
}

/*
  component aggregation: the leaf curves used by the tree-by-tree variable importance (and the diagnostics) exist only
  while they are needed. An instance releases them, and the importance caches, when it goes out of scope (nothing for
  estimator aggregation and the other forest types)
*/
class ComponentLeafEstimatorRelease {
public:
  explicit ComponentLeafEstimatorRelease(const List& JFForest) {
    const string type = as<string>(JFForest["tree.type"]);
    if (type == "Survival") {
      survival_forest = ((XPtr<SurvivalForest>) JFForest["Forest"]).get();
    } else if (type == "Multi-state") {
      multistate_forest = ((XPtr<MultistateForest>) JFForest["Forest"]).get();
    }
  }
  ~ComponentLeafEstimatorRelease() {
    if (survival_forest != nullptr) {
      survival_forest->releaseLeafEstimators();
    }
    if (multistate_forest != nullptr) {
      multistate_forest->releaseLeafEstimators();
    }
  }
  ComponentLeafEstimatorRelease(const ComponentLeafEstimatorRelease&) = delete;
  ComponentLeafEstimatorRelease& operator=(const ComponentLeafEstimatorRelease&) = delete;
private:
  SurvivalForest* survival_forest = nullptr;
  MultistateForest* multistate_forest = nullptr;
};

// the aggregation stored in the list of a fitted survival or multi-state forest
string forestAggregation(bool component_aggregation) {
  return component_aggregation ? "component" : "estimator";
}

void ensureObservationCurvesAvailable(bool available, const string& what) {
  if (!available) {
    throw runtime_error(what + " are unavailable: no estimation sample of the tree(s) contains a trajectory entering at "
                        "time zero, so the probability of being under observation cannot be estimated");
  }
}

/*
  The survival Brier and Kullback-Leibler scores weight every observation by the inverse of its estimated probability
  of being observed. With left truncation (Surv(entry, time, status)), the probability of being under observation,
  P(L <= t < R | x), is estimated through the product-limit estimator of the survival time, which starts at time zero
  and therefore needs observations entering at time zero in the estimation sample of a tree (without truncation every
  observation does). The C-index needs no weights and is always available
*/
bool survivalScoresAvailable(const Data& data, const SurvivalTree& tree) {
  return !data.isLeftTruncated() || (data.getNumberOfZeroEntries() > 0 && tree.censoringCurvesAvailable());
}

bool survivalScoresAvailable(const Data& data, const SurvivalForest& forest) {
  if (!data.isLeftTruncated()) {
    return true;
  }
  if (data.getNumberOfZeroEntries() == 0) {
    return false;
  }
  for (const unique_ptr<Tree>& tree : forest.getTrees()) {
    if (static_cast<const SurvivalTree*>(tree.get())->censoringCurvesAvailable()) {
      return true;
    }
  }
  return false;
}

void saveUnavailableSurvivalScores(List& model) {
  model["bs"] = R_NilValue;
  model["kl"] = R_NilValue;
  model["ibs"] = NA_REAL;
  model["ibs.normalised"] = NA_REAL;
  model["ikl"] = NA_REAL;
  model["ikl.normalised"] = NA_REAL;
}

void ensureSurvivalScoresAvailable(bool available, const string& what) {
  if (!available) {
    throw runtime_error(what + " are unavailable: no estimation sample of the tree(s) contains an observation entering "
                        "at time zero, so the probability of being under observation of left-truncated data cannot be "
                        "estimated");
  }
}

// the occupation probabilities used by the errors need an initial distribution for every observation
void ensureFiniteOccupationProbabilities(const vector<double>& occupation_probabilities) {
  for (double probability : occupation_probabilities) {
    if (std::isnan(probability)) {
      throw runtime_error("Prediction errors need an initial distribution for every observation, but some predictions have "
                          "none (no trajectory entering at time zero in the corresponding leaves or their ancestors). "
                          "Supply initial_distribution when fitting");
    }
  }
}

// the Brier, Kullback-Leibler and spherical scores of multi-state predictions at each time and state, and integrated
struct MultistateScores {
  vector<double> brier;
  vector<double> kl;
  vector<double> spherical;
  pair<double, double> ibs;
  pair<double, double> ikl;
  pair<double, double> ispherical;
};

/*
  scores the observations of data, whose positions on the grids of the fitted model are given. error_predictions holds
  their occupation probabilities and observation-probability curves on the full censoring grid (see
  computeErrorPredictions), so H(T-) can fall on a pure censoring or entry time absent from the event grid; with
  compressed, the curves are in the compressed form of a component-aggregated forest. The same computation serves the
  training (OOB) errors and the errors on new data of trees and forests
*/
MultistateScores scoreMultistate(const Data& data, const MultistatePositions& positions,
                                 const vector<vector<double>>& error_predictions, const MultistateScoreWeights& weights,
                                 bool compressed = false) {
  const vector<double>& unique_event_times = positions.grid->event_times;

  // the inverse probability of observation weights and whether each observation is observed in each state at each time
  vector<double> IPCW_weights = compressed ? computeIPCWMultistateCompressed(data, positions, error_predictions[1]) :
    computeIPCWMultistate(data, positions, error_predictions[1]);
  vector<bool> states_ind = computeStateIndicatorsMultistate(data, positions);

  MultistateScores scores;
  scores.brier = computeBrierScoreCppMultistate(states_ind, IPCW_weights, unique_event_times, error_predictions[0], weights.brier);
  scores.ibs = computeIntegratedScore(scores.brier, unique_event_times, true);
  scores.kl = computeKLScoreCppMultistate(states_ind, IPCW_weights, unique_event_times, error_predictions[0], weights.kl);
  scores.ikl = computeIntegratedScore(scores.kl, unique_event_times, true);
  scores.spherical = computeSphericalScoreCppMultistate(states_ind, IPCW_weights, unique_event_times, error_predictions[0],
                                                        weights.spherical);
  scores.ispherical = computeIntegratedScore(scores.spherical, unique_event_times, true);
  return scores;
}

// saves the training (OOB) scores in the list of a fitted tree or forest
void saveMultistateScores(List& model, const MultistateScores& scores, size_t num_event_times) {
  model["bs"] = scoresByTime(scores.brier, num_event_times);
  model["kl"] = scoresByTime(scores.kl, num_event_times);
  model["spherical"] = scoresByTime(scores.spherical, num_event_times);
  model["ibs"] = scores.ibs.first;
  model["ibs.normalised"] = scores.ibs.second;
  model["ikl"] = scores.ikl.first;
  model["ikl.normalised"] = scores.ikl.second;
  model["is"] = scores.ispherical.first;
  model["is.normalised"] = scores.ispherical.second;
}

// marks the training (OOB) errors of a fitted tree or forest as unavailable
void saveUnavailableMultistateScores(List& model) {
  model["ibs"] = NA_REAL;
  model["ibs.normalised"] = NA_REAL;
  model["ikl"] = NA_REAL;
  model["ikl.normalised"] = NA_REAL;
  model["is"] = NA_REAL;
  model["is.normalised"] = NA_REAL;
}

/*
  a survival or multi-state tree fitted with save_predictions = FALSE: its training predictions, censoring curves and
  training errors exist only once requested (see JFCppTreePredictTraining and JFCppTreeErrorTraining)
*/
void saveDeferredTreeFields(List& tree) {
  string type = as<string>(tree["tree.type"]);
  vector<string> fields = {"predictions", "censoring", "censoring.full", "censoring.times", "bs", "kl", "ibs",
                           "ibs.normalised", "ikl", "ikl.normalised"};
  if (type == "Survival") {
    fields.insert(fields.end(), {"predictions.km", "outcomes", "C.error"});
  } else {
    fields.insert(fields.end(), {"init", "spherical", "is", "is.normalised"});
  }
  for (const string& field : fields) {
    tree[field] = R_NilValue;
  }
}

// the integrated errors returned to R
List multistateErrorList(const MultistateScores& scores) {
  return List::create(
    Named("IBS.error") = scores.ibs.first,
    Named("normalised.IBS.error") = scores.ibs.second,
    Named("IKL.error") = scores.ikl.first,
    Named("normalised.IKL.error") = scores.ikl.second,
    Named("IS.error") = scores.ispherical.first,
    Named("normalised.IS.error") = scores.ispherical.second
  );
}

double regressionSplitRuleParameter(RegressionSplitRule splitrule,
                                    const NumericVector& splitrule_par) {
  if (!regressionSplitRuleUsesParameter(splitrule)) {
    if (splitrule_par.size() != 0) {
      throw runtime_error(
        "splitrule_par may only be supplied for negativebinomial, tweedie or huber");
    }
    return numeric_limits<double>::quiet_NaN();
  }
  if (splitrule == RegressionSplitRule::NegativeBinomial &&
      splitrule_par.size() == 0) {
    return 1.0;
  }
  if (splitrule_par.size() != 1) {
    throw runtime_error(
      "splitrule_par must contain exactly one value for a parameterised regression splitrule");
  }

  double value = splitrule_par[0];
  if (!R_finite(value)) {
    throw runtime_error("splitrule_par must be finite");
  }
  if (splitrule == RegressionSplitRule::NegativeBinomial && value <= 0) {
    throw runtime_error(
      "splitrule_par must be strictly positive (negative-binomial size k > 0)");
  }
  if (splitrule == RegressionSplitRule::Huber && value <= 0) {
    throw runtime_error(
      "splitrule_par must be strictly positive (Huber delta > 0)");
  }
  if (splitrule == RegressionSplitRule::Tweedie && value > 0 && value < 1) {
    throw runtime_error(
      "splitrule_par must satisfy xi <= 0 or xi >= 1 for the tweedie splitrule");
  }
  return value;
}

}

/*

The functions below are master functions that wrap the fitted objects the user writes in R to C++. JFCppTree is for fitting
an individual decision tree, while JFCppForest is for fitting a whole forest (the standard application)

tree_type:
1: Regression
2: Classification
3: Survival
4: Multi-state

*/

// growing decision trees
//--------------------------------------------------------------------------------------

// [[Rcpp::export]]
List JFCppTree(unsigned int tree_type, DataFrame df, unsigned int mtry, unsigned int min_node_size, double max_depth, unsigned int nsplits, CharacterVector splitrule,
               bool honest, NumericVector response_indices, NumericVector feature_indices, LogicalVector categorical, NumericVector unique, 
               unsigned int seed, size_t num_event_times = 0, NumericVector splitrule_par = NumericVector(),
               bool save_predictions = true) {
  
  // convert the input to C++ vectors
  vector<size_t> response_indices_cpp = as<vector<size_t>>(response_indices);
  vector<size_t> feature_indices_cpp = as<vector<size_t>>(feature_indices);
  vector<bool> categorical_cpp = as<vector<bool>>(categorical);
  vector<size_t> unique_cpp = as<vector<size_t>>(unique);
  string splitrule_cpp = as<string>(splitrule);

  if (tree_type != 1 && splitrule_par.size() != 0) {
    throw runtime_error(
      "splitrule_par is only valid for negativebinomial, tweedie or huber regression models");
  }

  // make the data into a C++ format and save it via a shared pointer
  shared_ptr<Data> data = make_shared<Data>(df, response_indices_cpp, feature_indices_cpp, categorical_cpp, unique_cpp);

  // use all indices since we grow a single tree
  vector<size_t> subset_indices_cpp;
  for (size_t i = 0; i < data->getNumberOfObs(); ++i) {
    subset_indices_cpp.push_back(i);
  }

  // we save a list with all information about the tree
  List result = List::create(
    Named("num.obs") = data->getNumberOfObs(),
    Named("num.features") = data->getNumberOfFeatures(),
    Named("feature.names") = data->getFeatureNames(), 
    Named("response.names") = data->getResponseNames(),
    Named("splitrule") = splitrule,
    Named("mtry") = mtry,
    Named("min.node.size") = min_node_size,
    Named("max.depth") = max_depth,
    Named("nsplits") = nsplits,
    Named("honest") = honest
  );
  
  // the tree is a regression tree
  if (tree_type == 1) {
    if (min_node_size == 0) {
      throw runtime_error("The minimal node size must be at least one");
    }
    const vector<bool>& categorical_features = data->getCategorical();
    vector<size_t> unique_feature_values = data->getUniqueValues();
    for (size_t i = 0; i < categorical_features.size(); ++i) {
      if (categorical_features[i] && unique_feature_values[i] > 63) {
        throw runtime_error("Categorical features with more than 63 values are not supported");
      }
    }

    RegressionSplitRule splitrule_id = regressionSplitRuleFromString(splitrule_cpp);
    double splitrule_par_cpp =
      regressionSplitRuleParameter(splitrule_id, splitrule_par);
    validateRegressionResponse(data->get_y(), splitrule_id, splitrule_par_cpp);
    if (regressionSplitRuleUsesParameter(splitrule_id)) {
      result["splitrule.par"] = splitrule_par_cpp;
    }

    RegressionTree* tree;
    if (!honest) {
      tree = new RegressionTree(subset_indices_cpp);
    } else {
      mt19937 rng(seed + 1);
      pair<vector<size_t>, vector<size_t>> partition = partitionHonesty(subset_indices_cpp, rng);
      tree = new RegressionTree(partition.first, partition.second);
      tree->setRNG(rng);
    }
    tree->initialise(data, mtry, min_node_size, max_depth, nsplits, splitrule_cpp, honest, seed, splitrule_par_cpp);
    tree->grow();

    XPtr<RegressionTree> regression_tree(tree, true);   // cast the regression tree as an R pointer
    result["tree.type"] = "Regression";
    result["Tree"] = regression_tree;                   // add the tree (as a pointer, only to be used for prediction in C++)
    JFCppTreePredict(result);                           // compute and save predictions on the data
    vector<double> response = as<vector<double>>(df[response_indices_cpp[0]]);
    JFCppTreeErrorRegression(result, response);         // compute and save error estimate

    // save information about the tree itself
    result["num.nodes"] = tree->getNumberOfNodes();
    result["num.terminal.nodes"] = tree->getNumberOfTerminalNodes();
    result["tree.depth"] = tree->getTreeDepth();
  }

  // the tree is a classification tree
  if (tree_type == 2) {
    if (min_node_size == 0) {
      throw runtime_error("The minimal node size must be at least one");
    }
    const vector<bool>& categorical_features = data->getCategorical();
    vector<size_t> unique_feature_values = data->getUniqueValues();
    for (size_t i = 0; i < categorical_features.size(); ++i) {
      if (categorical_features[i] && unique_feature_values[i] > 63) {
        throw runtime_error("Categorical features with more than 63 values are not supported");
      }
    }

    // check validity of splitrule argument
    vector<string> valid_splitrules = {"gini", "entropy", "misc", "twoing", "hellinger"};
    if (find(valid_splitrules.begin(), valid_splitrules.end(), splitrule_cpp) == valid_splitrules.end()) {
      throw runtime_error("Invalid splitrule, please choose between gini, entropy, misc, twoing or hellinger");
    }

    ClassificationTree* tree;
    if (!honest) {
      tree = new ClassificationTree(std::move(subset_indices_cpp));
    } else {
      mt19937 rng(seed + 1);
      pair<vector<size_t>, vector<size_t>> partition = partitionHonesty(subset_indices_cpp, rng);
      tree = new ClassificationTree(std::move(partition.first), std::move(partition.second));
      tree->setRNG(rng);
    }
    tree->initialise(data, mtry, min_node_size, max_depth, nsplits, splitrule_cpp, honest, seed);
    tree->grow();

    XPtr<ClassificationTree> classification_tree(tree, true);   // cast the classification tree as an R pointer
    result["tree.type"] = "Classification";
    result["num.classes"] = data->getNumClasses();
    result["Tree"] = classification_tree;                       // add the tree (as a pointer, only to be used for prediction in C++)
    JFCppTreePredict(result);                                   // compute and save predictions on the data
    vector<double> response = as<vector<double>>(df[response_indices_cpp[0]]);
    JFCppTreeErrorClassification(result, response);             // compute and save error estimate

    // save information about the tree itself
    result["num.nodes"] = tree->getNumberOfNodes();
    result["num.terminal.nodes"] = tree->getNumberOfTerminalNodes();
    result["tree.depth"] = tree->getTreeDepth();
  }

  // the tree is a survival tree
  if (tree_type == 3) {
    if (min_node_size == 0) {
      throw runtime_error("The minimal node size must be at least one");
    }
    const vector<bool>& categorical_features = data->getCategorical();
    vector<size_t> unique_feature_values = data->getUniqueValues();
    for (size_t i = 0; i < categorical_features.size(); ++i) {
      if (categorical_features[i] && unique_feature_values[i] > 63) {
        throw runtime_error("Categorical features with more than 63 values are not supported");
      }
    }

    // determine the unique sorted response times
    vector<double> times = as<vector<double>>(df[response_indices_cpp[0]]);
    vector<double> ind = as<vector<double>>(df[response_indices_cpp[1]]);
    vector<double> unique_event_times = uniqueValues(times);
    // the censoring grid also contains time zero and the entry times of left-truncated data
    vector<double> censoring_times = survivalCensoringTimes(*data);

    // if the user has specified a number of event times, thin the vector of unique event times
    if (num_event_times > 0) {
      unique_event_times = thinUniqueEventTimes(unique_event_times, num_event_times);
    }

    vector<size_t> response_event_time_ids = computeResponseEventTimeIDs(unique_event_times, times);
    vector<size_t> true_event_time_ids = computeTrueEventTimeIDs(unique_event_times, response_event_time_ids, ind);
    vector<double> true_unique_event_times = eventTimesAtIDs(unique_event_times, true_event_time_ids);
    vector<size_t> true_response_event_time_ids = computeResponseEventTimeIDs(true_unique_event_times, times);

    // create and grow the survival tree
    shared_ptr<vector<double>> unique_event_times_ptr = make_shared<vector<double>>(unique_event_times);
    shared_ptr<vector<size_t>> response_event_time_ids_ptr = make_shared<vector<size_t>>(response_event_time_ids);
    shared_ptr<vector<size_t>> true_event_time_ids_ptr = make_shared<vector<size_t>>(true_event_time_ids);
    shared_ptr<vector<double>> censoring_times_ptr = make_shared<vector<double>>(censoring_times);

    // check validity of splitrule argument
    vector<string> valid_splitrules = {"logrank", "conserve", "approxlogrank"};
    if (find(valid_splitrules.begin(), valid_splitrules.end(), splitrule_cpp) == valid_splitrules.end()) {
      throw runtime_error("Invalid splitrule, please choose between logrank, conserve or approxlogrank");
    }

    SurvivalTree* tree;
    if (!honest) {
      tree = new SurvivalTree(unique_event_times_ptr, response_event_time_ids_ptr, true_event_time_ids_ptr,
        std::move(subset_indices_cpp), save_predictions, {}, censoring_times_ptr);
    } else {
      mt19937 rng(seed + 1);
      pair<vector<size_t>, vector<size_t>> partition = partitionHonesty(subset_indices_cpp, rng);
      tree = new SurvivalTree(unique_event_times_ptr, response_event_time_ids_ptr, true_event_time_ids_ptr,
        std::move(partition.first), save_predictions, std::move(partition.second), censoring_times_ptr);
      tree->setRNG(rng);
    }
    
    tree->initialise(data, mtry, min_node_size, max_depth, nsplits, splitrule_cpp, honest, seed);
    tree->grow();
    
    // specific to survival
    NumericVector unique_event_times_R(true_unique_event_times.begin(), true_unique_event_times.end());
    XPtr<SurvivalTree> survival_tree(tree, true);   // cast the survival tree as an R pointer
    result["num.deaths"] = vector_sum(ind);
    result["tree.type"] = "Survival";
    result["unique.event.times"] = unique_event_times_R;
    result["left.truncation"] = data->isLeftTruncated();
    result["num.zero.entries"] = static_cast<double>(data->getNumberOfZeroEntries());
    result["Tree"] = survival_tree;                 // add the tree (as a pointer, only to be used for prediction in C++)
    if (save_predictions) {
      JFCppTreePredict(result);                     // compute and save predictions on the data
      // compute and save error estimate (the scores are unavailable for left-truncated data without entries at time zero)
      JFCppTreeErrorSurvival(result, times, ind, true_unique_event_times, true_response_event_time_ids,
                             survivalEntryTimes(*data), survivalScoresAvailable(*data, *tree));
    } else {
      // training predictions, censoring curves and errors are computed on request (see JFCppTreePredictTraining)
      saveDeferredTreeFields(result);
    }

    // save information about the tree itself
    result["num.nodes"] = tree->getNumberOfNodes();
    result["num.terminal.nodes"] = tree->getNumberOfTerminalNodes();
    result["tree.depth"] = tree->getTreeDepth();
  }
  return result;
}

// [[Rcpp::export]]
List JFCppTreeMultistate(List jump_data, uint8_t max_response_length, uint8_t num_states, DataFrame df_features, unsigned int mtry, unsigned int min_node_size, double max_depth,
                 unsigned int nsplits, CharacterVector splitrule, bool honest, NumericVector feature_indices, LogicalVector categorical, NumericVector unique,
                 unsigned int seed, NumericVector state_weights, size_t num_event_times, NumericVector fh_weights_a, NumericVector fh_weights_b,
                 NumericVector initial_distribution, bool save_predictions) {

  // convert the input to C++ vectors
  vector<size_t> feature_indices_cpp = as<vector<size_t>>(feature_indices);
  vector<bool> categorical_cpp = as<vector<bool>>(categorical);
  vector<size_t> unique_cpp = as<vector<size_t>>(unique);
  string splitrule_cpp = as<string>(splitrule);

  // make the data into a C++ format and save it via a shared pointer
  shared_ptr<Data> data = make_shared<Data>(jump_data, max_response_length, num_states, df_features, feature_indices_cpp, categorical_cpp, unique_cpp);

  // use all indices since we grow a single tree
  vector<size_t> subset_indices_cpp;
  for (int i = 0; i < data->getNumberOfObs(); ++i) {
    subset_indices_cpp.push_back(i);
  }

  // we save a list with all information about the tree
  List result = List::create(
    Named("num.obs") = data->getNumberOfObs(),
    Named("num.features") = data->getNumberOfFeatures(),
    Named("feature.names") = data->getFeatureNames(), 
    Named("splitrule") = splitrule,
    Named("mtry") = mtry,
    Named("min.node.size") = min_node_size,
    Named("max.depth") = max_depth,
    Named("nsplits") = nsplits,
    Named("honest") = honest
  );

  // the time grids (thinned to num_event_times if positive) and the positions of the response paths on them
  auto grid = make_shared<const MultistateGrid>(*data, num_event_times);
  auto positions = make_shared<const MultistatePositions>(*data, grid);
  shared_ptr<const vector<double>> supplied_initial = suppliedInitialDistribution(initial_distribution, data->getNumberOfStates());

  // check validity of splitrule argument
  vector<string> valid_splitrules = {"logrank", "gehan", "taroneware", "conserve", "approxlogrank", "petoprentice", "flemingharrington"};
  if (find(valid_splitrules.begin(), valid_splitrules.end(), splitrule_cpp) == valid_splitrules.end()) {
    throw runtime_error("Invalid splitrule, please choose between logrank, gehan, taroneware, conserve, approxlogrank, petoprentice or flemingharrington");
  }

  FlemingHarringtonWeights fh_weights = flemingHarringtonWeights(
    splitrule_cpp, fh_weights_a, fh_weights_b, num_states);
  saveFlemingHarringtonMetadata(result, fh_weights);

  /*
    keep the tree owned by a smart pointer until it is handed to R, so a growing error (e.g. an invalid splitting rule
    configuration detected while preparing the data) does not leak it
  */
  unique_ptr<MultistateTree> tree;
  if (!honest) {
    tree = make_unique<MultistateTree>(
      positions, subset_indices_cpp, num_states, save_predictions, vector<size_t>(), nullptr, fh_weights.a, fh_weights.b,
      supplied_initial);
  } else {
    mt19937 rng(seed + 1);
    pair<vector<size_t>, vector<size_t>> partition = partitionHonesty(subset_indices_cpp, rng);
    tree = make_unique<MultistateTree>(
      positions, partition.first, num_states, save_predictions, partition.second, nullptr, fh_weights.a, fh_weights.b,
      supplied_initial);
    tree->setRNG(rng);
  }

  tree->initialise(data, mtry, min_node_size, max_depth, nsplits, splitrule_cpp, honest, seed);
  tree->grow();

  // summarise where the leaf initial distributions come from
  vector<size_t> initial_source_counts(5, 0);
  countInitialSources(tree->getInitSources(), initial_source_counts);
  saveEntryMetadata(result, *data, supplied_initial, initial_source_counts);

  // specific to multi-states
  NumericVector unique_event_times_R(grid->event_times.begin(), grid->event_times.end());
  MultistateTree* tree_raw = tree.get();
  XPtr<MultistateTree> multistate_tree(tree.release(), true);   // cast the multi-state tree as an R pointer
  result["tree.type"] = "Multi-state";
  result["unique.event.times"] = unique_event_times_R;
  result["Tree"] = multistate_tree;               // add the tree (as a pointer, only to be used for prediction in C++)

  MultistateScoreWeights score_weights = multistateScoreWeights(state_weights, num_states);

  if (save_predictions) {
    JFCppTreePredict(result);                     // compute and save predictions on the data

    // compute and save error estimate (unavailable for left-truncated data without entries at time zero)
    if (observationProbabilitiesEstimable(*data) && observationCurvesAvailable(*tree_raw)) {
      saveMultistateScores(result, scoreMultistate(*data, *positions, tree_raw->computeErrorPredictions(), score_weights),
                           grid->event_times.size());
    } else {
      saveUnavailableMultistateScores(result);
    }
  } else {
    // training predictions, censoring curves and errors are computed on request (see JFCppTreePredictTraining)
    saveDeferredTreeFields(result);
  }

  // save information about the tree itself
  result["num.nodes"] = tree_raw->getNumberOfNodes();
  result["num.terminal.nodes"] = tree_raw->getNumberOfTerminalNodes();
  result["tree.depth"] = tree_raw->getTreeDepth();
  return result;
}

/*

The following functions are for prediction with a single tree. For single trees, predictions for the data used to fit
are always computed and saved in the list (see the JFCppTree function above)

*/

// predicting with decision trees
//--------------------------------------------------------------------------------------

void JFCppTreePredict(List& JFTree) {
  string type = as<string>(JFTree["tree.type"]);
  size_t num_obs = as<size_t>(JFTree["num.obs"]);
  if (type == "Regression") {
    RegressionTree* tree = ((XPtr<RegressionTree>) JFTree["Tree"]).get();
    NumericVector predictions(num_obs);
    const vector<double>& means = tree->getMeans();
    const vector<size_t>& prediction_node_IDs = tree->getPredictionNodeIDs();

    // we saved the corresponding terminal node ID for every observation
    for (int i = 0; i < num_obs; ++i) {
      predictions[i] = means[prediction_node_IDs[i]];
    }
    JFTree["predictions"] = predictions;
  }
  if (type == "Classification") {
    ClassificationTree* tree = ((XPtr<ClassificationTree>) JFTree["Tree"]).get();
    size_t num_classes = as<size_t>(JFTree["num.classes"]);
    NumericVector predictions(num_obs);
    NumericMatrix predictions_prob(num_obs, num_classes);

    // fetch predictions, first vector is the predicted classes, second a flattened vector of class probabilities
    const pair<vector<double>, vector<double>>& predictions_cpp = tree->computePredictions();

    for (size_t i = 0; i < num_obs; ++i) {
      predictions[i] = predictions_cpp.first[i];
      size_t index = i * num_classes;
      for (size_t c = 0; c < num_classes; ++c) {
        predictions_prob(i, c) = predictions_cpp.second[index + c];
      }
    }

    JFTree["predictions"] = predictions;
    JFTree["predictions.prob"] = predictions_prob;
  }
  if (type == "Survival") {
    List training = treeTrainingPredictions(JFTree, false, true);
    NumericMatrix predictions = training["predictions"];
    JFTree["predictions"] = predictions;
    JFTree["predictions.km"] = KaplanMeier(predictions);
    JFTree["censoring"] = training["censoring"];
    JFTree["censoring.full"] = training["censoring.full"];
    JFTree["censoring.times"] = training["censoring.times"];
  }

  if (type == "Multi-state") {
    List training = treeTrainingPredictions(JFTree, true, true);
    JFTree["predictions"] = training["predictions"];
    JFTree["init"] = training["predictions.init"];
    JFTree["censoring"] = training["censoring"];
    JFTree["censoring.full"] = training["censoring.full"];
    JFTree["censoring.times"] = training["censoring.times"];
  }
}

/*
  Training predictions of a survival or multi-state tree from the leaf of every training observation, saved while
  growing. The predictions are always computed; the initial distributions (multi-state only) and the leaf censoring
  curves (the probabilities of being under observation for left-truncated data) only on request. The curves are first
  computed from the leaves' estimation samples if the tree was fitted with save_predictions = FALSE. Eager fitting uses
  this function as well, so both give identical results. The returned fields are those of JFCppTreePredictMultistate.
*/
List treeTrainingPredictions(const List& JFTree, bool compute_initial, bool compute_censoring) {
  string type = as<string>(JFTree["tree.type"]);
  size_t num_obs = as<size_t>(JFTree["num.obs"]);

  if (type == "Survival") {
    SurvivalTree* tree = ((XPtr<SurvivalTree>) JFTree["Tree"]).get();
    if (compute_censoring) {
      tree->computeCensoringKMLazy();
    }
    const vector<size_t>& true_event_time_ids = tree->getTrueEventTimeIDs();
    size_t num_unique_event_times = true_event_time_ids.size();
    size_t num_censoring_times = tree->getCensoringTimes().size();
    NumericMatrix predictions(num_obs, num_unique_event_times);
    NumericMatrix censoring(compute_censoring ? num_obs : 0, compute_censoring ? num_unique_event_times : 0);
    NumericMatrix censoring_full(compute_censoring ? num_obs : 0, compute_censoring ? num_censoring_times : 0);
    const vector<size_t>& leaf_ids = tree->getPredictionNodeIDs();
    const vector<vector<double>>& chf = tree->getCHF();
    const vector<vector<double>>& km_censoring = tree->getKMCensoring();
    const vector<vector<double>>& km_censoring_full = tree->getKMCensoringFull();

    // we saved the corresponding terminal node ID for every observation
    for (size_t i = 0; i < num_obs; ++i) {
      size_t leaf_id = leaf_ids[i];
      const vector<double>& pred = chf[leaf_id];
      for (size_t t = 0; t < num_unique_event_times; ++t) {
        predictions(i, t) = pred[true_event_time_ids[t]];
      }
      if (compute_censoring) {
        const vector<double>& cens = km_censoring[leaf_id];
        for (size_t t = 0; t < num_unique_event_times; ++t) {
          censoring(i, t) = cens[true_event_time_ids[t]];
        }
        copy(km_censoring_full[leaf_id].begin(), km_censoring_full[leaf_id].end(), censoring_full.row(i).begin());
      }
    }

    List result = List::create(Named("predictions") = predictions);
    if (compute_censoring) {
      result["censoring"] = censoring;
      result["censoring.full"] = censoring_full;
      result["censoring.times"] = tree->getCensoringTimes();
    }
    return result;
  }

  if (type == "Multi-state") {
    MultistateTree* tree = ((XPtr<MultistateTree>) JFTree["Tree"]).get();
    if (compute_censoring) {
      tree->computeCensoringKMLazy();
    }
    size_t num_states = tree->getData()->getNumberOfStates();
    size_t num_unique_event_times = tree->getNumberOfUniqueEventTimes();
    size_t num_censoring_times = tree->getCensoringTimes().size();
    const vector<size_t>& leaf_ids = tree->getPredictionNodeIDs();
    const vector<vector<double>>& na = tree->getNA();
    const vector<vector<double>>& init = tree->getInitDist();
    const vector<vector<double>>& cens = tree->getKMCensoring();
    const vector<vector<double>>& cens_full = tree->getKMCensoringFull();

    List predictions(num_obs);                                   // each prediction is a list of matrices
    List predictions_init(compute_initial ? num_obs : 0);        // optional outputs are not allocated unless requested
    // a matrix with the KM estimator for observation i along the i'th row
    NumericMatrix censoring(compute_censoring ? num_obs : 0, compute_censoring ? num_unique_event_times : 0);
    NumericMatrix censoring_full(compute_censoring ? num_obs : 0, compute_censoring ? num_censoring_times : 0);
    List prediction_cache(na.size());                            // R predictions are materialised once for each visited leaf
    List initial_cache(compute_initial ? init.size() : 0);

    // we saved the corresponding terminal node ID for every observation
    for (size_t i = 0; i < num_obs; ++i) {
      size_t leaf_id = leaf_ids[i];
      if (Rf_isNull(prediction_cache[leaf_id])) {
        List leaf_prediction(num_unique_event_times);
        const vector<double>& pred = na[leaf_id];
        for (size_t j = 0; j < num_unique_event_times; ++j) {
          auto start_it = pred.begin() + (j * num_states * num_states);
          NumericMatrix pred_time(num_states, num_states, start_it);
          leaf_prediction[j] = transpose(pred_time);
        }
        prediction_cache[leaf_id] = leaf_prediction;

        if (compute_initial) {
          const vector<double>& leaf_initial = init[leaf_id];
          initial_cache[leaf_id] = NumericVector(leaf_initial.begin(), leaf_initial.end());
        }
      }

      // observations in one leaf can safely share the same immutable R prediction until R's copy-on-write is triggered
      predictions[i] = prediction_cache[leaf_id];
      if (compute_initial) {
        predictions_init[i] = initial_cache[leaf_id];
      }

      // save censoring KM estimator
      if (compute_censoring) {
        copy(cens[leaf_id].begin(), cens[leaf_id].end(), censoring.row(i).begin());
        copy(cens_full[leaf_id].begin(), cens_full[leaf_id].end(), censoring_full.row(i).begin());
      }
    }

    List result = List::create(Named("predictions") = predictions);
    if (compute_initial) {
      result["predictions.init"] = predictions_init;
    }
    if (compute_censoring) {
      result["censoring"] = censoring;
      result["censoring.full"] = censoring_full;
      result["censoring.times"] = tree->getCensoringTimes();
    }
    return result;
  }
  throw runtime_error("Training predictions are only computed on request for survival and multi-state trees");
}

// training predictions of a tree fitted with save_predictions = FALSE (see treeTrainingPredictions)
// [[Rcpp::export]]
List JFCppTreePredictTraining(const List& JFTree, bool compute_initial, bool compute_censoring) {
  return treeTrainingPredictions(JFTree, compute_initial, compute_censoring);
}

// function to predict on a new dataset (Regression, Classification and Survival)

// [[Rcpp::export]]
NumericMatrix JFCppTreePredict(const List& JFTree, DataFrame df, NumericVector feature_indices, 
                               LogicalVector categorical, NumericVector unique) {
  // convert the input to C++ vectors
  vector<size_t> response_indices_cpp;  // need an empty vector for the response indices
  vector<size_t> feature_indices_cpp = as<vector<size_t>>(feature_indices);
  vector<bool> categorical_cpp = as<vector<bool>>(categorical);
  vector<size_t> unique_cpp = as<vector<size_t>>(unique);
  
  // convert the new data to a suitable Data object
  Data new_data = Data(df, response_indices_cpp, feature_indices_cpp, categorical_cpp, unique_cpp);
  size_t num_obs = new_data.getNumberOfObs();

  string type = as<string>(JFTree["tree.type"]);
  if (type == "Regression") {
    RegressionTree* tree = ((XPtr<RegressionTree>) JFTree["Tree"]).get();
    NumericMatrix predictions(num_obs, 1);
    for (size_t i = 0; i < num_obs; ++i) {
      predictions(i, 0) = tree->predictValue(new_data, i);
    }
    return predictions;
  }

  if (type == "Classification") {
    ClassificationTree* tree = ((XPtr<ClassificationTree>) JFTree["Tree"]).get();
    size_t num_classes = as<size_t>(JFTree["num.classes"]);
    NumericMatrix predictions(num_obs, num_classes + 1);
    
    // fetch predictions, first vector is the predicted classes, second a flattened vector of class probabilities
    const pair<vector<double>, vector<double>> predictions_cpp = tree->computePredictions(new_data);

    for (size_t i = 0; i < num_obs; ++i) {
      predictions(i, 0) = predictions_cpp.first[i];
      size_t index = i * num_classes;
      for (size_t c = 0; c < num_classes; ++c) {
        predictions(i, c + 1) = predictions_cpp.second[index + c];
      }
    }
    return predictions;
  }

  if (type == "Survival") {
    SurvivalTree* tree = ((XPtr<SurvivalTree>) JFTree["Tree"]).get();
    size_t num_all_event_times = tree->getEventTimes().size();
    const vector<size_t>& true_event_time_ids = tree->getTrueEventTimeIDs();
    size_t num_unique_event_times = true_event_time_ids.size();
    NumericMatrix predictions(num_obs, num_unique_event_times);

    const vector<double>& predictions_cpp = tree->computePredictions(new_data);
    for (size_t i = 0; i < num_obs; ++i) {
      for (size_t t = 0; t < num_unique_event_times; ++t) {
        predictions(i, t) = predictions_cpp[i * num_all_event_times + true_event_time_ids[t]];
      }
    }
    return predictions;
  }
  throw runtime_error("Type of tree not recognised");
}

// function to compute predictions and the predicted KM estimators for the censoring for survival trees

// [[Rcpp::export]]
List JFCppTreePredictCensoring(const List& JFTree, DataFrame df, NumericVector feature_indices, 
                               LogicalVector categorical, NumericVector unique) {
  // convert the input to C++ vectors
  vector<size_t> response_indices_cpp;  // need an empty vector for the response indices
  vector<size_t> feature_indices_cpp = as<vector<size_t>>(feature_indices);
  vector<bool> categorical_cpp = as<vector<bool>>(categorical);
  vector<size_t> unique_cpp = as<vector<size_t>>(unique);
  
  // convert the new data to a suitable Data object
  Data new_data = Data(df, response_indices_cpp, feature_indices_cpp, categorical_cpp, unique_cpp);
  
  SurvivalTree* tree = ((XPtr<SurvivalTree>) JFTree["Tree"]).get();
  tree->computeCensoringKMLazy();     // no-op unless the tree was fitted with save_predictions = FALSE
  size_t num_obs = new_data.getNumberOfObs();
  const vector<size_t>& true_event_time_ids = tree->getTrueEventTimeIDs();
  vector<double> true_event_times = eventTimesAtIDs(tree->getEventTimes(), true_event_time_ids);
  size_t num_all_event_times = tree->getEventTimes().size();
  size_t num_unique_event_times = true_event_time_ids.size();
  size_t num_censoring_times = tree->getCensoringTimes().size();
  NumericMatrix predictions(num_obs, num_unique_event_times);
  NumericMatrix censoring(num_obs, num_unique_event_times);
  NumericMatrix censoring_full(num_obs, num_censoring_times);

  const pair<vector<double>, vector<double>>& predictions_cpp = tree->computePredictionsCensoring(new_data);
  vector<double> censoring_event_cpp = selectCensoringAtTimes(predictions_cpp.second, tree->getCensoringTimes(), true_event_times, num_obs);
  for (size_t i = 0; i < num_obs; ++i) {
    for (size_t t = 0; t < num_unique_event_times; ++t) {
      predictions(i, t) = predictions_cpp.first[i * num_all_event_times + true_event_time_ids[t]];
    }
    copy(censoring_event_cpp.begin() + i * num_unique_event_times, censoring_event_cpp.begin() + (i + 1) * num_unique_event_times, censoring.row(i).begin());
    copy(predictions_cpp.second.begin() + i * num_censoring_times, predictions_cpp.second.begin() + (i + 1) * num_censoring_times, censoring_full.row(i).begin());
  }
  List result = List::create(
    Named("predictions") = predictions,
    Named("censoring") = censoring,
    Named("censoring.full") = censoring_full,
    Named("censoring.times") = tree->getCensoringTimes()
  );
  return result;
}

/*
  function to predict on a new dataset for multi-states
  if compute_initial = false (default), simply return a list of the predictions on the new data df
  if compute_initial = true, add a list containing predicted initial distributions
  if compute_censoring = true, add a list containing the predicted censoring distributions (KM estimator)
*/

// [[Rcpp::export]]
List JFCppTreePredictMultistate(const List& JFTree, DataFrame df, NumericVector feature_indices, LogicalVector categorical,
                        NumericVector unique, bool compute_initial, bool compute_censoring) {
  // convert the input to C++ vectors
  vector<size_t> response_indices_cpp;  // need an empty vector for the response indices
  vector<size_t> feature_indices_cpp = as<vector<size_t>>(feature_indices);
  vector<bool> categorical_cpp = as<vector<bool>>(categorical);
  vector<size_t> unique_cpp = as<vector<size_t>>(unique);
  
  // convert the new data to a suitable Data object (no need to use the multi-state edition for the new data)
  Data new_data = Data(df, response_indices_cpp, feature_indices_cpp, categorical_cpp, unique_cpp);

  // fetch multi-state tree and relevant quantities
  MultistateTree* tree = ((XPtr<MultistateTree>) JFTree["Tree"]).get();
  if (compute_censoring) {
    tree->computeCensoringKMLazy();   // no-op unless the tree was fitted with save_predictions = FALSE
  }
  size_t num_states = tree->getData()->getNumberOfStates();
  size_t num_unique_event_times = tree->getNumberOfUniqueEventTimes();
  size_t num_censoring_times = tree->getCensoringTimes().size();
  size_t num_obs = new_data.getNumberOfObs();
  List predictions(num_obs);                                   // each prediction is a list of matrices
  List predictions_init(compute_initial ? num_obs : 0);        // optional outputs are not allocated unless requested
  NumericMatrix censoring(compute_censoring ? num_obs : 0, compute_censoring ? num_unique_event_times : 0);
  NumericMatrix censoring_full(compute_censoring ? num_obs : 0, compute_censoring ? num_censoring_times : 0);

  const vector<vector<double>>& na = tree->getNA();
  const vector<vector<double>>& init = tree->getInitDist();
  const vector<vector<double>>& cens = tree->getKMCensoring();
  const vector<vector<double>>& cens_full = tree->getKMCensoringFull();
  List prediction_cache(na.size());
  List initial_cache(compute_initial ? init.size() : 0);

  for (size_t i = 0; i < num_obs; ++i) {
    size_t leaf_id = tree->predictionLeafID(new_data, i);
    if (Rf_isNull(prediction_cache[leaf_id])) {
      List leaf_prediction(num_unique_event_times);
      const vector<double>& pred = na[leaf_id];
      for (size_t j = 0; j < num_unique_event_times; ++j) {
        auto start_it = pred.begin() + (j * num_states * num_states);
        NumericMatrix pred_time(num_states, num_states, start_it);
        leaf_prediction[j] = transpose(pred_time);
      }
      prediction_cache[leaf_id] = leaf_prediction;

      if (compute_initial) {
        const vector<double>& leaf_initial = init[leaf_id];
        initial_cache[leaf_id] = NumericVector(leaf_initial.begin(), leaf_initial.end());
      }
    }
    predictions[i] = prediction_cache[leaf_id];

    // if compute_initial == true, save initial distribution
    if (compute_initial) {
      predictions_init[i] = initial_cache[leaf_id];
    }
    // if compute_censoring == true, save censoring estimators
    if (compute_censoring) {
      copy(cens[leaf_id].begin(), cens[leaf_id].end(), censoring.row(i).begin());
      copy(cens_full[leaf_id].begin(), cens_full[leaf_id].end(), censoring_full.row(i).begin());
    }
  }

  if (compute_initial || compute_censoring) {
    List result = List::create(
      Named("predictions") = predictions
    );
    if (compute_initial) {
      result["predictions.init"] = predictions_init;
    }
    if (compute_censoring) {
      result["censoring"] = censoring;
      result["censoring.full"] = censoring_full;
      result["censoring.times"] = tree->getCensoringTimes();
    }
    return result;
  } else {
    return predictions;
  }
}

// error computation for decision trees
//--------------------------------------------------------------------------------------

// Regression

void JFCppTreeErrorRegression(List& JFTree, const vector<double>& response) {
  const vector<double>& predictions = as<vector<double>>(JFTree["predictions"]);
  JFTree["mse.error"] = computeMSE(predictions, response);
  JFTree["R2"] = computeR2(JFTree["mse.error"], response);
}

// Classification

void JFCppTreeErrorClassification(List& JFTree, const vector<double>& response) {
  size_t num_classes = as<size_t>(JFTree["num.classes"]);
  NumericVector class_misclassification_errors(num_classes);
  NumericMatrix confusionMatrix(num_classes, num_classes);
  NumericMatrix prob_predictions_matrix = as<NumericMatrix>(JFTree["predictions.prob"]);
  vector<double> prob_predictions(response.size() * num_classes);

  // compute and save overall misclassification error and class-wise misclassification error
  vector<double> misc = computeMisclassificationError(JFTree["predictions"], response, num_classes);
  JFTree["misc.error.total"] = misc[num_classes];
  for (size_t c = 0; c < num_classes; ++c) {
    class_misclassification_errors[c] = misc[c];
  }
  JFTree["misc.error"] = class_misclassification_errors;

  // compute and save the Brier score error
  for (size_t i = 0; i < response.size(); ++i) {
    size_t index = i * num_classes;
    for (size_t c = 0; c < num_classes; ++c) {
      prob_predictions[index + c] = prob_predictions_matrix(i, c);
    }
  }
  double brier_score = computeBrierScoreError(prob_predictions, response, num_classes);
  JFTree["bs"] = brier_score;
  JFTree["bs.normalised"] = brier_score * (double) num_classes * (double) num_classes / (double) (num_classes - 1);

  // compute and save the confusion matrix
  vector<size_t> confusion = computeConfusionMatrix(JFTree["predictions"], response, num_classes);
  for (size_t c1 = 0; c1 < num_classes; ++c1) {
    size_t row = c1 * num_classes;
    for (size_t c2 = 0; c2 < num_classes; ++c2) {
      confusionMatrix(c1, c2) = confusion[row + c2];
    }
  }
  JFTree["confusion"] = confusionMatrix;
}

// Survival

// entry_times is empty without left truncation, and the scores are only computed if available
void JFCppTreeErrorSurvival(List& JFTree, const vector<double>& times, const vector<double>& ind, const vector<double>& unique_event_times,
                            const vector<size_t>& response_event_time_ids, const vector<double>& entry_times, bool scores_available) {
  // first compute Harrell's C-index
  const vector<double>& outcomes = computeOutcomes(JFTree["predictions"]);
  JFTree["outcomes"] = outcomes;
  JFTree["C.error"] = 1 - computeConcordanceIndex(outcomes, times, ind, entry_times);
  if (!scores_available) {
    saveUnavailableSurvivalScores(JFTree);
    return;
  }

  // now compute Brier score
  vector<double> censoring_times = as<vector<double>>(JFTree["censoring.times"]);
  vector<double> IPCW_weights = computeIPCW(ind, unique_event_times, response_event_time_ids, JFTree["censoring.full"], times, {},
                                            censoring_times, {}, entry_times);
  vector<double> brier = computeBrierScore(times, IPCW_weights, unique_event_times, JFTree["predictions.km"]);
  vector<double> kl = computeKLScore(times, IPCW_weights, unique_event_times, JFTree["predictions.km"]);
  pair<double, double> ibs = computeIntegratedScore(brier, unique_event_times);
  pair<double, double> ikl = computeIntegratedScore(kl, unique_event_times);
  JFTree["bs"] = scoresByTime(brier, unique_event_times.size());
  JFTree["kl"] = scoresByTime(kl, unique_event_times.size());
  JFTree["ibs"] = ibs.first;
  JFTree["ibs.normalised"] = ibs.second;
  JFTree["ikl"] = ikl.first;
  JFTree["ikl.normalised"] = ikl.second;
}

// computes the error based on a a new dataset, here we don't need to specify the type of tree beforehand
// [[Rcpp::export]]
List JFCppTreeError(const List& JFTree, DataFrame df, NumericVector feature_indices,
                    LogicalVector categorical, NumericVector unique, NumericVector response_indices) {
  // convert the input to C++ vectors
  vector<size_t> response_indices_cpp = as<vector<size_t>>(response_indices);
  vector<size_t> feature_indices_cpp = as<vector<size_t>>(feature_indices);
  vector<bool> categorical_cpp = as<vector<bool>>(categorical);
  vector<size_t> unique_cpp = as<vector<size_t>>(unique);

  // convert the new data to a suitable C++ Data object
  Data new_data = Data(df, response_indices_cpp, feature_indices_cpp, categorical_cpp, unique_cpp);
  size_t num_obs = new_data.getNumberOfObs();

  string type = as<string>(JFTree["tree.type"]);
  if (type == "Regression") {
    RegressionTree* tree = ((XPtr<RegressionTree>) JFTree["Tree"]).get();
    vector<double> predictions = tree->computePredictions(new_data);
    const vector<double>& response = new_data.get_y();
    List result;
    double mse = computeMSE(predictions, response);
    result["mse.error"] = mse;
    result["R2"] = computeR2(mse, response);
    return result;
  }
  if (type == "Classification") {
    ClassificationTree* tree = ((XPtr<ClassificationTree>) JFTree["Tree"]).get();
    const pair<vector<double>, vector<double>>& predictions = tree->computePredictions(new_data);
    const vector<double>& response = new_data.get_y();
    size_t num_classes = as<size_t>(JFTree["num.classes"]);

    NumericVector class_misclassification_errors(num_classes);
    NumericMatrix confusionMatrix(num_classes, num_classes);

    double brier_score = computeBrierScoreError(predictions.second, response, num_classes);
    List result = List::create(
      Named("BS.error") = brier_score,
      Named("normalised.BS.error") = brier_score * (double) num_classes * (double) num_classes / (double) (num_classes - 1)
    );

    vector<double> misc = computeMisclassificationError(predictions.first, response, num_classes);
    result["misclassification.error.total"] = misc[num_classes];
    for (size_t c = 0; c < num_classes; ++c) {
      class_misclassification_errors[c] = misc[c];
    }
    result["misclassification.error"] = class_misclassification_errors;

    vector<size_t> confusion = computeConfusionMatrix(predictions.first, response, num_classes);
    for (size_t c1 = 0; c1 < num_classes; ++c1) {
      size_t row = c1 * num_classes;
      for (size_t c2 = 0; c2 < num_classes; ++c2) {
        confusionMatrix(c1, c2) = confusion[row + c2];
      }
    }
    result["confusion.matrix"] = confusionMatrix;
    return result;

  }
  if (type == "Survival") {
    SurvivalTree* tree = ((XPtr<SurvivalTree>) JFTree["Tree"]).get();
    tree->computeCensoringKMLazy();     // no-op unless the tree was fitted with save_predictions = FALSE
    const vector<double>& all_unique_event_times = tree->getEventTimes();
    const vector<size_t>& true_event_time_ids = tree->getTrueEventTimeIDs();
    vector<double> unique_event_times = eventTimesAtIDs(all_unique_event_times, true_event_time_ids);
    size_t num_unique_event_times = all_unique_event_times.size();
    size_t num_true_event_times = unique_event_times.size();
    pair<vector<double>, vector<double>> predictions = tree->computePredictionsCensoring(new_data);

    // truncate the predictions to only include non-censored times
    vector<double> predictions_final = selectColumns(predictions.first, true_event_time_ids, num_unique_event_times);

    // fetch data
    vector<double> times = new_data.get_y_col(0);
    vector<double> ind = new_data.get_y_col(1);
    vector<double> entry_times = survivalEntryTimes(new_data);

    // compute Harrell's C-index error
    const vector<double>& outcomes = computeOutcomes(predictions_final, num_true_event_times);
    double c_index = computeConcordanceIndex(outcomes, times, ind, entry_times);
    List result = List::create(Named("C.error") = 1 - c_index);

    /*
      the scores weight the new observations by the probabilities of being under observation estimated from the
      training data, which are unavailable for left-truncated training data without entries at time zero
    */
    if (!survivalScoresAvailable(*tree->getData(), *tree)) {
      result["IBS.error"] = NA_REAL;
      result["normalised.IBS.error"] = NA_REAL;
      result["IKL.error"] = NA_REAL;
      result["normalised.IKL.error"] = NA_REAL;
      return result;
    }

    // compute the Brier score
    vector<size_t> response_event_time_ids_new_data = computeResponseEventTimeIDs(unique_event_times, times);   // have to compute the ids from scratch
    vector<double> IPCW_weights = computeIPCWCpp(times, ind, unique_event_times, response_event_time_ids_new_data, predictions.second, {}, {},
                                                 tree->getCensoringTimes(), {}, entry_times);
    vector<double> km_pred = KaplanMeier(predictions_final, times.size());

    // compute Brier score and integrated Brier score (IBS) and normalised IBS
    vector<double> brier = computeBrierScoreCpp(times, IPCW_weights, unique_event_times, km_pred);
    pair<double, double> ibs = computeIntegratedScore(brier, unique_event_times);

    // compute the Kullback-Leibler loss and integrated Kullback-Leibler loss (IKL) and normalised IKL
    vector<double> kl = computeKLScoreCpp(times, IPCW_weights, unique_event_times, km_pred);
    pair<double, double> ikl = computeIntegratedScore(kl, unique_event_times);

    result["IBS.error"] = ibs.first;
    result["normalised.IBS.error"] = ibs.second;
    result["IKL.error"] = ikl.first;
    result["normalised.IKL.error"] = ikl.second;
    return result;
  }
  else {
    throw runtime_error("Type of tree not recognised");
  }
}

// computes the error based on a a new dataset specifically for multi-state trees
// [[Rcpp::export]]
List JFCppTreeErrorMultistate(const List& JFTree, uint8_t max_response_length, uint8_t num_states, List jump_data, DataFrame df_features,
                      NumericVector feature_indices, LogicalVector categorical, NumericVector unique, NumericVector state_weights) {
  MultistateTree* tree = ((XPtr<MultistateTree>) JFTree["Tree"]).get();
  num_states = tree->getData()->getNumberOfStates();

  // convert the input to C++ vectors
  vector<size_t> feature_indices_cpp = as<vector<size_t>>(feature_indices);
  vector<bool> categorical_cpp = as<vector<bool>>(categorical);
  vector<size_t> unique_cpp = as<vector<size_t>>(unique);

  // convert the new data to a suitable C++ Data object
  Data new_data = Data(jump_data, max_response_length, num_states, df_features, feature_indices_cpp, categorical_cpp, unique_cpp);
  ensureObservationProbabilitiesEstimable(*tree->getData(), "Prediction errors");
  tree->computeCensoringKMLazy();       // no-op unless the tree was fitted with save_predictions = FALSE
  ensureObservationCurvesAvailable(observationCurvesAvailable(*tree), "Prediction errors");

  // score on the fitted tree's grids, including any thinning used at fit time
  MultistatePositions new_positions(new_data, tree->getGrid());
  MultistateScoreWeights score_weights = multistateScoreWeights(state_weights, num_states);

  // compute only the occupation probabilities and censoring predictions needed by the scores
  vector<vector<double>> error_predictions = tree->computeErrorPredictions(new_data);
  ensureFiniteOccupationProbabilities(error_predictions[0]);
  return multistateErrorList(scoreMultistate(new_data, new_positions, error_predictions, score_weights));
}

/*
  training errors of a survival or multi-state tree fitted with save_predictions = FALSE, computed exactly as during eager
  fitting. The returned fields are those of JFCppTreeError and JFCppTreeErrorMultistate; scores that cannot be computed
  for left-truncated data without entries at time zero are NA, as in an eagerly fitted tree
*/
// [[Rcpp::export]]
List JFCppTreeErrorTraining(const List& JFTree, NumericVector state_weights) {
  string type = as<string>(JFTree["tree.type"]);
  if (type == "Survival") {
    SurvivalTree* tree = ((XPtr<SurvivalTree>) JFTree["Tree"]).get();
    const Data& data = *tree->getData();
    vector<double> times = data.get_y_col(0);
    vector<double> ind = data.get_y_col(1);
    vector<double> true_unique_event_times = eventTimesAtIDs(tree->getEventTimes(), tree->getTrueEventTimeIDs());
    vector<size_t> true_response_event_time_ids = computeResponseEventTimeIDs(true_unique_event_times, times);

    List training = treeTrainingPredictions(JFTree, false, true);
    training["predictions.km"] = KaplanMeier(as<NumericMatrix>(training["predictions"]));
    JFCppTreeErrorSurvival(training, times, ind, true_unique_event_times, true_response_event_time_ids,
                           survivalEntryTimes(data), survivalScoresAvailable(data, *tree));
    return List::create(
      Named("C.error") = training["C.error"],
      Named("IBS.error") = training["ibs"],
      Named("normalised.IBS.error") = training["ibs.normalised"],
      Named("IKL.error") = training["ikl"],
      Named("normalised.IKL.error") = training["ikl.normalised"]
    );
  }
  if (type == "Multi-state") {
    MultistateTree* tree = ((XPtr<MultistateTree>) JFTree["Tree"]).get();
    const Data& data = *tree->getData();
    MultistateScoreWeights score_weights = multistateScoreWeights(state_weights, data.getNumberOfStates());
    if (observationProbabilitiesEstimable(data)) {
      tree->computeCensoringKMLazy();
      if (observationCurvesAvailable(*tree)) {
        MultistatePositions positions(data, tree->getGrid());
        return multistateErrorList(scoreMultistate(data, positions, tree->computeErrorPredictions(), score_weights));
      }
    }
    return List::create(
      Named("IBS.error") = NA_REAL,
      Named("normalised.IBS.error") = NA_REAL,
      Named("IKL.error") = NA_REAL,
      Named("normalised.IKL.error") = NA_REAL,
      Named("IS.error") = NA_REAL,
      Named("normalised.IS.error") = NA_REAL
    );
  }
  throw runtime_error("Training errors are only computed on request for survival and multi-state trees");
}

// growing random forests
//--------------------------------------------------------------------------------------

// [[Rcpp::export]]
List JFCppForest(unsigned int tree_type, DataFrame df, unsigned int mtry, unsigned int min_node_size, double max_depth, unsigned int nsplits, CharacterVector splitrule,
    unsigned int ntrees, bool honest, bool swr, double sample_rate, bool double_bootstrap, NumericVector response_indices, NumericVector feature_indices, 
    LogicalVector categorical, NumericVector unique, unsigned int seed, unsigned int nworkers,
    bool save_predictions, size_t num_event_times = 0,
    NumericVector splitrule_par = NumericVector(), bool component_aggregation = false) {

  // convert the input to C++ vectors
  vector<size_t> response_indices_cpp = as<vector<size_t>>(response_indices);
  vector<size_t> feature_indices_cpp = as<vector<size_t>>(feature_indices);
  vector<bool> categorical_cpp = as<vector<bool>>(categorical);
  vector<size_t> unique_cpp = as<vector<size_t>>(unique);
  string splitrule_cpp = as<string>(splitrule);

  if (tree_type != 1 && splitrule_par.size() != 0) {
    throw runtime_error(
      "splitrule_par is only valid for negativebinomial, tweedie or huber regression models");
  }
  if (component_aggregation && tree_type != 3) {
    throw runtime_error("aggregation = \"component\" is only available for survival and multi-state forests");
  }

  // make the data into a C++ class and save it via a shared pointer
  shared_ptr<Data> data = make_shared<Data>(df, response_indices_cpp, feature_indices_cpp, categorical_cpp, unique_cpp);

  // we save a list with all information about the forest
  size_t subsample_size = floor(data->getNumberOfObs() * sample_rate);

  List result = List::create(
    Named("num.obs") = data->getNumberOfObs(),
    Named("num.features") = data->getNumberOfFeatures(),
    Named("feature.names") = data->getFeatureNames(), 
    Named("response.names") = data->getResponseNames(),
    Named("sampling.type") = swr,
    Named("subsample.size") = subsample_size,
    Named("splitrule") = splitrule,
    Named("mtry") = mtry,
    Named("min.node.size") = min_node_size,
    Named("max.depth") = max_depth,
    Named("nsplits") = nsplits,
    Named("honest") = honest,
    Named("double.bootstrap") = double_bootstrap
  );

  // the forest is a regression forest
  if (tree_type == 1) {
    RegressionSplitRule splitrule_id = regressionSplitRuleFromString(splitrule_cpp);
    double splitrule_par_cpp =
      regressionSplitRuleParameter(splitrule_id, splitrule_par);
    validateRegressionResponse(data->get_y(), splitrule_id, splitrule_par_cpp);
    if (regressionSplitRuleUsesParameter(splitrule_id)) {
      result["splitrule.par"] = splitrule_par_cpp;
    }

    // create and grow the regression forest
    RegressionForest* forest = new RegressionForest();
    forest->initialise(data, mtry, min_node_size, max_depth, nsplits, splitrule_cpp, ntrees,
                       honest, swr, sample_rate, double_bootstrap, seed, nworkers, splitrule_par_cpp);
    forest->grow();

    XPtr<RegressionForest> regression_forest(forest, true);
    result["tree.type"] = "Regression";
    result["num.trees"] = ntrees;
    result["Forest"] = regression_forest; // add the forest as a pointer, only to be used for prediction

    vector<double> response = as<vector<double>>(df[response_indices_cpp[0]]);
    JFCppForestPredict(result);                     // compute and save predictions on the data
    JFCppForestErrorRegression(result, response);   // compute and save error result

    result["avg.num.nodes"] = forest->getAvgNumberOfNodes();
    result["avg.num.terminal.nodes"] = forest->getAvgNumberOfTerminalNodes();
    result["avg.tree.depth"] = forest->getAvgTreeDepth();
  }

  // the forest is a classification forest
  if (tree_type == 2) {
    // check validity of splitrule argument
    vector<string> valid_splitrules = {"gini", "entropy", "misc", "twoing", "hellinger"};
    if (find(valid_splitrules.begin(), valid_splitrules.end(), splitrule_cpp) == valid_splitrules.end()) {
      throw runtime_error("Invalid splitrule, please choose between gini, entropy, misc, twoing og hellinger");
    }

    // create and grow the classification forest
    ClassificationForest* forest = new ClassificationForest();
    forest->initialise(data, mtry, min_node_size, max_depth, nsplits, splitrule_cpp, ntrees, honest, swr, sample_rate, double_bootstrap, seed, nworkers);
    forest->grow();

    XPtr<ClassificationForest> classification_forest(forest, true);
    result["tree.type"] = "Classification";
    result["num.trees"] = ntrees;
    result["num.classes"] = data->getNumClasses();
    result["Forest"] = classification_forest; // add the forest as a pointer, only to be used for prediction

    vector<double> response = as<vector<double>>(df[response_indices_cpp[0]]);
    JFCppForestPredict(result);
    JFCppForestErrorClassification(result, response);

    result["avg.num.nodes"] = forest->getAvgNumberOfNodes();
    result["avg.num.terminal.nodes"] = forest->getAvgNumberOfTerminalNodes();
    result["avg.tree.depth"] = forest->getAvgTreeDepth();
  }

  // the forest is a survival forest
  if (tree_type == 3) {
    // determine the unique sorted response times
    vector<double> times = as<vector<double>>(df[response_indices_cpp[0]]);
    vector<double> ind = as<vector<double>>(df[response_indices_cpp[1]]);
    vector<double> unique_event_times = uniqueValues(times);
    // the censoring grid also contains time zero and the entry times of left-truncated data
    vector<double> censoring_times = survivalCensoringTimes(*data);

    // if the user has specified a number of event times, thin the vector of unique event times
    if (num_event_times > 0) {
      unique_event_times = thinUniqueEventTimes(unique_event_times, num_event_times);
    }

    vector<size_t> response_event_time_ids = computeResponseEventTimeIDs(unique_event_times, times);
    vector<size_t> true_event_time_ids = computeTrueEventTimeIDs(unique_event_times, response_event_time_ids, ind);
    vector<double> true_unique_event_times = eventTimesAtIDs(unique_event_times, true_event_time_ids);
    vector<size_t> true_response_event_time_ids = computeResponseEventTimeIDs(true_unique_event_times, times);

    // check validity of splitrule argument
    vector<string> valid_splitrules = {"logrank", "conserve", "approxlogrank"};
    if (find(valid_splitrules.begin(), valid_splitrules.end(), splitrule_cpp) == valid_splitrules.end()) {
      throw runtime_error("Invalid splitrule, please choose between logrank, conserve, or approxlogrank");
    }

    // create and grow the survival forest
    SurvivalForest* forest = new SurvivalForest(std::move(unique_event_times), std::move(response_event_time_ids),
      std::move(true_event_time_ids), std::move(censoring_times), save_predictions, component_aggregation);
    forest->initialise(data, mtry, min_node_size, max_depth, nsplits, splitrule_cpp, ntrees, honest, swr, sample_rate, double_bootstrap, seed, nworkers);
    forest->grow();

    // specific to survival
    NumericVector unique_event_times_R(true_unique_event_times.begin(), true_unique_event_times.end());
    XPtr<SurvivalForest> survival_forest(forest, true);
    result["num.deaths"] = vector_sum(ind);
    result["tree.type"] = "Survival";
    result["num.trees"] = ntrees;
    result["aggregation"] = forestAggregation(component_aggregation);
    result["unique.event.times"] = unique_event_times_R;
    result["left.truncation"] = data->isLeftTruncated();
    result["num.zero.entries"] = static_cast<double>(data->getNumberOfZeroEntries());
    result["Forest"] = survival_forest;           // add the forest as a pointer, only to be used for prediction

    if (save_predictions) {
      JFCppForestPredict(result);
      // compute and save error result (the scores are unavailable for left-truncated data without entries at time zero)
      JFCppForestErrorSurvival(result, times, ind, true_unique_event_times, true_response_event_time_ids,
                               survivalEntryTimes(*data), survivalScoresAvailable(*data, *forest));
    } else {
      result["predictions"] = R_NilValue;
      result["oob.predictions"] = R_NilValue;
      result["censoring.oob"] = R_NilValue;
      result["censoring.before.event"] = R_NilValue;
      result["C.error"] = R_NilValue;
      result["ibs"] = R_NilValue;
      result["ibs.normalised"] = R_NilValue;
    }

    result["avg.num.nodes"] = forest->getAvgNumberOfNodes();
    result["avg.num.terminal.nodes"] = forest->getAvgNumberOfTerminalNodes();
    result["avg.tree.depth"] = forest->getAvgTreeDepth();
  }
  return result;
}

// [[Rcpp::export]]
List JFCppForestMultistate(List jump_data, uint8_t max_response_length, uint8_t num_states, DataFrame df_features, unsigned int mtry, unsigned int min_node_size, double max_depth,
  unsigned int nsplits, CharacterVector splitrule, unsigned int ntrees, bool honest, bool swr, double sample_rate, bool double_bootstrap, NumericVector feature_indices,
  LogicalVector categorical, NumericVector unique, unsigned int seed, unsigned int nworkers, bool save_predictions, NumericVector state_weights,
  size_t num_event_times, NumericVector fh_weights_a, NumericVector fh_weights_b, NumericVector initial_distribution,
  bool component_aggregation) {
  
  // convert the input to C++ vectors
  vector<size_t> feature_indices_cpp = as<vector<size_t>>(feature_indices);
  vector<bool> categorical_cpp = as<vector<bool>>(categorical);
  vector<size_t> unique_cpp = as<vector<size_t>>(unique);
  string splitrule_cpp = as<string>(splitrule);

  // make the data into a C++ format and save it via a shared pointer
  shared_ptr<Data> data = make_shared<Data>(jump_data, max_response_length, num_states, df_features, feature_indices_cpp, categorical_cpp, unique_cpp);

  // we save a list with all information about the forest
  size_t subsample_size = floor(data->getNumberOfObs() * sample_rate);

  List result = List::create(
    Named("num.obs") = data->getNumberOfObs(),
    Named("num.features") = data->getNumberOfFeatures(),
    Named("feature.names") = data->getFeatureNames(), 
    Named("sampling.type") = swr,
    Named("subsample.size") = subsample_size,
    Named("splitrule") = splitrule,
    Named("mtry") = mtry,
    Named("min.node.size") = min_node_size,
    Named("max.depth") = max_depth,
    Named("nsplits") = nsplits,
    Named("honest") = honest,
    Named("double.bootstrap") = double_bootstrap
  );

  // the time grids (thinned to num_event_times if positive) and the positions of the response paths on them
  auto grid = make_shared<const MultistateGrid>(*data, num_event_times);
  auto positions = make_shared<const MultistatePositions>(*data, grid);
  shared_ptr<const vector<double>> supplied_initial = suppliedInitialDistribution(initial_distribution, data->getNumberOfStates());

  // check validity of splitrule argument
  vector<string> valid_splitrules = {"logrank", "gehan", "taroneware", "conserve", "approxlogrank", "petoprentice", "flemingharrington"};
  if (find(valid_splitrules.begin(), valid_splitrules.end(), splitrule_cpp) == valid_splitrules.end()) {
    throw runtime_error("Invalid splitrule, please choose between logrank, gehan, taroneware, conserve, approxlogrank, petoprentice or flemingharrington");
  }

  FlemingHarringtonWeights fh_weights = flemingHarringtonWeights(
    splitrule_cpp, fh_weights_a, fh_weights_b, num_states);
  saveFlemingHarringtonMetadata(result, fh_weights);

  // create and grow the multi-state forest (owned by a smart pointer until it is handed to R)
  unique_ptr<MultistateForest> forest_owner = make_unique<MultistateForest>(
    positions, data->getNumberOfStates(), save_predictions, fh_weights.a, fh_weights.b, supplied_initial,
    component_aggregation);
  forest_owner->initialise(data, mtry, min_node_size, max_depth, nsplits, splitrule_cpp, ntrees, honest, swr, sample_rate, double_bootstrap, seed, nworkers);
  forest_owner->grow();
  MultistateForest* forest = forest_owner.get();

  // summarise where the leaf initial distributions come from, across all trees
  vector<size_t> initial_source_counts(5, 0);
  for (const unique_ptr<Tree>& tree : forest->getTrees()) {
    countInitialSources(static_cast<const MultistateTree*>(tree.get())->getInitSources(), initial_source_counts);
  }
  saveEntryMetadata(result, *data, supplied_initial, initial_source_counts);

  // specific to multi-states
  NumericVector unique_event_times_R(grid->event_times.begin(), grid->event_times.end());
  result["tree.type"] = "Multi-state";
  result["num.states"] = num_states;
  result["num.trees"] = ntrees;
  result["aggregation"] = forestAggregation(component_aggregation);
  result["unique.event.times"] = unique_event_times_R;
  XPtr<MultistateForest> multistate_forest(forest_owner.release(), true);
  result["Forest"] = multistate_forest;           // add the forest as a pointer, only to be used for prediction

  if (save_predictions) {
    Rcout << "Computing forest predictions" << endl;
    JFCppForestPredict(result);

    // OOB errors are unavailable for left-truncated data without entries at time zero
    if (observationProbabilitiesEstimable(*data) && observationCurvesAvailable(*forest)) {
      MultistateScoreWeights score_weights = multistateScoreWeights(state_weights, num_states);
      saveMultistateScores(result, scoreMultistate(*data, *positions, forest->computeErrorPredictions(), score_weights,
                                                   forest->isComponent()),
                           grid->event_times.size());
    } else {
      saveUnavailableMultistateScores(result);
    }
  } else {
    result["predictions"] = R_NilValue;
    result["oob.predictions"] = R_NilValue;
    result["init"] = R_NilValue;
    result["oob.init"] = R_NilValue;
  }

  result["avg.num.nodes"] = forest->getAvgNumberOfNodes();
  result["avg.num.terminal.nodes"] = forest->getAvgNumberOfTerminalNodes();
  result["avg.tree.depth"] = forest->getAvgTreeDepth();
  
  return result;
}

// predicting with random forests
//--------------------------------------------------------------------------------------

// for computing all predictions (in-bag and OOB) of the dataset
void JFCppForestPredict(List& JFForest, bool compute_censoring, bool compute_initial) {
  string type = as<string>(JFForest["tree.type"]);
  if (type == "Regression") {
    RegressionForest* forest = ((XPtr<RegressionForest>) JFForest["Forest"]).get();
    const pair<vector<double>, vector<double>>& predictions_cpp = forest->computePredictions();
    size_t num_obs = JFForest["num.obs"];

    NumericVector predictions(num_obs);
    NumericVector predictions_oob(num_obs);
    for (size_t i = 0; i < num_obs; ++i) {
      predictions[i] = predictions_cpp.first[i];
      predictions_oob[i] = predictions_cpp.second[i];
    }
    // save predictions
    JFForest["predictions"] = predictions;
    JFForest["oob.predictions"] = predictions_oob;
  }
  if (type == "Classification") {
    ClassificationForest* forest = ((XPtr<ClassificationForest>) JFForest["Forest"]).get();
    const vector<vector<double>>& predictions_cpp = forest->computePredictions();
    size_t num_obs = JFForest["num.obs"];
    size_t num_classes = JFForest["num.classes"];

    NumericVector predictions(num_obs);
    NumericVector predictions_oob(num_obs);
    NumericMatrix predictions_prob(num_obs, num_classes);
    NumericMatrix predictions_prob_oob(num_obs, num_classes);

    for (size_t i = 0; i < num_obs; ++i) {
      predictions[i] = predictions_cpp[0][i];
      predictions_oob[i] = predictions_cpp[1][i];
      size_t index = i * num_classes;
      for (size_t c = 0; c < num_classes; ++c) {
        predictions_prob(i, c) = predictions_cpp[2][index + c];
        predictions_prob_oob(i, c) = predictions_cpp[3][index + c];
      }
    }
    // save predictions
    JFForest["predictions"] = predictions;
    JFForest["oob.predictions"] = predictions_oob;
    JFForest["predictions.prob"] = predictions_prob;
    JFForest["oob.predictions.prob"] = predictions_prob_oob;
  }
  
  if (type == "Survival") {
    // compute predictions via multi-threading
    SurvivalForest* forest = ((XPtr<SurvivalForest>) JFForest["Forest"]).get();

    // if censoring predictions are not saved during fitting, we need to compute these in each node across all trees
    if (compute_censoring && !forest->predictionsSaved() && !forest->isComponent()) {
      cout << "Predictions are not saved, populating leaves with censoring KM estimators" << endl;
      forest->computePredictionsCensoring();
    }

    const vector<vector<double>>& predictions_cpp = forest->computePredictions(compute_censoring);
    size_t num_all_event_times = forest->getNumUniqueEventTimes();
    const vector<size_t>& true_event_time_ids = forest->getTrueEventTimeIDs();
    size_t num_unique_event_times = true_event_time_ids.size();
    size_t num_obs = JFForest["num.obs"];
    
    // now fill the matrices of predictions
    NumericMatrix predictions(num_obs, num_unique_event_times);
    NumericMatrix predictions_oob(num_obs, num_unique_event_times);
    NumericMatrix censoring_oob(compute_censoring ? num_obs : 0,
                                compute_censoring ? num_unique_event_times : 0);
    NumericVector censoring_before_event(compute_censoring ? num_obs : 0);
    for (size_t i = 0; i < num_obs; ++i) {
      for (size_t j = 0; j < num_unique_event_times; ++j) {
        size_t index = i * num_all_event_times + true_event_time_ids[j];
        predictions(i, j) = predictions_cpp[0][index];
        predictions_oob(i, j) = predictions_cpp[1][index];
        if (compute_censoring) {
          censoring_oob(i, j) = predictions_cpp[2][index];
        }
      }
      if (compute_censoring) {
        censoring_before_event[i] = predictions_cpp[3][i];
      }
    }

    // save predictions
    JFForest["predictions"] = predictions;
    JFForest["oob.predictions"] = predictions_oob;
    if (compute_censoring) {
      JFForest["censoring.oob"] = censoring_oob;
      JFForest["censoring.before.event"] = censoring_before_event;
    }
  }
  
  if (type == "Multi-state") {
    // compute predictions via multi-threading
    MultistateForest* forest = ((XPtr<MultistateForest>) JFForest["Forest"]).get();

    if (compute_censoring && !forest->predictionsSaved()) {
      forest->computePredictionsCensoring();
    }
    const vector<vector<double>>& predictions_cpp = forest->computePredictions(compute_initial, compute_censoring);
    size_t num_unique_event_times = forest->getNumUniqueEventTimes();
    size_t num_obs = JFForest["num.obs"];
    size_t num_states = forest->getData()->getNumberOfStates();
    size_t dim = num_states * num_states;
    List predictions(num_obs);        // each prediction is a list of matrices
    List predictions_oob(num_obs);
    List predictions_init(compute_initial ? num_obs : 0);   // each predicted initial distribution is a vector
    List predictions_init_oob(compute_initial ? num_obs : 0);
    NumericMatrix censoring_oob(compute_censoring ? num_obs : 0,
                                compute_censoring ? num_unique_event_times : 0);

    for (size_t i = 0; i < num_obs; ++i) {
      List rpred(num_unique_event_times);                     // list of NumericMatrix for a single prediction
      List rpred_oob(num_unique_event_times);                 // ditto for OOB
      for (size_t t = 0; t < num_unique_event_times; ++t) {
        NumericMatrix pred_time(num_states, num_states);
        NumericMatrix pred_time_oob(num_states, num_states);
        for (size_t j = 0; j < num_states; ++j) {
          for (size_t k = 0; k < num_states; ++k) {
            pred_time(j, k) = predictions_cpp[0][i * num_unique_event_times * dim + t * dim + j * num_states + k];
            pred_time_oob(j, k) = predictions_cpp[1][i * num_unique_event_times * dim + t * dim + j * num_states + k];
          }
        }
        rpred[t] = pred_time;
        rpred_oob[t] = pred_time_oob;
      }
      // save predicted Nelson-Aalen estimators
      predictions[i] = rpred;
      predictions_oob[i] = rpred_oob;

      if (compute_initial) {
        NumericVector rpred_init(num_states);
        NumericVector rpred_init_oob(num_states);

        // save predicted initial distributions
        for (size_t j = 0; j < num_states; ++j) {
          rpred_init[j] = predictions_cpp[2][i * num_states + j];
          rpred_init_oob[j] = predictions_cpp[3][i * num_states + j];
        }
        predictions_init[i] = rpred_init;
        predictions_init_oob[i] = rpred_init_oob;
      }
      if (compute_censoring) {
        size_t censoring_index = compute_initial ? 4 : 2;
        for (size_t t = 0; t < num_unique_event_times; ++t) {
          censoring_oob(i, t) = predictions_cpp[censoring_index][i * num_unique_event_times + t];
        }
      }
    }
    // save predictions
    JFForest["predictions"] = predictions;
    JFForest["oob.predictions"] = predictions_oob;
    if (compute_initial) {
      JFForest["init"] = predictions_init;
      JFForest["oob.init"] = predictions_init_oob;
    }
    if (compute_censoring) {
      JFForest["censoring.oob"] = censoring_oob;
    }
  }
}

// [[Rcpp::export]]
List JFCppForestPredictTraining(List& JFForest, bool compute_initial = true, bool compute_censoring = true) {
  JFCppForestPredict(JFForest, compute_censoring, compute_initial);
  return JFForest;
}

// [[Rcpp::export]]
NumericMatrix JFCppForestPredict(const List& JFForest, DataFrame df, NumericVector feature_indices,
                                 LogicalVector categorical, NumericVector unique) {
  // convert the input to C++ vectors
  vector<size_t> response_indices_cpp;  // need an empty vector for the response indices
  vector<size_t> feature_indices_cpp = as<vector<size_t>>(feature_indices);
  vector<bool> categorical_cpp = as<vector<bool>>(categorical);
  vector<size_t> unique_cpp = as<vector<size_t>>(unique);

  // convert the new data to a suitable C++ Data object
  Data new_data = Data(df, response_indices_cpp, feature_indices_cpp, categorical_cpp, unique_cpp);
  size_t num_obs = new_data.getNumberOfObs();

  string type = as<string>(JFForest["tree.type"]);
  if (type == "Regression") {
    RegressionForest* forest = ((XPtr<RegressionForest>) JFForest["Forest"]).get();
    NumericMatrix predictions(num_obs, 1);
    const vector<double>& predictions_cpp = forest->computePredictions(new_data);
    for (size_t i = 0; i < num_obs; ++i) {
      predictions(i, 0) = predictions_cpp[i];
    }
    return predictions;
  }

  if (type == "Classification") {
    ClassificationForest* forest = ((XPtr<ClassificationForest>) JFForest["Forest"]).get();
    size_t num_classes = as<size_t>(JFForest["num.classes"]);
    NumericMatrix predictions(num_obs, num_classes + 1);
    const pair<vector<double>, vector<double>>& predictions_cpp = forest->computePredictions(new_data, true);
    for (size_t i = 0; i < num_obs; ++i) {
      predictions(i, 0) = predictions_cpp.first[i];
      size_t index = i * num_classes;
      for (size_t c = 0; c < num_classes; ++c) {
        predictions(i, c + 1) = predictions_cpp.second[index + c];
      }
    }
    return predictions;
  }

  if (type == "Survival") {
    SurvivalForest* forest = ((XPtr<SurvivalForest>) JFForest["Forest"]).get();
    size_t num_all_event_times = forest->getNumUniqueEventTimes();
    const vector<size_t>& true_event_time_ids = forest->getTrueEventTimeIDs();
    size_t num_unique_event_times = true_event_time_ids.size();
    NumericMatrix predictions(num_obs, num_unique_event_times);
    const vector<vector<double>>& predictions_cpp = forest->computePredictions(new_data, false);
    for (size_t i = 0; i < num_obs; ++i) {
      for (size_t t = 0; t < num_unique_event_times; ++t) {
        predictions(i, t) = predictions_cpp[0][i * num_all_event_times + true_event_time_ids[t]];
      }
    }
    return predictions;
  }
  throw runtime_error("Type of forest not recognised");
}


// function to compute predictions and the predicted KM estimators for the censoring for survival forests

// [[Rcpp::export]]
List JFCppForestPredictCensoring(const List& JFForest, DataFrame df, NumericVector feature_indices,
                                 LogicalVector categorical, NumericVector unique) {
  // convert the input to C++ vectors
  vector<size_t> response_indices_cpp;  // need an empty vector for the response indices
  vector<size_t> feature_indices_cpp = as<vector<size_t>>(feature_indices);
  vector<bool> categorical_cpp = as<vector<bool>>(categorical);
  vector<size_t> unique_cpp = as<vector<size_t>>(unique);
  
  // convert the new data to a suitable Data object
  Data new_data = Data(df, response_indices_cpp, feature_indices_cpp, categorical_cpp, unique_cpp);

  SurvivalForest* forest = ((XPtr<SurvivalForest>) JFForest["Forest"]).get();
  size_t num_obs = new_data.getNumberOfObs();
  size_t num_all_event_times = forest->getEventTimes().size();
  const vector<size_t>& true_event_time_ids = forest->getTrueEventTimeIDs();
  size_t num_unique_event_times = true_event_time_ids.size();
  NumericMatrix predictions(num_obs, num_unique_event_times);
  NumericMatrix censoring(num_obs, num_unique_event_times);
  
  // if predictions are not saved, it means that the censoring KM estimators need to be computed from scratch in each leaf
  if (!forest->predictionsSaved()) {
    forest->computePredictionsCensoring();
  }

  const vector<vector<double>> predictions_cpp = forest->computePredictions(new_data, true);
  for (size_t i = 0; i < num_obs; ++i) {
    for (size_t t = 0; t < num_unique_event_times; ++t) {
      size_t index = i * num_all_event_times + true_event_time_ids[t];
      predictions(i, t) = predictions_cpp[0][index];
      censoring(i, t) = predictions_cpp[1][index];
    }
  }
  List result = List::create(
    Named("predictions") = predictions,
    Named("censoring") = censoring
  );
  return result;
}

/*
  Return subject predictions directly unless an initial or censoring estimate
  is requested. Optional estimates are included as named fields in the result.
*/

// [[Rcpp::export]]
List JFCppForestPredictMultistate(const List& JFForest, DataFrame df, NumericVector feature_indices,
                          LogicalVector categorical, NumericVector unique, bool compute_initial, bool compute_censoring) {
  // convert the input to C++ vectors
  vector<size_t> response_indices_cpp;  // need an empty vector for the response indices
  vector<size_t> feature_indices_cpp = as<vector<size_t>>(feature_indices);
  vector<bool> categorical_cpp = as<vector<bool>>(categorical);
  vector<size_t> unique_cpp = as<vector<size_t>>(unique);

  // convert the new data to a suitable C++ Data object
  Data new_data = Data(df, response_indices_cpp, feature_indices_cpp, categorical_cpp, unique_cpp);
  size_t num_obs = new_data.getNumberOfObs();

  MultistateForest* forest = ((XPtr<MultistateForest>) JFForest["Forest"]).get();
  size_t num_unique_event_times = forest->getNumUniqueEventTimes();
  size_t num_states = forest->getData()->getNumberOfStates();
  size_t dim = num_states * num_states;
  List predictions(num_obs);      // each prediction is a list of matrices
  List predictions_init(compute_initial ? num_obs : 0); // only allocate initial distributions when requested
  NumericMatrix censoring(compute_censoring ? num_obs : 0,
                          compute_censoring ? num_unique_event_times : 0);

  if (compute_censoring && !forest->predictionsSaved()) {
    forest->computePredictionsCensoring();
  }
  
  const vector<vector<double>>& predictions_cpp = forest->computePredictions(new_data, compute_initial, compute_censoring);
  for (size_t i = 0; i < num_obs; ++i) {
    List rpred(num_unique_event_times);
    for (size_t t = 0; t < num_unique_event_times; ++t) {
      NumericMatrix pred_time(num_states, num_states);
      for (size_t j = 0; j < num_states; ++j) {
        for (size_t k = 0; k < num_states; ++k) {
          pred_time(j, k) = predictions_cpp[0][i * num_unique_event_times * dim + dim * t + j * num_states + k];
        }
      }
      rpred[t] = pred_time;
    }
    // save Nelson-Aalen estimator
    predictions[i] = rpred;

    // if compute_initial == true, compute and save initial distribution
    if (compute_initial) {
      NumericVector rpred_init(num_states);
      for (size_t j = 0; j < num_states; ++j) {
        rpred_init[j] = predictions_cpp[1][i * num_states + j];
      }
      predictions_init[i] = rpred_init;
    }
    if (compute_censoring) {
      const size_t censoring_index = compute_initial ? 2 : 1;
      for (size_t t = 0; t < num_unique_event_times; ++t) {
        censoring(i, t) = predictions_cpp[censoring_index][i * num_unique_event_times + t];
      }
    }
  }

  if (compute_initial || compute_censoring) {
    List result = List::create(Named("predictions") = predictions);
    if (compute_initial) {
      result["initial"] = predictions_init;
    }
    if (compute_censoring) {
      result["censoring"] = censoring;
    }
    return result;
  }
  return predictions;
}

// error computation for random forests
//--------------------------------------------------------------------------------------

// Regression

// computes the error based on the OOB predictions of the forest
void JFCppForestErrorRegression(List& JFForest, const vector<double>& response) {
  size_t num_obs = as<size_t>(JFForest["num.obs"]);
  JFForest["mse.error"] = computeMSE(JFForest["oob.predictions"], response);
  JFForest["R2"] = computeR2(JFForest["mse.error"], response);
}

// computes the error for a regression forest based on new predictions
List JFCppForestErrorRegression(const vector<double>& predictions, const vector<double>& response) {
  List result;
  double mse = computeMSE(predictions, response);
  result["error.mse"] = mse;
  result["R2"] = computeR2(mse, response);
  return result;
}

// Classification

void JFCppForestErrorClassification(List& JFForest, const vector<double>& response) {
  size_t num_obs = as<size_t>(JFForest["num.obs"]);
  size_t num_classes = as<size_t>(JFForest["num.classes"]);
  NumericVector class_misclassification_errors(num_classes);
  NumericMatrix confusionMatrix(num_classes, num_classes);
  NumericVector class_predictions_R = as<NumericVector>(JFForest["oob.predictions"]);
  NumericMatrix prob_predictions_matrix = as<NumericMatrix>(JFForest["oob.predictions.prob"]);
  vector<double> class_predictions;
  vector<double> response_oob;
  vector<double> prob_predictions;
  class_predictions.reserve(num_obs);
  response_oob.reserve(num_obs);
  prob_predictions.reserve(num_obs * num_classes);

  for (size_t i = 0; i < num_obs; ++i) {
    if (NumericVector::is_na(class_predictions_R[i])) {
      continue;
    }

    bool complete_probabilities = true;
    for (size_t c = 0; c < num_classes; ++c) {
      if (NumericVector::is_na(prob_predictions_matrix(i, c))) {
        complete_probabilities = false;
        break;
      }
    }
    if (!complete_probabilities) {
      continue;
    }

    class_predictions.push_back(class_predictions_R[i]);
    response_oob.push_back(response[i]);
    for (size_t c = 0; c < num_classes; ++c) {
      prob_predictions.push_back(prob_predictions_matrix(i, c));
    }
  }

  if (class_predictions.empty()) {
    JFForest["misc.error.total"] = NA_REAL;
    for (size_t c = 0; c < num_classes; ++c) {
      class_misclassification_errors[c] = NA_REAL;
      for (size_t c2 = 0; c2 < num_classes; ++c2) {
        confusionMatrix(c, c2) = NA_REAL;
      }
    }
    JFForest["misc.error"] = class_misclassification_errors;
    JFForest["bs"] = NA_REAL;
    JFForest["bs.normalised"] = NA_REAL;
    JFForest["num.oob.predictions"] = 0;
    JFForest["confusion"] = confusionMatrix;
    return;
  }

  // compute and save overall misclassification error and class-wise misclassification error
  vector<double> misc = computeMisclassificationError(class_predictions, response_oob, num_classes);
  JFForest["misc.error.total"] = misc[num_classes];
  for (size_t c = 0; c < num_classes; ++c) {
    class_misclassification_errors[c] = misc[c];
  }
  JFForest["misc.error"] = class_misclassification_errors;

  // compute and save the Brier score error
  double brier_score = computeBrierScoreError(prob_predictions, response_oob, num_classes);
  JFForest["bs"] = brier_score;
  JFForest["bs.normalised"] = brier_score * (double) num_classes * (double) num_classes / (double) (num_classes - 1);
  JFForest["num.oob.predictions"] = class_predictions.size();

  // compute and save the confusion matrix
  vector<size_t> confusion = computeConfusionMatrix(class_predictions, response_oob, num_classes);
  for (size_t c1 = 0; c1 < num_classes; ++c1) {
    size_t row = c1 * num_classes;
    for (size_t c2 = 0; c2 < num_classes; ++c2) {
      confusionMatrix(c1, c2) = confusion[row + c2];
    }
  }
  JFForest["confusion"] = confusionMatrix;
}

// Survival

// entry_times is empty without left truncation, and the scores are only computed if available
void JFCppForestErrorSurvival(List& JFForest, const vector<double>& times, const vector<double>& ind, const vector<double>& unique_event_times,
                              const vector<size_t>& response_event_time_ids, const vector<double>& entry_times, bool scores_available) {
  // first compute Harrell's C-index
  const vector<double>& outcomes = computeOutcomes(JFForest["oob.predictions"]);
  JFForest["outcomes.oob"] = outcomes;
  JFForest["C.error"] = 1 - computeConcordanceIndex(outcomes, times, ind, entry_times);
  if (!scores_available) {
    saveUnavailableSurvivalScores(JFForest);
    return;
  }

  // compute IPCW weights and the censoring Kaplan-Meier estimators
  vector<double> censoring_before_event = as<vector<double>>(JFForest["censoring.before.event"]);
  vector<double> IPCW_weights = computeIPCW(ind, unique_event_times, response_event_time_ids,
    JFForest["censoring.oob"], times, {}, {}, censoring_before_event, entry_times);
  const NumericMatrix& censoring_km = KaplanMeier(as<NumericMatrix>(JFForest["oob.predictions"]));

  // compute Brier score and integrated Brier score
  vector<double> brier = computeBrierScore(times, IPCW_weights, unique_event_times, censoring_km);
  pair<double, double> ibs = computeIntegratedScore(brier, unique_event_times);

  // compute Kullback-Leibler score and integrated Kullback-Leibler score
  vector<double> kl = computeKLScore(times, IPCW_weights, unique_event_times, censoring_km);
  pair<double, double> ikl = computeIntegratedScore(kl, unique_event_times);

  JFForest["bs"] = scoresByTime(brier, unique_event_times.size());
  JFForest["kl"] = scoresByTime(kl, unique_event_times.size());
  JFForest["ibs"] = ibs.first;
  JFForest["ibs.normalised"] = ibs.second;
  JFForest["ikl"] = ikl.first;
  JFForest["ikl.normalised"] = ikl.second;
}

// for computing OOB errors for a survival forest when errors are not already saved, but predictions are computed

// [[Rcpp::export]]
List JFCppForestErrorSurvivalExternal(List& JFForest) {
  SurvivalForest* forest = ((XPtr<SurvivalForest>) JFForest["Forest"]).get();
  const Data& data = *forest->getData();
  const vector<double>& times = data.get_y_col(0);
  const vector<double>& ind = data.get_y_col(1);
  const vector<double> entry_times = survivalEntryTimes(data);
  vector<double> unique_event_times = eventTimesAtIDs(forest->getEventTimes(), forest->getTrueEventTimeIDs());
  vector<size_t> response_event_time_ids = computeResponseEventTimeIDs(unique_event_times, times);

  // first compute Harrell's C-index
  const vector<double>& outcomes = computeOutcomes(JFForest["oob.predictions"]);
  JFForest["outcomes.oob"] = outcomes;
  double c_error = 1 - computeConcordanceIndex(outcomes, times, ind, entry_times);

  // the scores are unavailable for left-truncated data without entries at time zero (the C-index is available)
  if (!survivalScoresAvailable(data, *forest)) {
    return List::create(
      Named("C.error") = c_error,
      Named("IBS.error") = NA_REAL,
      Named("normalised.IBS.error") = NA_REAL,
      Named("IKL.error") = NA_REAL,
      Named("normalised.IKL.error") = NA_REAL
    );
  }

  // now compute IPCW weights and Kaplan-Meier estimator for the censoring distribution
  vector<double> censoring_before_event = as<vector<double>>(JFForest["censoring.before.event"]);
  vector<double> IPCW_weights = computeIPCW(ind, unique_event_times, response_event_time_ids,
    JFForest["censoring.oob"], times, {}, {}, censoring_before_event, entry_times);
  const NumericMatrix& censoring_km = KaplanMeier(as<NumericMatrix>(JFForest["oob.predictions"]));

  // compute Brier score and integrated Brier score
  vector<double> brier = computeBrierScore(times, IPCW_weights, unique_event_times, censoring_km);
  pair<double, double> ibs = computeIntegratedScore(brier, unique_event_times);
  
  // compute Kullback-Leibler score and integrated Kullback-Leibler score
  vector<double> kl = computeKLScore(times, IPCW_weights, unique_event_times, censoring_km);
  pair<double, double> ikl = computeIntegratedScore(kl, unique_event_times);

  // create and return list of errors
  List result = List::create(
    Named("C.error") = c_error,
    Named("IBS.error") = ibs.first,
    Named("normalised.IBS.error") = ibs.second,
    Named("IKL.error") = ikl.first,
    Named("normalised.IKL.error") = ikl.second
  );

  return result;
}

// Computes and saves OOB errors when predictions were not requested during fitting.
// [[Rcpp::export]]
List JFCppForestErrorMultistateExternal(List& JFForest, NumericVector state_weights) {
  MultistateForest* forest = ((XPtr<MultistateForest>) JFForest["Forest"]).get();
  ensureObservationProbabilitiesEstimable(*forest->getData(), "OOB prediction errors");
  if (!forest->predictionsSaved()) {
    forest->computePredictionsCensoring();
  }
  ensureObservationCurvesAvailable(observationCurvesAvailable(*forest), "OOB prediction errors");

  MultistateScoreWeights score_weights = multistateScoreWeights(state_weights, forest->getData()->getNumberOfStates());
  MultistateScores scores = scoreMultistate(*forest->getData(), forest->getPositions(), forest->computeErrorPredictions(),
                                            score_weights, forest->isComponent());
  saveMultistateScores(JFForest, scores, forest->getEventTimes().size());
  return multistateErrorList(scores);
}

// computes the error based on a a new dataset, here we don't need to specify the type of forest beforehand
// [[Rcpp::export]]
List JFCppForestError(const List& JFForest, DataFrame df, NumericVector feature_indices,
                                 LogicalVector categorical, NumericVector unique, NumericVector response_indices) {
  // convert the input to C++ vectors
  vector<size_t> response_indices_cpp = as<vector<size_t>>(response_indices);
  vector<size_t> feature_indices_cpp = as<vector<size_t>>(feature_indices);
  vector<bool> categorical_cpp = as<vector<bool>>(categorical);
  vector<size_t> unique_cpp = as<vector<size_t>>(unique);

  // convert the new data to a suitable C++ Data object
  Data new_data = Data(df, response_indices_cpp, feature_indices_cpp, categorical_cpp, unique_cpp);
  size_t num_obs = new_data.getNumberOfObs();

  string type = as<string>(JFForest["tree.type"]);
  if (type == "Regression") {
    RegressionForest* forest = ((XPtr<RegressionForest>) JFForest["Forest"]).get();
    const vector<double>& predictions = forest->computePredictions(new_data);
    const vector<double>& response = new_data.get_y_col(0);
    return JFCppForestErrorRegression(predictions, response);
  }
  if (type == "Classification") {
    ClassificationForest* forest = ((XPtr<ClassificationForest>) JFForest["Forest"]).get();
    const pair<vector<double>, vector<double>>& predictions = forest->computePredictions(new_data, true);
    const vector<double>& response = new_data.get_y();

    size_t num_classes = as<size_t>(JFForest["num.classes"]);
    NumericVector class_misclassification_errors(num_classes);
    NumericMatrix confusionMatrix(num_classes, num_classes);

    // create list, compute and save the Brier Score error
    double brier_score = computeBrierScoreError(predictions.second, response, num_classes);
    List result = List::create(Named("BS.error") = brier_score,
                               Named("normalised.BS.error") = brier_score * (double) num_classes * (double) num_classes / (double) (num_classes - 1));

    // compute and save overall misclassification error and class-wise misclassification error
    vector<double> misc = computeMisclassificationError(predictions.first, response, num_classes);
    result["misclassification.error.total"] = misc[num_classes];
    for (size_t c = 0; c < num_classes; ++c) {
      class_misclassification_errors[c] = misc[c];
    }
    result["misclassification.error"] = class_misclassification_errors;

    // compute and save the confusion matrix
    vector<size_t> confusion = computeConfusionMatrix(predictions.first, response, num_classes);
    for (size_t c1 = 0; c1 < num_classes; ++c1) {
      size_t row = c1 * num_classes;
      for (size_t c2 = 0; c2 < num_classes; ++c2) {
        confusionMatrix(c1, c2) = confusion[row + c2];
      }
    }
    result["confusion.matrix"] = confusionMatrix;
    return result;
  }
  if (type == "Survival") {
    SurvivalForest* forest = ((XPtr<SurvivalForest>) JFForest["Forest"]).get();
    const vector<double>& all_unique_event_times = forest->getEventTimes();
    const vector<size_t>& true_event_time_ids = forest->getTrueEventTimeIDs();
    vector<double> unique_event_times = eventTimesAtIDs(all_unique_event_times, true_event_time_ids);
    size_t num_unique_event_times = all_unique_event_times.size();
    size_t num_true_event_times = unique_event_times.size();

    // check if predictions are saved, if not, the censoring KM estimators have to be computed in every leaf
    if (!forest->predictionsSaved()) {
      forest->computePredictionsCensoring();
    }

    // fetch data
    const vector<double>& times = new_data.get_y_col(0);
    const vector<double>& ind = new_data.get_y_col(1);
    const vector<double> entry_times = survivalEntryTimes(new_data);
    const vector<vector<double>>& predictions = forest->computePredictions(new_data, true, &times);

    // truncate the predictions to only include non-censored times
    vector<double> predictions_final = selectColumns(predictions[0], true_event_time_ids, num_unique_event_times);
    vector<double> censoring_final = selectColumns(predictions[1], true_event_time_ids, num_unique_event_times);

    // compute Harrell's C-index error
    const vector<double>& outcomes = computeOutcomes(predictions_final, num_true_event_times);
    List result = List::create(Named("C.error") = 1 - computeConcordanceIndex(outcomes, times, ind, entry_times));

    /*
      the scores weight the new observations by the probabilities of being under observation estimated from the
      training data, which are unavailable for left-truncated training data without entries at time zero
    */
    if (!survivalScoresAvailable(*forest->getData(), *forest)) {
      result["IBS.error"] = NA_REAL;
      result["normalised.IBS.error"] = NA_REAL;
      result["IKL.error"] = NA_REAL;
      result["normalised.IKL.error"] = NA_REAL;
      return result;
    }

    // compute the response event time ids based on the new data, the IPCW weights and the Kaplan-Meier
    // estimators of the predictions
    vector<size_t> response_event_time_ids_new_data = computeResponseEventTimeIDs(unique_event_times, times);
    vector<double> IPCW_weights = computeIPCWCpp(times, ind, unique_event_times,
      response_event_time_ids_new_data, censoring_final, {}, {}, {}, predictions[2], entry_times);
    vector<double> km_pred = KaplanMeier(predictions_final, times.size());

    // now compute the Brier score and integrated Brier score
    vector<double> brier = computeBrierScoreCpp(times, IPCW_weights, unique_event_times, km_pred);
    pair<double, double> ibs = computeIntegratedScore(brier, unique_event_times);

    // finally, compute the Kullback-Leibler score and integrated Kullback-Leibler score
    vector<double> kl = computeKLScoreCpp(times, IPCW_weights, unique_event_times, km_pred);
    pair<double, double> ikl = computeIntegratedScore(kl, unique_event_times);

    result["IBS.error"] = ibs.first;
    result["normalised.IBS.error"] = ibs.second;
    result["IKL.error"] = ikl.first;
    result["normalised.IKL.error"] = ikl.second;
    return result;
  }
  else {
    throw runtime_error("Type of forest not recognised");
  }
}

// computes errors on a new dataset specifically for multi-state forests
// [[Rcpp::export]]
List JFCppForestErrorMultistate(const List& JFForest, uint8_t max_response_length, uint8_t num_states,
                                List jump_data, DataFrame df_features, NumericVector feature_indices,
                                LogicalVector categorical, NumericVector unique, NumericVector state_weights) {
  MultistateForest* forest = ((XPtr<MultistateForest>) JFForest["Forest"]).get();
  num_states = forest->getData()->getNumberOfStates();

  if (!forest->predictionsSaved()) {
    forest->computePredictionsCensoring();
  }

  vector<size_t> feature_indices_cpp = as<vector<size_t>>(feature_indices);
  vector<bool> categorical_cpp = as<vector<bool>>(categorical);
  vector<size_t> unique_cpp = as<vector<size_t>>(unique);
  Data new_data(jump_data, max_response_length, num_states, df_features, feature_indices_cpp,
                categorical_cpp, unique_cpp);
  ensureObservationProbabilitiesEstimable(*forest->getData(), "Prediction errors");
  ensureObservationCurvesAvailable(observationCurvesAvailable(*forest), "Prediction errors");

  // score on the fitted forest's grids, including any thinning used at fit time
  MultistatePositions new_positions(new_data, forest->getGrid());
  MultistateScoreWeights score_weights = multistateScoreWeights(state_weights, num_states);

  /*
    Aggregate only the occupation and full-grid censoring curves used by scoring. The public prediction route would
    otherwise materialise N*T*S*S Nelson--Aalen matrices and then immediately discard them after the product integral.
  */
  vector<vector<double>> error_predictions = forest->computeErrorPredictions(new_data);
  ensureFiniteOccupationProbabilities(error_predictions[0]);
  return multistateErrorList(scoreMultistate(new_data, new_positions, error_predictions, score_weights,
                                             forest->isComponent()));
}

// computes VIMP for a specific feature after the forest is grown
static double forestVIMPFeature(const List& JFForest, CharacterVector feature_name, int feature_seed, CharacterVector method,
                                CharacterVector loss) {
  string type = as<string>(JFForest["tree.type"]);
  string method_cpp = as<string>(method);
  string loss_cpp = as<string>(loss);

  // translate from feature name to feature index
  string feature_name_cpp = as<string>(feature_name);

  if (type == "Regression") {
    RegressionForest* forest = ((XPtr<RegressionForest>) JFForest["Forest"]).get();
    size_t feature = forest->getData()->getFeatureID(feature_name_cpp);
    if (loss_cpp == "default") {
      loss_cpp = "mse";
    }

    // check validity of loss function
    vector<string> valid_loss_functions = {"mse"};
    if (find(valid_loss_functions.begin(), valid_loss_functions.end(), loss_cpp) == valid_loss_functions.end()) {
      throw runtime_error("Invalid loss function, only 'mse' is implemented so far");
    }

    if (method_cpp == "permute") {
      return forest->computeVIMPPermute(feature, feature_seed);
    } else if (method_cpp == "random") {
      return forest->computeVIMPRandom(feature, feature_seed);
    } else {
      throw runtime_error("Type of VIMP computation method not recognised, use 'permute' or 'random'");
    }
  }
  if (type == "Classification") {
    ClassificationForest* forest = ((XPtr<ClassificationForest>) JFForest["Forest"]).get();
    size_t feature = forest->getData()->getFeatureID(feature_name_cpp);
    if (loss_cpp == "default") {
      loss_cpp = "misc";
    }

    // check validity of loss function
    vector<string> valid_loss_functions = {"brier", "misc"};
    if (find(valid_loss_functions.begin(), valid_loss_functions.end(), loss_cpp) == valid_loss_functions.end()) {
      throw runtime_error("Invalid loss function, please choose between 'brier' or 'misc'");
    }

    vector<double> vimp;
    if (method_cpp == "permute") {
      vimp = forest->computeVIMPPermute(feature, feature_seed, loss_cpp);
    } else if (method_cpp == "random") {
      vimp = forest->computeVIMPRandom(feature, feature_seed, loss_cpp);
    } else {
      throw runtime_error("Type of VIMP computation method not recognised, use 'permute' or 'random'");
    }
    return vimp.back();
  }
  if (type == "Survival") {
    SurvivalForest* forest = ((XPtr<SurvivalForest>) JFForest["Forest"]).get();
    size_t feature = forest->getData()->getFeatureID(feature_name_cpp);
    if (loss_cpp == "default") {
      loss_cpp = "concordance";
    }

    // check validity of loss function
    vector<string> valid_loss_functions = {"brier", "concordance", "kl"};
    if (find(valid_loss_functions.begin(), valid_loss_functions.end(), loss_cpp) == valid_loss_functions.end()) {
      throw runtime_error("Invalid loss function, please choose between 'brier', 'concordance', or 'kl'");
    }

    // the probability scores of left-truncated data need the probabilities of being under observation
    if (loss_cpp != "concordance" && forest->getData()->isLeftTruncated()) {
      if (!forest->predictionsSaved()) {
        forest->computePredictionsCensoring();
      }
      ensureSurvivalScoresAvailable(survivalScoresAvailable(*forest->getData(), *forest), "Variable importance measures");
    }
    
    if (method_cpp == "permute") {
      return forest->computeVIMPPermute(feature, feature_seed, loss_cpp);
    } else if (method_cpp == "random") {
      return forest->computeVIMPRandom(feature, feature_seed, loss_cpp);
    } else {
      throw runtime_error("Type of VIMP computation method not recognised, use 'permute' or 'random'");
    }
  }
  if (type == "Multi-state") {
    MultistateForest* forest = ((XPtr<MultistateForest>) JFForest["Forest"]).get();
    ensureObservationProbabilitiesEstimable(*forest->getData(), "Variable importance measures");
    if (!forest->predictionsSaved()) {
      forest->computePredictionsCensoring();
    }
    ensureObservationCurvesAvailable(observationCurvesAvailable(*forest), "Variable importance measures");
    size_t feature = forest->getData()->getFeatureID(feature_name_cpp);
    if (loss_cpp == "default") {
      loss_cpp = "brier";
    }
    vector<string> valid_loss_functions = {"brier", "kl", "spherical"};
    if (find(valid_loss_functions.begin(), valid_loss_functions.end(), loss_cpp) == valid_loss_functions.end()) {
      throw runtime_error("Invalid loss function, please choose between 'brier', 'kl', or 'spherical'");
    }
    const size_t num_states = forest->getData()->getNumberOfStates();
    // VIMP uses the same loss-specific defaults as the ordinary multi-state error calculation
    vector<double> state_weights(num_states, loss_cpp == "kl" ? 1.0 : 1.0 / static_cast<double>(num_states));
    if (method_cpp == "permute") {
      return forest->computeVIMPPermute(feature, feature_seed, loss_cpp, state_weights);
    } else if (method_cpp == "random") {
      return forest->computeVIMPRandom(feature, feature_seed, loss_cpp, state_weights);
    } else {
      throw runtime_error("Type of VIMP computation method not recognised, use 'permute' or 'random'");
    }
  }
  throw runtime_error("Type of forest not recognised");
}

/*
  the importance is computed tree by tree from the leaf curves, which a component-aggregated forest computes from its leaf
  memberships for the call and releases afterwards
*/
// [[Rcpp::export]]
double JFCppForestVIMPFeature(const List& JFForest, CharacterVector feature_name, int feature_seed, CharacterVector method, CharacterVector loss) {
  ComponentLeafEstimatorRelease release(JFForest);
  return forestVIMPFeature(JFForest, feature_name, feature_seed, method, loss);
}

// computes and returns VIMP values for every variable (set seed for reproducibility)
// [[Rcpp::export]]
List JFCppForestVIMP(const List& JFForest, int seed, CharacterVector method, CharacterVector loss) {
  ComponentLeafEstimatorRelease release(JFForest);
  mt19937 random_number_generator(seed);
  Forest* forest = ((XPtr<Forest>) JFForest["Forest"]).get();
  size_t num_features = forest->getData()->getNumberOfFeatures();
  vector<string> feature_names = forest->getData()->getFeatureNames();

  // for generating feature specific seeds in VIMP computations
  uniform_int_distribution<int> compute_feature_seed(0, numeric_limits<int>::max());

  List VIMP;
  for (size_t i = 0; i < num_features; ++i) {
    int feature_seed = compute_feature_seed(random_number_generator);
    VIMP[feature_names[i]] = forestVIMPFeature(JFForest, feature_names[i], feature_seed, method, loss);
  }
  
  return VIMP;
}

// returns a list of the full tree table to be printed if the user wishes

// [[Rcpp::export]]
List getTreeTable(SEXP tree_sexp) {
  Tree* tree = ((XPtr<Tree>) tree_sexp).get();
  List table = List::create(
    Named("left.daughters") = tree->getLeftDaughters(),
    Named("feature.IDs") = tree->getFeatureIDs(),
    Named("thresholds") = tree->getThresholds(),
    Named("categorical") = tree->getData()->getCategorical(),
    Named("depths") = tree->getDepths()
  );
  return(table);
}

/*
  returns the source of the initial distribution of every node in a fitted multi-state tree (one-based node order as in
  getTreeTable): 0 internal node, 1 estimated from the leaf's entries at time zero, 2 nearest ancestor, 3 supplied,
  4 unavailable. Used for diagnostics and tests
*/
// [[Rcpp::export]]
IntegerVector getMultistateInitialSources(SEXP tree_sexp) {
  MultistateTree* tree = ((XPtr<MultistateTree>) tree_sexp).get();
  const vector<uint8_t>& sources = tree->getInitSources();
  return IntegerVector(sources.begin(), sources.end());
}

// one-based estimation (holdout) indices of an honest standalone multi-state tree, mirroring JFCppTreeMultistate (tests only)
// [[Rcpp::export]]
IntegerVector testHonestTreePartition(size_t num_obs, unsigned int seed) {
  vector<size_t> indices(num_obs);
  for (size_t i = 0; i < num_obs; ++i) {
    indices[i] = i;
  }
  mt19937 rng(seed + 1);
  pair<vector<size_t>, vector<size_t>> partition = partitionHonesty(indices, rng);
  IntegerVector holdout(partition.second.size());
  for (size_t i = 0; i < partition.second.size(); ++i) {
    holdout[i] = static_cast<int>(partition.second[i] + 1);
  }
  return holdout;
}

/*
  tests only: the observation-probability curve (the leaf curve used by the multi-state error weights) of the sample
  given by the one-based indices, which may repeat, on the censoring grid of a standalone tree fitted to the data
*/
// [[Rcpp::export]]
List testObservationProbabilityCurve(List jump_data, uint8_t max_response_length, uint8_t num_states, DataFrame df_features,
                                     NumericVector feature_indices, LogicalVector categorical, NumericVector unique,
                                     IntegerVector indices, size_t num_event_times) {
  vector<size_t> feature_indices_cpp = as<vector<size_t>>(feature_indices);
  vector<bool> categorical_cpp = as<vector<bool>>(categorical);
  vector<size_t> unique_cpp = as<vector<size_t>>(unique);
  Data data(jump_data, max_response_length, num_states, df_features, feature_indices_cpp, categorical_cpp, unique_cpp);

  // the grids and positions a tree or forest fitted to these data would use
  auto grid = make_shared<const MultistateGrid>(data, num_event_times);
  MultistatePositions positions(data, grid);
  vector<size_t> indices_cpp(indices.size());
  for (R_xlen_t i = 0; i < indices.size(); ++i) {
    if (indices[i] < 1 || static_cast<size_t>(indices[i]) > data.getNumberOfObs()) {
      throw runtime_error("Index out of range");
    }
    indices_cpp[i] = static_cast<size_t>(indices[i] - 1);
  }
  bool has_zero_entries = false;
  vector<double> curve = observationProbabilityCurve(data, positions, indices_cpp, has_zero_entries);
  return List::create(
    Named("censoring.times") = grid->censoring_times,
    Named("curve") = curve,
    Named("has.zero.entries") = has_zero_entries
  );
}

/*
  tests only: for every training observation and tree of a multi-state forest, the leaf curve (on the censoring grid)
  used by the error weights, whether the observation is OOB and whether the leaf has an initial distribution
*/
// [[Rcpp::export]]
List testForestObservationCurves(const List& JFForest) {
  MultistateForest* forest = ((XPtr<MultistateForest>) JFForest["Forest"]).get();
  ComponentLeafEstimatorRelease release(JFForest);
  forest->prepareLeafEstimators();
  if (!forest->predictionsSaved()) {
    forest->computePredictionsCensoring();
  }
  const size_t num_obs = forest->getData()->getNumberOfObs();
  const vector<unique_ptr<Tree>>& trees = forest->getTrees();
  const size_t num_trees = trees.size();
  const size_t num_censoring_times = forest->getCensoringTimes().size();
  const vector<vector<bool>>& oob = forest->getOOBIndices();
  NumericVector curves(num_obs * num_trees * num_censoring_times);
  LogicalMatrix is_oob(num_obs, num_trees);
  LogicalMatrix init_available(num_obs, num_trees);
  for (size_t j = 0; j < num_trees; ++j) {
    MultistateTree* tree = static_cast<MultistateTree*>(trees[j].get());
    for (size_t i = 0; i < num_obs; ++i) {
      const size_t leaf_id = tree->predictionLeafID(i);
      const vector<double>& curve = tree->getKMCensoringFull()[leaf_id];
      for (size_t t = 0; t < num_censoring_times; ++t) {
        curves[i + num_obs * (j + num_trees * t)] = curve[t];   // column-major array [obs, tree, time]
      }
      is_oob(i, j) = oob[j][i];
      init_available(i, j) = !std::isnan(tree->getInitDist()[leaf_id][0]);
    }
  }
  curves.attr("dim") = IntegerVector::create(num_obs, num_trees, num_censoring_times);

  // the leaf occupation probabilities of every observation and tree, as an array [obs, tree, time, state]
  const size_t num_states = forest->getData()->getNumberOfStates();
  const size_t num_event_times = forest->getEventTimes().size();
  NumericVector occupation(num_obs * num_trees * num_event_times * num_states);
  for (size_t j = 0; j < num_trees; ++j) {
    MultistateTree* tree = static_cast<MultistateTree*>(trees[j].get());
    for (size_t i = 0; i < num_obs; ++i) {
      const size_t leaf_id = tree->predictionLeafID(i);
      vector<double> leaf_occupation = occupationProbabilitiesCpp(tree->getNA()[leaf_id], tree->getInitDist()[leaf_id], num_states, 1);
      for (size_t t = 0; t < num_event_times; ++t) {
        for (size_t state = 0; state < num_states; ++state) {
          occupation[i + num_obs * (j + num_trees * (t + num_event_times * state))] = leaf_occupation[t * num_states + state];
        }
      }
    }
  }
  occupation.attr("dim") = IntegerVector::create(num_obs, num_trees, num_event_times, num_states);
  return List::create(
    Named("curves") = curves,
    Named("oob") = is_oob,
    Named("init.available") = init_available,
    Named("occupation") = occupation,
    Named("censoring.times") = forest->getCensoringTimes()
  );
}

// tests only: the VIMP contribution of every tree and whether the tree can score, as averaged by jfforest.vimp
// [[Rcpp::export]]
List testForestVIMPTrees(const List& JFForest, CharacterVector feature_name, int feature_seed, CharacterVector method,
                         CharacterVector loss) {
  MultistateForest* forest = ((XPtr<MultistateForest>) JFForest["Forest"]).get();
  ComponentLeafEstimatorRelease release(JFForest);
  const size_t num_states = forest->getData()->getNumberOfStates();
  const size_t feature = forest->getData()->getFeatureID(as<string>(feature_name));
  string loss_cpp = as<string>(loss);
  vector<double> state_weights(num_states, loss_cpp == "kl" ? 1.0 : 1.0 / static_cast<double>(num_states));
  vector<double> tree_vimp;
  vector<unsigned char> tree_valid;
  if (as<string>(method) == "permute") {
    forest->computeVIMPTreesPermute(feature, feature_seed, loss_cpp, state_weights, tree_vimp, tree_valid);
  } else {
    forest->computeVIMPTreesRandom(feature, feature_seed, loss_cpp, state_weights, tree_vimp, tree_valid);
  }
  return List::create(Named("vimp") = tree_vimp, Named("valid") = vector<bool>(tree_valid.begin(), tree_valid.end()));
}

// tests only: the unperturbed OOB score of every tree used as the VIMP baseline (zero for trees which cannot score)
// [[Rcpp::export]]
NumericVector testForestVIMPBaseline(const List& JFForest, CharacterVector loss) {
  MultistateForest* forest = ((XPtr<MultistateForest>) JFForest["Forest"]).get();
  ComponentLeafEstimatorRelease release(JFForest);
  const size_t num_states = forest->getData()->getNumberOfStates();
  string loss_cpp = as<string>(loss);
  vector<double> state_weights(num_states, loss_cpp == "kl" ? 1.0 : 1.0 / static_cast<double>(num_states));
  return wrap(forest->testVIMPBaselineScores(loss_cpp, state_weights));
}

// returns the size of the node in the tree belonging to x (for testing normality)
// [[Rcpp::export]]
int getNodeSize(const List& JFTree, const NumericVector& x) {
  Tree* tree = ((XPtr<Tree>) JFTree["Tree"]).get();
  vector<double> covariate = as<vector<double>>(x);
  return tree->nodeSize(covariate);
}


// Temporary until the variance estimators are directly implemented in each terminal node
// Return averaged *individual-leaf* NA variance curves. Requires without-
// replacement, non-honest trees, continuous untied events and an unthinned grid.
// Forest scaling is deliberately left to the R caller.
// [[Rcpp::export]]
List JFCppForestLeafVarianceMultistate(
    const List& JFForest, DataFrame df, NumericVector feature_indices,
    LogicalVector categorical, NumericVector unique, IntegerVector event_ids,
    IntegerMatrix transitions) {
  if (as<bool>(JFForest["sampling.type"]) || as<bool>(JFForest["honest"]))
    stop("Leaf NA variance currently requires non-honest sampling without replacement");
  XPtr<MultistateForest> forest(JFForest["Forest"]);
  if (!forest.get()) stop("Forest pointer is unavailable; refit the forest");
  // a component-aggregated forest computes its leaf estimators for the call
  ComponentLeafEstimatorRelease release(JFForest);
  forest->prepareLeafEstimators();
  Data new_data(df, vector<size_t>(), as<vector<size_t>>(feature_indices),
                as<vector<bool>>(categorical), as<vector<size_t>>(unique));
  const auto& trees = forest->getTrees();
  const size_t B = trees.size(), P = new_data.getNumberOfObs();
  const size_t K = event_ids.size(), J = transitions.nrow();
  const size_t S = forest->getData()->getNumberOfStates(), dim = S*S;
  const size_t T = forest->getNumUniqueEventTimes();
  if (!B || !P || !K || !J || transitions.ncol()!=2)
    stop("Nonempty trees, profiles, event indices and transitions are required");
  for (size_t k=0; k<K; ++k) {
    if (event_ids[k]==NA_INTEGER || event_ids[k]<1 || size_t(event_ids[k])>T ||
        (k && event_ids[k]<event_ids[k-1])) stop("Invalid event indices");
  }
  vector<size_t> entries(J);
  for (size_t j=0; j<J; ++j) {
    int from=transitions(j,0), to=transitions(j,1);
    if (from<1 || to<1 || size_t(from)>S || size_t(to)>S || from==to)
      stop("Transitions must be off-diagonal state pairs");
    entries[j]=size_t(from-1)*S+size_t(to-1);
  }
  NumericVector A(K*J*P), mean_Q(K*J*P);
  IntegerVector shape=IntegerVector::create(K,J,P);
  A.attr("dim")=shape; mean_Q.attr("dim")=shape;
  NumericMatrix leaf_ids(B,P), leaf_sizes(B,P);
  for (size_t b=0; b<B; ++b) {
    checkUserInterrupt();
    auto* tree=static_cast<MultistateTree*>(trees[b].get());
    // Cache by reached leaf within a tree: many profiles share mixed leaves.
    std::map<size_t, vector<size_t>> reached;
    for (size_t p=0; p<P; ++p) {
      const size_t leaf=tree->predictionLeafID(new_data,p);
      reached[leaf].push_back(p);
      leaf_ids(b,p)=leaf+1;
      leaf_sizes(b,p)=tree->nodeSize(new_data.get_x_row(p));
    }
    for (const auto& item: reached) {
      const auto& na=tree->getNA()[item.first];
      if (na.size()!=T*dim) stop("Unexpected leaf NA grid");
      vector<double> leaf_Q(K*J,0.0);
      for (size_t j=0; j<J; ++j) {
        double previous=0.0, q=0.0;
        size_t u=0;
        for (size_t k=0; k<K; ++k) {
          const size_t last=event_ids[k]-1;
          for (; u<=last; ++u) {
            const double current=na[u*dim+entries[j]];
            const double jump=current-previous;
            if (!std::isfinite(current) || jump < -1e-10)
              stop("Nonfinite or decreasing leaf cumulative rate");
            if (jump>0) q+=jump*jump;
            previous=current;
          }
          leaf_Q[k+K*j]=q;
        }
      }
      for (size_t p: item.second) {
        for (size_t j=0; j<J; ++j) {
          for (size_t k=0; k<K; ++k) {
            const size_t out=k+K*(j+J*p);
            A[out]+=na[size_t(event_ids[k]-1)*dim+entries[j]]/B;
            mean_Q[out]+=leaf_Q[k+K*j]/B;
          }
        }
      }
    }
  }
  return List::create(Named("A")=A, Named("mean_leaf_Q")=mean_Q,
                      Named("leaf_ids")=leaf_ids, Named("leaf_sizes")=leaf_sizes);
}

// component aggregation: forest weights and leaf memberships
//--------------------------------------------------------------------------------------

namespace {
// the survival or multi-state forest of a fitted forest list, which must keep its leaf memberships
Forest* componentForest(const List& JFForest, const string& what) {
  const string type = as<string>(JFForest["tree.type"]);
  Forest* forest = nullptr;
  if (type == "Survival") {
    forest = ((XPtr<SurvivalForest>) JFForest["Forest"]).get();
  } else if (type == "Multi-state") {
    forest = ((XPtr<MultistateForest>) JFForest["Forest"]).get();
  } else {
    throw runtime_error(what + " are only available for survival and multi-state forests");
  }
  if (forest == nullptr) {
    throw runtime_error("The forest is unavailable; refit the forest");
  }
  if (!forest->isComponent()) {
    throw runtime_error(what + " need a forest fitted with aggregation = \"component\", whose trees keep their leaf "
                        "memberships");
  }
  return forest;
}

/*
  the forest weights of num_queries observations as triplets (query, training observation, weight), one-based and sorted
  by query and training observation; leaf_id(tree, query) routes a query through a tree. With oob, only the trees in
  which the (training) query is OOB are used
*/
template <typename LeafID>
List forestWeightTriplets(Forest& forest, size_t num_queries, bool oob, LeafID leaf_id) {
  const vector<unique_ptr<Tree>>& trees = forest.getTrees();
  const vector<vector<bool>>& oob_indices = forest.getOOBIndices();
  const size_t num_trees = trees.size();
  ComponentWeights weights;
  weights.prepare(forest.getData()->getNumberOfObs());
  vector<pair<const Tree*, size_t>> nodes;
  nodes.reserve(num_trees);
  vector<int> rows;
  vector<int> observations;
  vector<double> values;
  vector<uint32_t> sorted;
  for (size_t i = 0; i < num_queries; ++i) {
    if (i % 1000 == 0) {
      checkUserInterrupt();
    }
    nodes.clear();
    for (size_t j = 0; j < num_trees; ++j) {
      if (!oob || oob_indices[j][i]) {
        nodes.emplace_back(trees[j].get(), leaf_id(*trees[j], i));
      }
    }
    collectComponentWeights(nodes, weights);
    sorted.assign(weights.touched.begin(), weights.touched.end());
    sort(sorted.begin(), sorted.end());
    for (uint32_t observation : sorted) {
      rows.push_back(static_cast<int>(i + 1));
      observations.push_back(static_cast<int>(observation + 1));
      values.push_back(static_cast<double>(weights.units[observation]) / static_cast<double>(weights.total));
    }
  }
  return List::create(Named("row") = rows, Named("observation") = observations, Named("weight") = values);
}
}

/*
  the forest weights of the training observations (OOB or of all trees) of a component-aggregated survival or multi-state
  forest, as triplets (see forestWeightTriplets)
*/
// [[Rcpp::export]]
List JFCppForestWeightsTraining(const List& JFForest, bool oob) {
  Forest* forest = componentForest(JFForest, "Forest weights");
  const size_t num_obs = forest->getData()->getNumberOfObs();
  return forestWeightTriplets(*forest, num_obs, oob, [](Tree& tree, size_t i) {
    return tree.predictionLeafID(i);
  });
}

// the forest weights of new observations (all trees) of a component-aggregated forest
// [[Rcpp::export]]
List JFCppForestWeights(const List& JFForest, DataFrame df, NumericVector feature_indices, LogicalVector categorical,
                        NumericVector unique) {
  Forest* forest = componentForest(JFForest, "Forest weights");
  Data new_data(df, vector<size_t>(), as<vector<size_t>>(feature_indices), as<vector<bool>>(categorical),
                as<vector<size_t>>(unique));
  return forestWeightTriplets(*forest, new_data.getNumberOfObs(), false, [&new_data](Tree& tree, size_t i) {
    return tree.predictionLeafID(new_data, i);
  });
}

/*
  tests only: the leaf memberships of every tree of a component-aggregated forest. For each tree, members holds the
  one-based training observations of its estimation sample in depth-first leaf order (with bootstrap multiplicities), and
  the estimation sample of node k (zero-based, as in getTreeTable) is members[begin[k] + 1, ..., end[k]] in R;
  zero.entry.node[k] is the zero-based nearest node at or above k with an entry at time zero (-1 if none), and oob
  tells which training observations are out of bag
*/
// [[Rcpp::export]]
List testForestMembers(const List& JFForest) {
  Forest* forest = componentForest(JFForest, "Leaf memberships");
  const vector<unique_ptr<Tree>>& trees = forest->getTrees();
  const vector<vector<bool>>& oob_indices = forest->getOOBIndices();
  List result(trees.size());
  for (size_t j = 0; j < trees.size(); ++j) {
    const Tree& tree = *trees[j];
    const size_t num_nodes = tree.getNumberOfNodes();
    const vector<uint32_t>& members = tree.getMembers();
    IntegerVector members_R(members.size());
    for (size_t k = 0; k < members.size(); ++k) {
      members_R[k] = static_cast<int>(members[k] + 1);
    }
    IntegerVector begin(num_nodes);
    IntegerVector end(num_nodes);
    IntegerVector zero_entry_node(num_nodes);
    IntegerVector left_daughters(num_nodes);
    for (size_t node = 0; node < num_nodes; ++node) {
      begin[node] = static_cast<int>(tree.memberBegin(node));
      end[node] = static_cast<int>(tree.memberEnd(node));
      const uint32_t ancestor = tree.zeroEntryNode(node);
      zero_entry_node[node] = ancestor == Tree::noNode() ? -1 : static_cast<int>(ancestor);
      left_daughters[node] = static_cast<int>(tree.getLeftDaughters()[node]);
    }
    LogicalVector oob(oob_indices[j].size());
    for (size_t i = 0; i < oob_indices[j].size(); ++i) {
      oob[i] = oob_indices[j][i];
    }
    result[j] = List::create(Named("members") = members_R, Named("begin") = begin, Named("end") = end,
                             Named("zero.entry.node") = zero_entry_node, Named("left.daughters") = left_daughters,
                             Named("oob") = oob);
  }
  return result;
}

// tests only: the zero-based leaf of every training observation in every tree of a forest (observations by trees)
// [[Rcpp::export]]
IntegerMatrix testForestLeafIDs(const List& JFForest) {
  const string type = as<string>(JFForest["tree.type"]);
  Forest* forest = nullptr;
  if (type == "Survival") {
    forest = ((XPtr<SurvivalForest>) JFForest["Forest"]).get();
  } else if (type == "Multi-state") {
    forest = ((XPtr<MultistateForest>) JFForest["Forest"]).get();
  } else {
    throw runtime_error("Leaf IDs are only available for survival and multi-state forests");
  }
  const vector<unique_ptr<Tree>>& trees = forest->getTrees();
  const size_t num_obs = forest->getData()->getNumberOfObs();
  IntegerMatrix result(num_obs, trees.size());
  for (size_t j = 0; j < trees.size(); ++j) {
    for (size_t i = 0; i < num_obs; ++i) {
      result(i, j) = static_cast<int>(trees[j]->predictionLeafID(i));
    }
  }
  return result;
}

