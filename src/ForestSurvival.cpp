#include "ForestSurvival.h"

#include <cmath>
#include <limits>

namespace {
/*
  with left truncation, a leaf curve (the estimated probability of being under observation) is unavailable (NaN) at
  the times at which neither the leaf nor an ancestor can estimate it, and it is then left out of the forest average.
  A time at which every curve is unavailable has an unavailable (NaN) average, which gives zero error weights
*/
void addAvailableCurve(const vector<double>& curve, vector<double>& sums, vector<size_t>& counts) {
    for (size_t t = 0; t < curve.size(); ++t) {
        if (!std::isnan(curve[t])) {
            sums[t] += curve[t];
            ++counts[t];
        }
    }
}

double availableAverage(double sum, size_t count) {
    return count > 0 ? sum / count : numeric_limits<double>::quiet_NaN();
}

vector<double> eventTimesAtIDs(const vector<double>& event_times, const vector<size_t>& ids) {
    vector<double> selected_event_times;
    selected_event_times.reserve(ids.size());
    for (size_t id : ids) {
        selected_event_times.push_back(event_times[id]);
    }
    return selected_event_times;
}

/*
  the integrated Brier or Kullback-Leibler score of the OOB observations of a tree. With left truncation (entry_times
  given), the censoring curves are the estimated probabilities of being under observation, and an observation has no
  weight at the times before its entry. The weights use the leave-one-tree-out average loo of the observation's
  censoring curves (see LeaveOneTreeOutCurves in helper.h), given the value in its original leaf of this tree: the
  curve leaf_h[censoring_cache_ids[i]] at the score times and endpoint_h[i] = H(T-) (see prepareVIMPObservationCurves),
  so they do not depend on the leaves the observations are predicted from
*/
double computeVIMPProbabilityLoss(const SurvivalTree& tree, const vector<size_t>& prediction_leaf_ids,
                                  const vector<size_t>& censoring_cache_ids, const vector<vector<double>>& leaf_h,
                                  const vector<double>& endpoint_h, const vector<size_t>& observation_ids,
                                  const double* times, const double* ind, const vector<double>& score_times,
                                  const vector<size_t>& score_time_ids, string error_type,
                                  const LeaveOneTreeOutCurves& loo, const Data* entry_data = nullptr) {
    size_t num_obs = observation_ids.size();
    size_t num_score_times = score_times.size();
    const vector<vector<double>>& survival_probabilities = tree.getSurvivalProbabilities();
    vector<double> score(num_score_times, 0);

    // compute the score directly from the leaf estimators to avoid materialising
    // one prediction and censoring matrix for every tree and feature
    for (size_t i = 0; i < num_obs; ++i) {
        size_t obs_id = observation_ids[i];
        double time = times[obs_id];
        double indicator = ind[obs_id];
        const vector<double>& survival = survival_probabilities[prediction_leaf_ids[i]];
        const vector<double>& censoring = leaf_h[censoring_cache_ids[i]];

        double censoring_before_event = endpoint_h[i];
        // the endpoint value H(T-) is only used after an observed event
        if (indicator == 1) {
            censoring_before_event = loo.leaveOutEndpoint(obs_id, censoring_before_event);
        }

        const double entry_time = entry_data == nullptr ? 0 : entry_data->getSurvivalEntryTime(obs_id);
        for (size_t t = 0; t < num_score_times; ++t) {
            if (entry_data != nullptr && score_times[t] < entry_time) {
                continue;
            }
            double weight = 0;
            if (time <= score_times[t] && indicator == 1) {
                if (censoring_before_event > 0) {
                    weight = 1 / (num_obs * censoring_before_event);
                }
            } else if (time > score_times[t]) {
                double censoring_at_time = loo.leaveOut(obs_id, t, censoring[t]);
                if (censoring_at_time > 0) {
                    weight = 1 / (num_obs * censoring_at_time);
                }
            }

            double probability = survival[score_time_ids[t]];
            if (error_type == "brier") {
                double residual = time <= score_times[t] ? probability : 1 - probability;
                score[t] += residual * residual * weight;
            } else if (weight > 0) {
                probability = probabilityForLogScore(probability);
                score[t] -= (time <= score_times[t] ? log1p(-probability) : log(probability)) * weight;
            }
        }
    }
    return computeIntegratedScore(score, score_times).second;
}
}

// constructor for survival forests
//--------------------------------------------------------------------------------------

SurvivalForest::SurvivalForest(vector<double> unique_event_times, vector<size_t> response_event_time_ids,
                               vector<size_t> true_event_time_ids, vector<double> censoring_times, bool save_predictions,
                               bool component_aggregation) :
    unique_event_times {std::move(unique_event_times)}, response_event_time_ids {std::move(response_event_time_ids)},
    true_event_time_ids {std::move(true_event_time_ids)}, censoring_times {std::move(censoring_times)} {
        this->num_unique_event_times = this->unique_event_times.size();
        this->save_predictions = save_predictions;
        this->component_aggregation = component_aggregation;
}

// functions for growing survival forests
//--------------------------------------------------------------------------------------

// grows a survival forest using multithreading via OpenMP
void SurvivalForest::grow() {
    if (ntrees == 0) {
        throw runtime_error("The number of trees must be at least one");
    }
    if (min_node_size == 0) {
        throw runtime_error("The minimal node size must be at least one");
    }
    const vector<bool>& categorical = data->getCategorical();
    vector<size_t> unique_values = data->getUniqueValues();
    for (size_t i = 0; i < categorical.size(); ++i) {
        if (categorical[i] && unique_values[i] > 63) {
            throw runtime_error("Categorical features with more than 63 values are not supported");
        }
    }

    size_t n = data->getNumberOfObs();
    
    // create vector of indices from 1 to n
    vector<size_t> global_indices(n);
    for (size_t i = 0; i < n; ++i) {
        global_indices[i] = i;
    }

    trees.resize(ntrees);
    oob_indices.resize(ntrees);
    clearVIMPCache();

    // create pointers to construct the trees
    shared_ptr<vector<double>> unique_event_times = make_shared<vector<double>>(this->unique_event_times);
    shared_ptr<vector<size_t>> response_event_time_ids = make_shared<vector<size_t>>(this->response_event_time_ids);
    shared_ptr<vector<size_t>> true_event_time_ids = make_shared<vector<size_t>>(this->true_event_time_ids);
    shared_ptr<vector<double>> censoring_times = make_shared<vector<double>>(this->censoring_times);
    shared_ptr<vector<size_t>> removal_time_ids = make_shared<vector<size_t>>(
      computeRemovalTimeIDs(*data, this->unique_event_times, this->response_event_time_ids));
    // the positions of left-truncated data on the grids, shared by all trees (nothing is needed without truncation)
    shared_ptr<const SurvivalEntryPositions> entry_positions;
    if (data->isLeftTruncated()) {
        entry_positions = make_shared<const SurvivalEntryPositions>(*data, this->unique_event_times,
                                                                    this->response_event_time_ids, this->censoring_times);
    }

    /*
      component aggregation keeps the positions of the training data, from which the forest-weighted estimators are
      computed (the censoring-grid positions are needed without left truncation as well). The trees keep their leaf
      memberships instead of leaf curves
    */
    this->removal_time_ids.reset();
    this->entry_positions.reset();
    this->component_positions.reset();
    event_censoring_ids.clear();
    if (component_aggregation) {
        this->removal_time_ids = removal_time_ids;
        this->entry_positions = entry_positions;
        this->component_positions = entry_positions != nullptr ? entry_positions :
            make_shared<const SurvivalEntryPositions>(*data, this->unique_event_times, this->response_event_time_ids,
                                                      this->censoring_times);
        event_censoring_ids.assign(num_unique_event_times, this->censoring_times.size());
        for (size_t t = 0; t < num_unique_event_times; ++t) {
            auto it = upper_bound(this->censoring_times.begin(), this->censoring_times.end(), this->unique_event_times[t]);
            if (it != this->censoring_times.begin()) {
                event_censoring_ids[t] = static_cast<size_t>(distance(this->censoring_times.begin(), it) - 1);
            }
        }
    }
    const bool tree_save_predictions = save_predictions && !component_aggregation;
    const bool store_members = component_aggregation;

    size_t n_threads = this->nworkers;
    Rcout << "Growing forest using " << n_threads << " threads" << endl;
    vector<string> tree_errors(ntrees);

    // use OpenMP for parallel tree growing
    #pragma omp parallel for schedule(dynamic) num_threads(this->nworkers)
    for (size_t i = 0; i < ntrees; ++i) {
      try {
        // give each thread its own random number generator to prevent races
        mt19937 local_rng(seed + i);
        unique_ptr<SurvivalTree> tree;

        vector<size_t> bootstrap_indices;
        // bootstrap
        if (!honest) {
            size_t subsample_size = floor(sample_rate * n);
            bootstrap_indices = sampleIndices(global_indices, subsample_size, swr, local_rng);
            oob_indices[i] = computeOOBIndices(bootstrap_indices, n);
            tree = make_unique<SurvivalTree>(unique_event_times, response_event_time_ids, true_event_time_ids,
              std::move(bootstrap_indices), tree_save_predictions, vector<size_t>(), censoring_times, removal_time_ids,
              entry_positions, store_members);
        } 
        // for honest trees, we differ between double and single bootstrap
        else {
            if (double_bootstrap) {
                // in the case of double bootstrap, first split into growing and holdout sets and then bootstrap separately
                pair<vector<size_t>, vector<size_t>> partition = partitionHonesty(global_indices, local_rng);
                size_t grow_size = floor(sample_rate * partition.first.size());
                size_t holdout_size = floor(sample_rate * partition.second.size());
                vector<size_t> grow = sampleIndices(partition.first, grow_size, swr, local_rng);
                vector<size_t> holdout = sampleIndices(partition.second, holdout_size, swr, local_rng);
                oob_indices[i] = computeOOBIndicesDouble(grow, holdout, n);
                tree = make_unique<SurvivalTree>(unique_event_times, response_event_time_ids, true_event_time_ids,
                  std::move(grow), tree_save_predictions, std::move(holdout), censoring_times, removal_time_ids,
                  entry_positions, store_members);

            } else {
                // if no double bootstrap, bootstrap the whole dataset and then split
                size_t subsample_size = floor(sample_rate * n);
                bootstrap_indices = sampleIndices(global_indices, subsample_size, swr, local_rng);
                pair<vector<size_t>, vector<size_t>> partition = partitionHonesty(bootstrap_indices, local_rng);
                oob_indices[i] = computeOOBIndices(bootstrap_indices, n);
                tree = make_unique<SurvivalTree>(unique_event_times, response_event_time_ids, true_event_time_ids,
                  std::move(partition.first), tree_save_predictions, std::move(partition.second), censoring_times, removal_time_ids,
                  entry_positions, store_members);
            }
        }
        uniform_int_distribution<size_t> dist(0, numeric_limits<size_t>::max());
        tree->initialise(data, mtry, min_node_size, max_depth, nsplits, splitrule, honest, dist(local_rng));
        // a tree keeping its leaf memberships routes every row, so it needs no leaf ID for each training observation
        if (store_members) {
            tree->releasePredictionNodeIDs();
        }
        tree->setRNG(local_rng);
        tree->grow();
        trees[i] = std::move(tree);
      } catch (const std::exception& error) {
        tree_errors[i] = error.what();
      }
    }

    for (const string& error : tree_errors) {
        if (!error.empty()) {
            throw runtime_error(error);
        }
    }

    // compute all quantities of interest from the vector of trees
    computeForestQuantities();
}

void SurvivalForest::clearVIMPCache() {
    vimp_loo.clear();
    vimp_oob_indices.clear();
    vimp_leaf_ids.clear();
    vimp_tree_uses_feature.clear();
    vimp_tree_concordance.clear();
    vimp_tree_brier.clear();
    vimp_tree_kl.clear();
    vimp_event_times.clear();
    vimp_censoring_time_ids.clear();
    vimp_leaf_cache_rows.clear();
    vimp_leaf_h.clear();
    vimp_endpoint_h.clear();
    vimp_tree_curves_available.clear();
    vimp_curves_ready = false;
}

/*
  The estimator-aggregated estimates of observations begin, ..., end - 1, written to rows i - begin of the outputs (each
  row num_unique_event_times values; one value per observation for censoring_before); a null output is not computed.
  For the training data (new_data is null): the cumulative hazards averaged over all trees (predictions) and over the
  OOB trees (oob_predictions), and the OOB censoring curves at the event times (censoring) and just before
  before_times[i] (censoring_before), all zero for an observation without OOB trees. For new data: the averages over all
  trees. With left truncation, the censoring curves are the estimated probabilities of being under observation, and a
  leaf curve which is unavailable (NaN) at a time is left out of the average at that time
*/
void SurvivalForest::averageRows(const Data* new_data, size_t begin, size_t end, const double* before_times,
                                 double* predictions, double* oob_predictions, double* censoring,
                                 double* censoring_before) const {
    const bool training = new_data == nullptr;
    const bool compute_censoring = censoring != nullptr;
    const bool compute_before = censoring_before != nullptr;
    if (compute_before && (!compute_censoring || before_times == nullptr)) {
        throw logic_error("Left limits of the censoring curves need the censoring curves and the times");
    }
    vector<SurvivalTree*> survival_trees(ntrees);
    for (size_t j = 0; j < ntrees; ++j) {
        survival_trees[j] = static_cast<SurvivalTree*>(trees[j].get());
    }
    const bool left_truncated = data->isLeftTruncated();

    #pragma omp parallel num_threads(this->nworkers)
    {
        vector<double> pred(num_unique_event_times, 0);
        vector<double> oob_pred(num_unique_event_times, 0);
        vector<double> cens(compute_censoring ? num_unique_event_times : 0, 0);
        vector<size_t> cens_counts(compute_censoring && left_truncated ? num_unique_event_times : 0, 0);

        #pragma omp for schedule(static)
        for (size_t i = begin; i < end; ++i) {
            fill(pred.begin(), pred.end(), 0);
            fill(oob_pred.begin(), oob_pred.end(), 0);
            if (compute_censoring) {
                fill(cens.begin(), cens.end(), 0);
                fill(cens_counts.begin(), cens_counts.end(), 0);
            }
            // the censoring-grid time just before the given time (the grid size if there is none)
            size_t censoring_before_id = censoring_times.size();
            if (compute_before) {
                auto it = lower_bound(censoring_times.begin(), censoring_times.end(), before_times[i]);
                if (it != censoring_times.begin()) {
                    censoring_before_id = static_cast<size_t>(distance(censoring_times.begin(), it) - 1);
                }
            }
            double num_oob_trees = 0;   // for keeping track of the number of trees where observation i is OOB
            double cens_before = 0;
            size_t cens_before_count = 0;

            for (size_t j = 0; j < ntrees; ++j) {
                SurvivalTree* tree = survival_trees[j];
                const bool is_oob = training && oob_indices[j][i];
                if (training && !is_oob && predictions == nullptr) {
                    continue;
                }
                size_t leaf_id;
                if (!training) {
                    leaf_id = tree->predictionLeafID(*new_data, i);
                } else if (is_oob) {
                    ++num_oob_trees;
                    leaf_id = tree->predictionLeafID(i);
                } else {
                    // no need to predict from scratch for in-bag observations since we save the terminal node ID during fitting
                    leaf_id = tree->getPredictionNodeIDs()[i];
                }

                const vector<double>& tree_pred = tree->getCHF()[leaf_id];
                if (predictions != nullptr) {
                    for (size_t t = 0; t < num_unique_event_times; ++t) {
                        pred[t] += tree_pred[t];
                    }
                }
                if (is_oob && oob_predictions != nullptr) {
                    for (size_t t = 0; t < num_unique_event_times; ++t) {
                        oob_pred[t] += tree_pred[t];
                    }
                }
                // the censoring curves average the OOB trees of a training observation and all trees for new data
                if (compute_censoring && (is_oob || !training)) {
                    const vector<double>& tree_cens = tree->getKMCensoring()[leaf_id];
                    if (!left_truncated) {
                        for (size_t t = 0; t < num_unique_event_times; ++t) {
                            cens[t] += tree_cens[t];
                        }
                    } else {
                        addAvailableCurve(tree_cens, cens, cens_counts);
                    }
                    if (compute_before) {
                        double tree_cens_before = censoring_before_id == censoring_times.size() ? 1 :
                          tree->getKMCensoringFull()[leaf_id][censoring_before_id];
                        if (!left_truncated) {
                            cens_before += tree_cens_before;
                        } else if (!std::isnan(tree_cens_before)) {
                            cens_before += tree_cens_before;
                            ++cens_before_count;
                        }
                    }
                }
            }

            // normalise and save the estimates
            const size_t row = (i - begin) * num_unique_event_times;
            if (predictions != nullptr) {
                for (size_t t = 0; t < num_unique_event_times; ++t) {
                    predictions[row + t] = pred[t] / ntrees;
                }
            }
            if (training) {
                if (oob_predictions != nullptr) {
                    for (size_t t = 0; t < num_unique_event_times; ++t) {
                        oob_predictions[row + t] = num_oob_trees > 0 ? oob_pred[t] / num_oob_trees : 0;
                    }
                }
                if (compute_censoring) {
                    for (size_t t = 0; t < num_unique_event_times; ++t) {
                        if (!left_truncated) {
                            censoring[row + t] = num_oob_trees > 0 ? cens[t] / num_oob_trees : 0;
                        } else {
                            censoring[row + t] = num_oob_trees > 0 ? availableAverage(cens[t], cens_counts[t]) : 0;
                        }
                    }
                }
                if (compute_before) {
                    if (!left_truncated) {
                        censoring_before[i - begin] = num_oob_trees > 0 ? cens_before / num_oob_trees : 0;
                    } else {
                        censoring_before[i - begin] = num_oob_trees > 0 ? availableAverage(cens_before, cens_before_count) : 0;
                    }
                }
            } else {
                if (compute_censoring) {
                    for (size_t t = 0; t < num_unique_event_times; ++t) {
                        censoring[row + t] = !left_truncated ? cens[t] / ntrees : availableAverage(cens[t], cens_counts[t]);
                    }
                }
                if (compute_before) {
                    censoring_before[i - begin] = !left_truncated ? cens_before / ntrees :
                        availableAverage(cens_before, cens_before_count);
                }
            }
        }
    }
}

/*

Computes all predictions, both in-bag and OOB. The first two flattened vectors are the in-bag and OOB
Nelson-Aalen estimators. If compute_censoring = true, the third vector contains the OOB KM censoring
estimators and the fourth contains the corresponding left limits at the observed event times (see averageRows)

*/

vector<vector<double>> SurvivalForest::computePredictions(bool compute_censoring) {
    if (component_aggregation) {
        return computeComponentPredictions(nullptr, compute_censoring, nullptr);
    }
    size_t num_obs = data->getNumberOfObs();
    vector<double> predictions(num_obs * num_unique_event_times);
    vector<double> oob_predictions(num_obs * num_unique_event_times);
    vector<double> censoring(compute_censoring ? num_obs * num_unique_event_times : 0, 0);
    vector<double> censoring_before_event(compute_censoring ? num_obs : 0, 0);
    averageRows(nullptr, 0, num_obs, compute_censoring ? data->get_y_col_ptr(0) : nullptr, predictions.data(),
                oob_predictions.data(), compute_censoring ? censoring.data() : nullptr,
                compute_censoring ? censoring_before_event.data() : nullptr);

    vector<vector<double>> result;
    result.reserve(compute_censoring ? 4 : 2);
    result.push_back(std::move(predictions));
    result.push_back(std::move(oob_predictions));
    if (compute_censoring) {
        result.push_back(std::move(censoring));
        result.push_back(std::move(censoring_before_event));
    }
    return result;
}

/*

Computes all predictions on a new dataset. The first flattened vector contains the Nelson-Aalen estimators.
If compute_censoring = true, the second contains the KM censoring estimators. When evaluation_times are
provided, the third contains the corresponding left limits of the censoring distribution

*/

vector<vector<double>> SurvivalForest::computePredictions(const Data& new_data, bool compute_censoring, const vector<double>* evaluation_times) {
    if (!compute_censoring && evaluation_times != nullptr) {
        throw runtime_error("Evaluation times require censoring predictions");
    }
    if (component_aggregation) {
        return computeComponentPredictions(&new_data, compute_censoring, evaluation_times);
    }

    size_t num_obs = new_data.getNumberOfObs();
    if (evaluation_times != nullptr && evaluation_times->size() != num_obs) {
        throw runtime_error("The number of evaluation times must match the number of observations");
    }
    vector<double> predictions(num_obs * num_unique_event_times);
    vector<double> censoring(compute_censoring ? num_obs * num_unique_event_times : 0, 0);
    vector<double> censoring_before_event(evaluation_times != nullptr ? num_obs : 0, 0);
    averageRows(&new_data, 0, num_obs, evaluation_times != nullptr ? evaluation_times->data() : nullptr,
                predictions.data(), nullptr, compute_censoring ? censoring.data() : nullptr,
                evaluation_times != nullptr ? censoring_before_event.data() : nullptr);

    vector<vector<double>> result;
    result.reserve(compute_censoring ? (evaluation_times == nullptr ? 2 : 3) : 1);
    result.push_back(std::move(predictions));
    if (compute_censoring) {
        result.push_back(std::move(censoring));
        if (evaluation_times != nullptr) {
            result.push_back(std::move(censoring_before_event));
        }
    }
    return result;
}

// for populating the leaves with the censoring KM estimators if these have not already been saved during fitting
void SurvivalForest::computePredictionsCensoring() {
    // component aggregation computes the censoring curves from the forest weights, not from leaf curves
    if (component_aggregation) {
        return;
    }
    #pragma omp parallel for schedule(dynamic) num_threads(this->nworkers)
    for (size_t j = 0; j < ntrees; ++j) {
        // populate the leaf estimators from the original estimation sample
        SurvivalTree* tree = static_cast<SurvivalTree*>(trees[j].get());
        tree->computeCensoringKMLazy();
    }
    // so that predictions are not needlessly recomputed later
    save_predictions = true;
}

void SurvivalForest::prepareVIMPStructure() {
    // the tree-by-tree importance uses the leaf hazards, which component aggregation computes on request (the leaf
    // curves are computed tree by tree in prepareVIMPObservationCurves)
    prepareLeafEstimators(false);
    if (!vimp_oob_indices.empty()) {
        return;
    }

    OOBNonBoolIndices(vimp_oob_indices, oob_indices);
    vimp_leaf_ids.resize(ntrees);
    vimp_tree_uses_feature.assign(ntrees, vector<bool>(data->getNumberOfFeatures(), false));

    #pragma omp parallel for schedule(dynamic) num_threads(this->nworkers)
    for (size_t i = 0; i < ntrees; ++i) {
        SurvivalTree* tree = static_cast<SurvivalTree*>(trees[i].get());
        const vector<size_t>& left_daughters = tree->getLeftDaughters();
        const vector<size_t>& feature_IDs = tree->getFeatureIDs();

        // leaf nodes have a dummy feature ID, so only consider internal nodes
        for (size_t j = 0; j < left_daughters.size(); ++j) {
            if (left_daughters[j] != 0) {
                vimp_tree_uses_feature[i][feature_IDs[j]] = true;
            }
        }

        const vector<size_t>& tree_oob_indices = vimp_oob_indices[i];
        vimp_leaf_ids[i].resize(tree_oob_indices.size());
        for (size_t j = 0; j < tree_oob_indices.size(); ++j) {
            vimp_leaf_ids[i][j] = tree->predictionLeafID(tree_oob_indices[j]);
        }
    }
}

/*
  The probability scores of the importance use the leaf censoring curves (on the full censoring grid) only at the score
  times of the original leaves of the OOB observations and at their endpoints. These values are cached here, tree by
  tree: a tree which does not hold its curves (save_predictions = FALSE or component aggregation) computes them and
  frees them once its values are cached, so that at most one tree per thread holds them. The cached values are the
  numbers the curves hold, so the importance does not depend on whether the curves were stored. The leave-one-tree-out
  curves are then summed from the cached values
*/
void SurvivalForest::prepareVIMPObservationCurves() {
    if (vimp_curves_ready) {
        return;
    }
    prepareVIMPStructure();

    // the score times are the observed event times; H(t) is read at the last censoring time at or before t
    if (vimp_event_times.empty()) {
        vimp_event_times = eventTimesAtIDs(unique_event_times, true_event_time_ids);
        vimp_censoring_time_ids.assign(vimp_event_times.size(), censoring_times.size());
        for (size_t t = 0; t < vimp_event_times.size(); ++t) {
            auto it = upper_bound(censoring_times.begin(), censoring_times.end(), vimp_event_times[t]);
            if (it != censoring_times.begin()) {
                vimp_censoring_time_ids[t] = static_cast<size_t>(distance(censoring_times.begin(), it) - 1);
            }
        }
    }

    const double* times = data->get_y_col_ptr(0);
    const double* ind = data->get_y_col_ptr(1);
    const bool left_truncated = data->isLeftTruncated();
    const size_t num_score_times = vimp_event_times.size();
    vimp_leaf_cache_rows.assign(ntrees, vector<size_t>());
    vimp_leaf_h.assign(ntrees, vector<vector<double>>());
    vimp_endpoint_h.assign(ntrees, vector<double>());
    vimp_tree_curves_available.assign(ntrees, 0);

    const size_t no_cache_id = numeric_limits<size_t>::max();
    vector<string> tree_errors(ntrees);
    #pragma omp parallel for schedule(dynamic) num_threads(this->nworkers)
    for (size_t i = 0; i < ntrees; ++i) {
        SurvivalTree* tree = static_cast<SurvivalTree*>(trees[i].get());
        bool transient_curves = false;
        try {
            transient_curves = tree->ensureObservationCurves();
            vimp_tree_curves_available[i] = tree->censoringCurvesAvailable();
            const vector<size_t>& tree_oob_indices = vimp_oob_indices[i];
            const vector<size_t>& tree_leaf_ids = vimp_leaf_ids[i];
            /*
              with left truncation, a tree whose estimation sample has no entry at time zero cannot estimate the
              probabilities of being under observation, so it cannot score and caches nothing
            */
            if (!tree_oob_indices.empty() && (!left_truncated || vimp_tree_curves_available[i])) {
                const size_t num_oob_obs = tree_oob_indices.size();
                const vector<double>& tree_censoring_times = tree->getCensoringTimes();
                const vector<vector<double>>& KM_censoring = tree->getKMCensoringFull();
                vector<size_t> leaf_cache_ids(KM_censoring.size(), no_cache_id);
                vector<size_t>& cache_rows = vimp_leaf_cache_rows[i];
                vector<vector<double>>& leaf_h = vimp_leaf_h[i];
                vector<double>& endpoint_h = vimp_endpoint_h[i];
                cache_rows.resize(num_oob_obs);
                endpoint_h.resize(num_oob_obs);
                for (size_t j = 0; j < num_oob_obs; ++j) {
                    const size_t leaf_id = tree_leaf_ids[j];
                    const vector<double>& censoring = KM_censoring[leaf_id];
                    if (leaf_cache_ids[leaf_id] == no_cache_id) {
                        // H is 1 before the first censoring time
                        leaf_cache_ids[leaf_id] = leaf_h.size();
                        leaf_h.emplace_back(num_score_times, 1.0);
                        vector<double>& h = leaf_h.back();
                        for (size_t t = 0; t < num_score_times; ++t) {
                            const size_t censoring_time_id = vimp_censoring_time_ids[t];
                            if (censoring_time_id != tree_censoring_times.size()) {
                                h[t] = censoring[censoring_time_id];
                            }
                        }
                    }
                    cache_rows[j] = leaf_cache_ids[leaf_id];
                    // H(T-) at the last censoring time strictly before the endpoint T
                    double censoring_before_event = 1;
                    auto event_it = lower_bound(tree_censoring_times.begin(), tree_censoring_times.end(),
                                                times[tree_oob_indices[j]]);
                    if (event_it != tree_censoring_times.begin()) {
                        censoring_before_event = censoring[static_cast<size_t>(distance(tree_censoring_times.begin(), event_it) - 1)];
                    }
                    endpoint_h[j] = censoring_before_event;
                }
            }
        } catch (const std::exception& error) {
            tree_errors[i] = error.what();
        }
        if (transient_curves) {
            tree->releaseObservationCurves();
        }
    }
    for (const string& error : tree_errors) {
        if (!error.empty()) {
            throw runtime_error(error);
        }
    }

    /*
      leave-one-tree-out censoring curves (see LeaveOneTreeOutCurves in helper.h), shared by the Brier and
      Kullback-Leibler scores: an OOB observation is under observation at the score times from its entry until before
      its endpoint, and after an observed event it is weighted by H(T-). The trees are added one at a time; within a
      tree the OOB observations differ
    */
    const size_t num_obs = data->getNumberOfObs();
    vector<size_t> begin(num_obs, 0);
    vector<size_t> end(num_obs, 0);
    for (size_t obs = 0; obs < num_obs; ++obs) {
        if (left_truncated) {
            begin[obs] = static_cast<size_t>(distance(vimp_event_times.begin(),
              lower_bound(vimp_event_times.begin(), vimp_event_times.end(), data->getSurvivalEntryTime(obs))));
        }
        end[obs] = static_cast<size_t>(distance(vimp_event_times.begin(),
          lower_bound(vimp_event_times.begin(), vimp_event_times.end(), times[obs])));
    }
    vimp_loo.reset(begin, end);
    for (size_t i = 0; i < ntrees; ++i) {
        const vector<size_t>& tree_oob_indices = vimp_oob_indices[i];
        if (tree_oob_indices.empty() || (left_truncated && !vimp_tree_curves_available[i])) {
            continue;
        }
        const vector<size_t>& cache_rows = vimp_leaf_cache_rows[i];
        const vector<vector<double>>& leaf_h = vimp_leaf_h[i];
        const vector<double>& endpoint_h = vimp_endpoint_h[i];
        #pragma omp parallel for schedule(static) num_threads(this->nworkers)
        for (size_t j = 0; j < tree_oob_indices.size(); ++j) {
            const size_t obs = tree_oob_indices[j];
            const vector<double>& h = leaf_h[cache_rows[j]];
            for (size_t t = begin[obs]; t < end[obs]; ++t) {
                vimp_loo.add(obs, t, h[t]);
            }
            if (ind[obs] == 1) {
                vimp_loo.addEndpoint(obs, endpoint_h[j]);
            }
        }
    }
    vimp_curves_ready = true;
}

bool SurvivalForest::vimpScoresAvailable() {
    if (!data->isLeftTruncated()) {
        return true;
    }
    if (data->getNumberOfZeroEntries() == 0) {
        return false;
    }
    prepareVIMPObservationCurves();
    for (unsigned char available : vimp_tree_curves_available) {
        if (available) {
            return true;
        }
    }
    return false;
}

const vector<double>& SurvivalForest::prepareVIMPBaseline(string error_type) {
    prepareVIMPStructure();

    vector<double>* baseline;
    if (error_type == "concordance") {
        baseline = &vimp_tree_concordance;
    } else if (error_type == "brier") {
        baseline = &vimp_tree_brier;
    } else {
        baseline = &vimp_tree_kl;
    }
    if (!baseline->empty()) {
        return *baseline;
    }

    bool use_concordance = error_type == "concordance";
    if (!use_concordance) {
        prepareVIMPObservationCurves();
        if (vimp_event_times.empty()) {
            throw runtime_error("Cannot compute probability-score VIMP without observed event times");
        }
    }

    baseline->assign(ntrees, std::numeric_limits<double>::quiet_NaN());
    const double* times = data->get_y_col_ptr(0);
    const double* ind = data->get_y_col_ptr(1);
    const bool left_truncated = data->isLeftTruncated();
    const Data* entry_data = left_truncated ? data.get() : nullptr;

    #pragma omp parallel for schedule(dynamic) num_threads(this->nworkers)
    for (size_t i = 0; i < ntrees; ++i) {
        SurvivalTree* tree = static_cast<SurvivalTree*>(trees[i].get());
        const vector<size_t>& tree_oob_indices = vimp_oob_indices[i];
        const vector<size_t>& tree_leaf_ids = vimp_leaf_ids[i];
        size_t num_oob_obs = tree_oob_indices.size();
        if (num_oob_obs == 0) {
            continue;
        }

        if (use_concordance) {
            vector<double> times_tree(num_oob_obs);
            vector<double> ind_tree(num_oob_obs);
            vector<double> outcomes(num_oob_obs);
            vector<double> entry_tree(left_truncated ? num_oob_obs : 0);
            const vector<double>& chf_outcomes = tree->getCHFOutcomes();
            for (size_t j = 0; j < num_oob_obs; ++j) {
                times_tree[j] = times[tree_oob_indices[j]];
                ind_tree[j] = ind[tree_oob_indices[j]];
                outcomes[j] = chf_outcomes[tree_leaf_ids[j]];
                if (left_truncated) {
                    entry_tree[j] = data->getSurvivalEntryTime(tree_oob_indices[j]);
                }
            }
            (*baseline)[i] = computeConcordanceIndex(outcomes, times_tree, ind_tree, entry_tree);
            continue;
        }

        /*
          with left truncation, a tree whose estimation sample has no entry at time zero cannot estimate the
          probabilities of being under observation, so it cannot score and is left out (its baseline stays NaN)
        */
        if (left_truncated && !vimp_tree_curves_available[i]) {
            continue;
        }

        tree->prepareSurvivalProbabilities();
        (*baseline)[i] = computeVIMPProbabilityLoss(*tree, tree_leaf_ids, vimp_leaf_cache_rows[i], vimp_leaf_h[i],
          vimp_endpoint_h[i], tree_oob_indices, times, ind, vimp_event_times, true_event_time_ids, error_type, vimp_loo,
          entry_data);
    }

    return *baseline;
}

double SurvivalForest::computeVIMPPermute(size_t feature, int feature_seed, string error_type) {
    /*
      for each tree, compute the difference in the sums of errors,
      then divide by the number of OOB samples for that tree
      finally, take the average VIMP over all trees
    */
    if (feature >= data->getNumberOfFeatures()) {
        throw runtime_error("Feature index is out of range");
    }
    bool use_concordance = error_type == "concordance";
    if (!use_concordance && error_type != "brier" && error_type != "kl") {
        throw runtime_error("Unknown choice of loss function. Choose 'brier', 'concordance', or 'kl'");
    }

    const vector<double>& baseline = prepareVIMPBaseline(error_type);
    const double* times = data->get_y_col_ptr(0);
    const double* ind = data->get_y_col_ptr(1);
    const bool left_truncated = data->isLeftTruncated();
    const Data* entry_data = left_truncated ? data.get() : nullptr;
    vector<double> tree_vimp(ntrees, 0);
    vector<unsigned char> tree_valid(ntrees, 0);

    #pragma omp parallel for schedule(dynamic) num_threads(this->nworkers)
    for (size_t i = 0; i < ntrees; ++i) {
        SurvivalTree* tree = static_cast<SurvivalTree*>(trees[i].get());
        const vector<size_t>& tree_oob_indices = vimp_oob_indices[i];
        const vector<size_t>& tree_leaf_ids = vimp_leaf_ids[i];
        size_t num_oob_obs = tree_oob_indices.size();
        if (num_oob_obs == 0) {
            continue;
        }
        // with left truncation, a tree which cannot score is left out
        if (!use_concordance && left_truncated && std::isnan(baseline[i])) {
            continue;
        }

        // a feature which is not used in the tree has VIMP contribution zero
        if (!vimp_tree_uses_feature[i][feature]) {
            tree_valid[i] = use_concordance ? std::isfinite(baseline[i]) : 1;
            continue;
        }

        vector<double> shuffled_oob_values(num_oob_obs);
        for (size_t j = 0; j < num_oob_obs; ++j) {
            shuffled_oob_values[j] = data->get_x(tree_oob_indices[j], feature);
        }
        mt19937 local_rng = makeVIMPTreeRNG(feature_seed, i);
        shuffle(shuffled_oob_values.begin(), shuffled_oob_values.end(), local_rng);

        vector<size_t> shuffled_leaf_ids(num_oob_obs);
        bool leaf_changed = false;
        for (size_t j = 0; j < num_oob_obs; ++j) {
            shuffled_leaf_ids[j] = tree->predictionLeafIDPermuted(tree_oob_indices[j], feature, shuffled_oob_values[j]);
            leaf_changed = leaf_changed || shuffled_leaf_ids[j] != tree_leaf_ids[j];
        }
        if (!leaf_changed) {
            tree_valid[i] = use_concordance ? std::isfinite(baseline[i]) : 1;
            continue;
        }

        if (use_concordance) {
            vector<double> times_tree(num_oob_obs);
            vector<double> ind_tree(num_oob_obs);
            vector<double> outcomes_shuffled(num_oob_obs);
            vector<double> entry_tree(left_truncated ? num_oob_obs : 0);
            const vector<double>& chf_outcomes = tree->getCHFOutcomes();
            for (size_t j = 0; j < num_oob_obs; ++j) {
                times_tree[j] = times[tree_oob_indices[j]];
                ind_tree[j] = ind[tree_oob_indices[j]];
                outcomes_shuffled[j] = chf_outcomes[shuffled_leaf_ids[j]];
                if (left_truncated) {
                    entry_tree[j] = data->getSurvivalEntryTime(tree_oob_indices[j]);
                }
            }
            double cindex_shuffled = computeConcordanceIndex(outcomes_shuffled, times_tree, ind_tree, entry_tree);
            if (std::isfinite(baseline[i]) && std::isfinite(cindex_shuffled)) {
                tree_vimp[i] = baseline[i] - cindex_shuffled;
                tree_valid[i] = 1;
            }
            continue;
        }

        double shuffled_loss = computeVIMPProbabilityLoss(*tree, shuffled_leaf_ids, vimp_leaf_cache_rows[i],
          vimp_leaf_h[i], vimp_endpoint_h[i], tree_oob_indices, times, ind, vimp_event_times, true_event_time_ids,
          error_type, vimp_loo, entry_data);
        tree_vimp[i] = shuffled_loss - baseline[i];
        tree_valid[i] = 1;
    }

    double total_vimp = 0;
    size_t valid_trees = 0;
    for (size_t i = 0; i < ntrees; ++i) {
        if (tree_valid[i]) {
            total_vimp += tree_vimp[i];
            ++valid_trees;
        }
    }
    if (valid_trees == 0) {
        throw runtime_error("Cannot compute VIMP without OOB observations and comparable survival pairs");
    }
    return total_vimp / (double) valid_trees;
}

double SurvivalForest::computeVIMPRandom(size_t feature, int feature_seed, string error_type) {
    /*
    Tree-level random-daughter VIMP. For each tree, OOB observations are
    dropped down normally and with random left/right assignments whenever
    the target feature is encountered. The tree-level C-index difference is
    averaged over trees, weighted by each tree's OOB count.
    */
    if (feature >= data->getNumberOfFeatures()) {
        throw runtime_error("Feature index is out of range");
    }
    bool use_concordance = error_type == "concordance";
    if (!use_concordance && error_type != "brier" && error_type != "kl") {
        throw runtime_error("Unknown choice of loss function. Choose 'brier', 'concordance', or 'kl'");
    }

    const vector<double>& baseline = prepareVIMPBaseline(error_type);
    const double* times = data->get_y_col_ptr(0);
    const double* ind = data->get_y_col_ptr(1);
    const bool left_truncated = data->isLeftTruncated();
    const Data* entry_data = left_truncated ? data.get() : nullptr;
    vector<double> tree_vimp(ntrees, 0);
    vector<double> tree_weight(ntrees, 0);

    #pragma omp parallel for schedule(dynamic) num_threads(this->nworkers)
    for (size_t i = 0; i < ntrees; ++i) {
        SurvivalTree* tree = static_cast<SurvivalTree*>(trees[i].get());
        const vector<size_t>& tree_oob_indices = vimp_oob_indices[i];
        const vector<size_t>& tree_leaf_ids = vimp_leaf_ids[i];
        size_t num_oob_obs = tree_oob_indices.size();
        if (num_oob_obs == 0) {
            continue;
        }
        // with left truncation, a tree which cannot score is left out
        if (!use_concordance && left_truncated && std::isnan(baseline[i])) {
            continue;
        }

        // a feature which is not used in the tree has VIMP contribution zero
        if (!vimp_tree_uses_feature[i][feature]) {
            tree_weight[i] = use_concordance ?
              (std::isfinite(baseline[i]) ? num_oob_obs : 0) : 1;
            continue;
        }

        mt19937 local_rng = makeVIMPTreeRNG(feature_seed, i);
        vector<size_t> random_leaf_ids(num_oob_obs);
        bool leaf_changed = false;
        for (size_t j = 0; j < num_oob_obs; ++j) {
            random_leaf_ids[j] = tree->predictionLeafIDVIMP(tree_oob_indices[j], feature, local_rng);
            leaf_changed = leaf_changed || random_leaf_ids[j] != tree_leaf_ids[j];
        }
        if (!leaf_changed) {
            tree_weight[i] = use_concordance ?
              (std::isfinite(baseline[i]) ? num_oob_obs : 0) : 1;
            continue;
        }

        if (use_concordance) {
            vector<double> times_tree(num_oob_obs);
            vector<double> ind_tree(num_oob_obs);
            vector<double> outcomes_random(num_oob_obs);
            vector<double> entry_tree(left_truncated ? num_oob_obs : 0);
            const vector<double>& chf_outcomes = tree->getCHFOutcomes();
            for (size_t j = 0; j < num_oob_obs; ++j) {
                times_tree[j] = times[tree_oob_indices[j]];
                ind_tree[j] = ind[tree_oob_indices[j]];
                outcomes_random[j] = chf_outcomes[random_leaf_ids[j]];
                if (left_truncated) {
                    entry_tree[j] = data->getSurvivalEntryTime(tree_oob_indices[j]);
                }
            }
            double cindex_random = computeConcordanceIndex(outcomes_random, times_tree, ind_tree, entry_tree);
            if (std::isfinite(baseline[i]) && std::isfinite(cindex_random)) {
                tree_vimp[i] = (baseline[i] - cindex_random) * num_oob_obs;
                tree_weight[i] = num_oob_obs;
            }
            continue;
        }

        double random_loss = computeVIMPProbabilityLoss(*tree, random_leaf_ids, vimp_leaf_cache_rows[i],
          vimp_leaf_h[i], vimp_endpoint_h[i], tree_oob_indices, times, ind, vimp_event_times, true_event_time_ids,
          error_type, vimp_loo, entry_data);
        tree_vimp[i] = random_loss - baseline[i];
        tree_weight[i] = 1;
    }

    double total_vimp = 0;
    double total_weight = 0;
    for (size_t i = 0; i < ntrees; ++i) {
        total_vimp += tree_vimp[i];
        total_weight += tree_weight[i];
    }
    if (total_weight == 0) {
        throw runtime_error("Cannot compute VIMP without OOB observations and a defined loss");
    }
    return total_vimp / total_weight;
}

// component aggregation
//--------------------------------------------------------------------------------------

/*
  Component aggregation for survival forests (see the multi-state forests): with the forest weights w_i of an
  observation, the cumulative hazard has the increments sum_i w_i dN_i(t) / sum_i w_i Y_i(t), and the censoring curve is
  the weighted Kaplan--Meier estimator of the censoring distribution, or with left truncation the weighted probability of
  being under observation (the product-limit construction of observationProbabilityCurve, which without truncation is
  the Kaplan--Meier estimator computed with the same operations). The counts are integers, computed as in the leaves,
  so a forest of one tree reproduces its leaf estimators exactly
*/

void SurvivalForest::prepareComponentWorkspace(ComponentWorkspace& workspace) const {
    const size_t num_obs = data->getNumberOfObs();
    workspace.nodes.reserve(ntrees);
    workspace.ancestor_nodes.reserve(ntrees);
    workspace.weights.prepare(num_obs);
    workspace.ancestor_weights.prepare(num_obs);
    workspace.deaths.assign(num_unique_event_times, 0);
    workspace.at_risk.assign(num_unique_event_times, 0);
    workspace.removed.assign(num_unique_event_times + 1, 0);
    workspace.entered.assign(num_unique_event_times + 1, 0);
}

// mirrors computeSurvivalQuantities and leafChf of the trees
void SurvivalForest::componentChf(const ComponentWeights& weights, ComponentWorkspace& workspace, double* result) const {
    const bool delayed_entry = data->isLeftTruncated();
    vector<int64_t>& deaths = workspace.deaths;
    vector<int64_t>& at_risk = workspace.at_risk;
    vector<int64_t>& removed = workspace.removed;
    vector<int64_t>& entered = workspace.entered;
    fill(deaths.begin(), deaths.end(), 0);
    fill(removed.begin(), removed.end(), 0);
    if (delayed_entry) {
        fill(entered.begin(), entered.end(), 0);
    }
    const double* status = data->get_y_col_ptr(1);
    for (uint32_t observation : weights.touched) {
        const int64_t weight = weights.units[observation];
        if (status[observation] == 1) {
            deaths[response_event_time_ids[observation]] += weight;
        }
        removed[(*removal_time_ids)[observation]] += weight;
        if (delayed_entry) {
            entered[entry_positions->entry_event_ids[observation]] += weight;
        }
    }

    if (!delayed_entry) {
        int64_t current_num_at_risk = weights.total;
        for (size_t t = 0; t < num_unique_event_times; ++t) {
            current_num_at_risk -= removed[t];
            at_risk[t] = current_num_at_risk;
        }
    } else {
        int64_t current_num_at_risk = 0;
        for (size_t t = 0; t < num_unique_event_times; ++t) {
            current_num_at_risk += entered[t];
            current_num_at_risk -= removed[t];
            at_risk[t] = current_num_at_risk;
        }
    }

    if (num_unique_event_times == 0) {
        return;
    }
    result[0] = at_risk[0] != 0 ? static_cast<double>(deaths[0]) / static_cast<double>(at_risk[0]) : 0.0;
    for (size_t t = 1; t < num_unique_event_times; ++t) {
        if (at_risk[t] != 0) {
            result[t] = result[t - 1] + static_cast<double>(deaths[t]) / static_cast<double>(at_risk[t]);
        } else {
            result[t] = result[t - 1];
        }
    }
}

bool SurvivalForest::collectAncestorWeights(ComponentWorkspace& workspace) const {
    workspace.ancestor_nodes.clear();
    for (const pair<const Tree*, size_t>& item : workspace.nodes) {
        const uint32_t ancestor = item.first->zeroEntryNode(item.second);
        if (ancestor != Tree::noNode()) {
            workspace.ancestor_nodes.emplace_back(item.first, ancestor);
        }
    }
    if (workspace.ancestor_nodes.empty()) {
        workspace.ancestor_weights.clear();
        return false;
    }
    collectComponentWeights(workspace.ancestor_nodes, workspace.ancestor_weights);
    return true;
}

// mirrors the leaf censoring curves of the trees (censoringCurve and computeLeafEstimatorsLazy)
void SurvivalForest::componentCensoringCurve(ComponentWorkspace& workspace) const {
    const SurvivalEntryPositions& grid_positions = *component_positions;
    bool has_zero_entries = false;
    weightedObservationProbabilityCurve(censoring_times.size(), workspace.weights.touched, workspace.weights.units,
                                        workspace.weights.total, grid_positions.censoring_entry_ids,
                                        grid_positions.censoring_endpoint_ids, grid_positions.censoring_states,
                                        has_zero_entries, workspace.curve, workspace.curve_records);
    if (!data->isLeftTruncated() || has_zero_entries) {
        return;
    }
    if (!collectAncestorWeights(workspace)) {
        workspace.curve.reset(numeric_limits<double>::quiet_NaN());
        return;
    }
    weightedObservationProbabilityCurve(censoring_times.size(), workspace.ancestor_weights.touched,
                                        workspace.ancestor_weights.units, workspace.ancestor_weights.total,
                                        grid_positions.censoring_entry_ids, grid_positions.censoring_endpoint_ids,
                                        grid_positions.censoring_states, has_zero_entries, workspace.curve,
                                        workspace.curve_records);
}

// the workspaces of componentRows, one per worker (at most one per observation)
void SurvivalForest::prepareComponentWorkers(size_t num_obs, vector<ComponentWorkspace>& workspaces,
                                             vector<vector<size_t>>& leaf_workspaces) const {
    const size_t num_workers = max(static_cast<size_t>(1), min(static_cast<size_t>(this->nworkers), num_obs));
    workspaces.clear();
    workspaces.resize(num_workers);
    for (ComponentWorkspace& workspace : workspaces) {
        prepareComponentWorkspace(workspace);
    }
    leaf_workspaces.assign(num_workers, vector<size_t>(ntrees, 0));
}

/*
  The component-aggregated estimates of observations begin, ..., end - 1, with the layouts of averageRows: for the
  training data (new_data is null) the cumulative hazards of all trees (predictions) and of the OOB trees
  (oob_predictions) and the OOB censoring curves at the event times and just before before_times[i]; for new data,
  those of all trees. The rows of an observation without OOB trees are left unchanged. An unavailable censoring curve
  (left truncation without entries at time zero in the weighted sample or its ancestors) is NaN
*/
void SurvivalForest::componentRows(const Data* new_data, size_t begin, size_t end, const double* before_times,
                                   vector<ComponentWorkspace>& workspaces, vector<vector<size_t>>& leaf_workspaces,
                                   double* predictions, double* oob_predictions, double* censoring,
                                   double* censoring_before) const {
    const bool training = new_data == nullptr;
    const bool compute_censoring = censoring != nullptr;
    const bool compute_before = censoring_before != nullptr;
    const size_t num_censoring_times = censoring_times.size();
    if (compute_before && (!compute_censoring || before_times == nullptr)) {
        throw logic_error("Left limits of the censoring curves need the censoring curves and the times");
    }
    if (!training && predictions == nullptr) {
        throw logic_error("The component estimates of new data average all trees");
    }
    const size_t num_workers = workspaces.size();
    vector<string> worker_errors(num_workers);

    #pragma omp parallel num_threads(num_workers)
    {
        const size_t worker_id = static_cast<size_t>(omp_get_thread_num());
        ComponentWorkspace& workspace = workspaces[worker_id];
        vector<size_t>& leaf_ids = leaf_workspaces[worker_id];

        #pragma omp for schedule(dynamic, 16)
        for (size_t i = begin; i < end; ++i) {
          if (!worker_errors[worker_id].empty()) {
              continue;
          }
          try {
            const size_t row = (i - begin) * num_unique_event_times;
            for (size_t j = 0; j < ntrees; ++j) {
                leaf_ids[j] = training ? trees[j]->predictionLeafID(i) : trees[j]->predictionLeafID(*new_data, i);
            }
            if (predictions != nullptr) {
                workspace.nodes.clear();
                for (size_t j = 0; j < ntrees; ++j) {
                    workspace.nodes.emplace_back(trees[j].get(), leaf_ids[j]);
                }
                collectComponentWeights(workspace.nodes, workspace.weights);
                componentChf(workspace.weights, workspace, predictions + row);
            }

            if (training) {
                workspace.nodes.clear();
                for (size_t j = 0; j < ntrees; ++j) {
                    if (oob_indices[j][i]) {
                        workspace.nodes.emplace_back(trees[j].get(), leaf_ids[j]);
                    }
                }
                if (workspace.nodes.empty()) {
                    continue;
                }
                collectComponentWeights(workspace.nodes, workspace.weights);
                if (oob_predictions != nullptr) {
                    componentChf(workspace.weights, workspace, oob_predictions + row);
                }
            }
            if (compute_censoring) {
                // the weights of the OOB trees for the training data and of all trees for new data
                componentCensoringCurve(workspace);
                for (size_t t = 0; t < num_unique_event_times; ++t) {
                    const size_t source_id = event_censoring_ids[t];
                    censoring[row + t] = source_id < num_censoring_times ? workspace.curve.at(source_id) : 1.0;
                }
                if (compute_before) {
                    // the left limit at a time: the last censoring-grid time before it
                    size_t source_id = num_censoring_times;
                    auto it = lower_bound(censoring_times.begin(), censoring_times.end(), before_times[i]);
                    if (it != censoring_times.begin()) {
                        source_id = static_cast<size_t>(distance(censoring_times.begin(), it) - 1);
                    }
                    censoring_before[i - begin] = source_id < num_censoring_times ? workspace.curve.at(source_id) : 1.0;
                }
            }
          } catch (const std::exception& error) {
            worker_errors[worker_id] = error.what();
          }
        }
    }
    for (const string& error : worker_errors) {
        if (!error.empty()) {
            throw runtime_error(error);
        }
    }
}

/*
  The component-aggregated predictions, with the layouts of computePredictions (see componentRows); an observation
  without OOB trees has zero OOB estimates
*/
vector<vector<double>> SurvivalForest::computeComponentPredictions(const Data* new_data, bool compute_censoring,
                                                                   const vector<double>* evaluation_times) {
    const bool training = new_data == nullptr;
    const size_t num_obs = training ? data->getNumberOfObs() : new_data->getNumberOfObs();
    if (evaluation_times != nullptr && evaluation_times->size() != num_obs) {
        throw runtime_error("The number of evaluation times must match the number of observations");
    }

    vector<double> predictions(num_obs * num_unique_event_times, 0);
    vector<double> oob_predictions(training ? num_obs * num_unique_event_times : 0, 0);
    const bool compute_before_event = compute_censoring && (training || evaluation_times != nullptr);
    vector<double> censoring(compute_censoring ? num_obs * num_unique_event_times : 0, 0);
    vector<double> censoring_before_event(compute_before_event ? num_obs : 0, 0);
    const double* before_times = !compute_before_event ? nullptr :
        (training ? data->get_y_col_ptr(0) : evaluation_times->data());

    vector<ComponentWorkspace> workspaces;
    vector<vector<size_t>> leaf_workspaces;
    prepareComponentWorkers(num_obs, workspaces, leaf_workspaces);
    componentRows(new_data, 0, num_obs, before_times, workspaces, leaf_workspaces, predictions.data(),
                  training ? oob_predictions.data() : nullptr, compute_censoring ? censoring.data() : nullptr,
                  compute_before_event ? censoring_before_event.data() : nullptr);

    vector<vector<double>> result;
    result.reserve(4);
    result.push_back(std::move(predictions));
    if (training) {
        result.push_back(std::move(oob_predictions));
    }
    if (compute_censoring) {
        result.push_back(std::move(censoring));
        if (compute_before_event) {
            result.push_back(std::move(censoring_before_event));
        }
    }
    return result;
}

/*
  The predictions needed by the errors of the training data (new_data is null: the OOB estimates) or of new_data (the
  estimates of all trees), a block of observations at a time (see SurvivalErrorBlockConsumer), with the arithmetic of
  computePredictions. The leaf censoring curves of an estimator-aggregated forest fitted with save_predictions = FALSE
  are computed first if compute_censoring
*/
void SurvivalForest::computeErrorPredictions(const Data* new_data, bool compute_censoring,
                                             const SurvivalErrorBlockConsumer& consume) {
    const bool training = new_data == nullptr;
    const Data& scored = training ? *data : *new_data;
    const size_t num_obs = scored.getNumberOfObs();
    if (compute_censoring && !save_predictions) {
        computePredictionsCensoring();
    }
    const size_t num_event_times = true_event_time_ids.size();
    const double* before_times = compute_censoring ? scored.get_y_col_ptr(0) : nullptr;

    vector<ComponentWorkspace> workspaces;
    vector<vector<size_t>> leaf_workspaces;
    if (component_aggregation) {
        prepareComponentWorkers(num_obs, workspaces, leaf_workspaces);
    }
    const size_t num_workers = max(static_cast<size_t>(1), min(static_cast<size_t>(this->nworkers), num_obs));
    const size_t block_rows = errorBlockRows(num_obs, 2 * (num_unique_event_times + num_event_times) + 1, num_workers);
    // the estimates on the full event-time grid, and the columns of the uncensored times passed to consume
    vector<double> chf(block_rows * num_unique_event_times);
    vector<double> censoring(compute_censoring ? block_rows * num_unique_event_times : 0);
    vector<double> censoring_before(compute_censoring ? block_rows : 0);
    vector<double> event_chf(block_rows * num_event_times);
    vector<double> event_censoring(compute_censoring ? block_rows * num_event_times : 0);

    for (size_t begin = 0; begin < num_obs; begin += block_rows) {
        const size_t end = min(num_obs, begin + block_rows);
        // an observation without OOB trees keeps all-zero rows
        fill(chf.begin(), chf.end(), 0);
        fill(censoring.begin(), censoring.end(), 0);
        fill(censoring_before.begin(), censoring_before.end(), 0);
        double* all_trees = training ? nullptr : chf.data();
        double* oob_trees = training ? chf.data() : nullptr;
        double* censoring_rows = compute_censoring ? censoring.data() : nullptr;
        double* before_rows = compute_censoring ? censoring_before.data() : nullptr;
        if (component_aggregation) {
            componentRows(new_data, begin, end, before_times, workspaces, leaf_workspaces, all_trees, oob_trees,
                          censoring_rows, before_rows);
        } else {
            averageRows(new_data, begin, end, before_times, all_trees, oob_trees, censoring_rows, before_rows);
        }

        for (size_t row = 0; row < end - begin; ++row) {
            for (size_t j = 0; j < num_event_times; ++j) {
                const size_t index = row * num_unique_event_times + true_event_time_ids[j];
                event_chf[row * num_event_times + j] = chf[index];
                if (compute_censoring) {
                    event_censoring[row * num_event_times + j] = censoring[index];
                }
            }
        }
        consume(begin, end, event_chf.data(), compute_censoring ? event_censoring.data() : nullptr,
                compute_censoring ? censoring_before.data() : nullptr);
    }
}

void SurvivalForest::prepareLeafEstimators(bool with_curves) {
    if (!component_aggregation) {
        return;
    }
    vector<string> tree_errors(ntrees);
    #pragma omp parallel for schedule(dynamic) num_threads(this->nworkers)
    for (size_t j = 0; j < ntrees; ++j) {
      try {
        SurvivalTree* tree = static_cast<SurvivalTree*>(trees[j].get());
        if (with_curves) {
            tree->computeLeafEstimatorsLazy();
        } else {
            tree->computeLeafHazardsLazy();
        }
      } catch (const std::exception& error) {
        tree_errors[j] = error.what();
      }
    }
    for (const string& error : tree_errors) {
        if (!error.empty()) {
            throw runtime_error(error);
        }
    }
}

void SurvivalForest::releaseLeafEstimators() {
    if (!component_aggregation) {
        return;
    }
    clearVIMPCache();
    for (unique_ptr<Tree>& tree : trees) {
        static_cast<SurvivalTree*>(tree.get())->releaseLeafEstimators();
    }
}
