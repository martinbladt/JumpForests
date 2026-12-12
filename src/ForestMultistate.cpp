#include "ForestMultistate.h"
#include "TreeSurvival.h"
#include <exception>

namespace {

/*
  Computes init * product integral directly. VIMP only needs one probability row, not the complete state-by-state
  product-integral matrix. Updating that row reduces the work from O(TS^3) to O(TS^2) and the workspace to two S-vectors.
*/
vector<double> occupationProbabilitiesVIMP(const vector<double>& na, const vector<double>& init, size_t num_states) {
    const size_t dim = num_states * num_states;
    const size_t num_event_times = na.size() / dim;
    vector<double> result(num_event_times * num_states, 0);
    vector<double> previous(init);
    vector<double> current(num_states, 0);

    // the occupation probabilities at time zero are exactly the predicted initial distribution
    copy(previous.begin(), previous.end(), result.begin());
    for (size_t t = 1; t < num_event_times; ++t) {
        fill(current.begin(), current.end(), 0);
        const size_t current_matrix = t * dim;
        const size_t previous_matrix = current_matrix - dim;

        for (size_t from_state = 0; from_state < num_states; ++from_state) {
            const double previous_probability = previous[from_state];
            for (size_t to_state = 0; to_state < num_states; ++to_state) {
                const size_t matrix_index = from_state * num_states + to_state;
                double contribution = na[current_matrix + matrix_index] -
                                      na[previous_matrix + matrix_index];
                if (from_state == to_state) {
                    ++contribution;
                }
                current[to_state] += previous_probability * contribution;
            }
        }
        copy(current.begin(), current.end(), result.begin() + t * num_states);
        previous.swap(current);
    }
    return result;
}

double sphericalLossVIMP(const vector<double>& occupation, size_t time_offset, size_t observed_state, const vector<double>& state_weights) {
    double denominator_squared = 0;
    for (size_t j = 0; j < state_weights.size(); ++j) {
        double probability = occupation[time_offset + j];
        denominator_squared += state_weights[j] * probability * probability;
    }
    double reward = denominator_squared > 0 ?
        state_weights[observed_state] * occupation[time_offset + observed_state] / sqrt(denominator_squared) : 0;
    return 1 - reward;
}

}

// constructor for multi-state forests
//--------------------------------------------------------------------------------------
MultistateForest::MultistateForest(shared_ptr<const MultistatePositions> positions, uint8_t num_states,
                                   bool save_predictions,
                                   shared_ptr<const vector<double>> fh_weights_a,
                                   shared_ptr<const vector<double>> fh_weights_b,
                                   shared_ptr<const vector<double>> supplied_initial_distribution,
                                   bool component_aggregation) :
    save_predictions {save_predictions}, positions {std::move(positions)},
    num_states {num_states}, dim {static_cast<size_t>(num_states) * num_states},
    fh_weights_a {std::move(fh_weights_a)}, fh_weights_b {std::move(fh_weights_b)},
    supplied_initial_distribution {std::move(supplied_initial_distribution)} {
    if (this->positions == nullptr || this->positions->grid == nullptr) {
        throw runtime_error("A multi-state forest needs the positions of its training data on the time grids");
    }
    num_unique_event_times = this->positions->grid->event_times.size();
    this->component_aggregation = component_aggregation;
}

// functions for growing multi-state forests
//--------------------------------------------------------------------------------------

// grows a multi-state forest using multithreading via OpenMP
void MultistateForest::grow() {
    if (ntrees == 0) {
        throw runtime_error("The number of trees must be at least one");
    }
    if (min_node_size == 0) {
        throw runtime_error("The minimal node size must be at least one");
    }
    const vector<bool>& categorical = data->getCategorical();
    const vector<size_t> unique_values = data->getUniqueValues();
    for (size_t feature = 0; feature < categorical.size(); ++feature) {
        if (categorical[feature] && unique_values[feature] > 63) {
            throw runtime_error("Categorical features with more than 63 values are not supported");
        }
    }

    clearVIMPCache();
    size_t n = data->getNumberOfObs();
    size_t subsample_size = floor(sample_rate * n);
    if (!honest && subsample_size == 0) {
        throw runtime_error("The sampled multi-state growing set must contain at least one observation");
    }
    if (honest && !double_bootstrap && subsample_size < 2) {
        throw runtime_error("An honest multi-state tree needs at least one growing and one estimation observation");
    }
    if (honest && double_bootstrap) {
        size_t growing_half_size = n / 2;
        size_t estimation_half_size = n - growing_half_size;
        if (floor(sample_rate * growing_half_size) == 0 ||
            floor(sample_rate * estimation_half_size) == 0) {
            throw runtime_error("An honest multi-state tree needs at least one growing and one estimation observation");
        }
    }
    
    // create vector of indices from 1 to n
    vector<size_t> global_indices(n);
    for (size_t i = 0; i < n; ++i) {
        global_indices[i] = i;
    }

    trees.resize(ntrees);
    oob_indices.resize(ntrees);

    /*
      the compact response representation is only needed while growing, and all trees share one instance. Component
      aggregation keeps it, as it computes the forest-weighted estimators from the training responses
    */
    shared_ptr<const MultistateResponseData> response_data = prepareMultistateResponseData(*data, *positions, num_states);
    this->response_data = component_aggregation ? response_data : nullptr;
    // trees keeping leaf memberships never compute leaf curves while growing
    const bool tree_save_predictions = save_predictions && !component_aggregation;

    size_t n_threads = this->nworkers;
    Rcout << "Growing forest using " << n_threads << " threads" << endl;
    vector<string> tree_errors(ntrees);

    // use OpenMP for parallel tree growing
    #pragma omp parallel for schedule(dynamic) num_threads(this->nworkers)
    for (size_t i = 0; i < ntrees; ++i) {
      try {
        // give each thread its own random number generator to prevent races
        mt19937 local_rng(seed + i);
        unique_ptr<MultistateTree> tree;

        vector<size_t> bootstrap_indices;
        
        // bootstrap
        if (!honest) {
            bootstrap_indices = sampleIndices(global_indices, subsample_size, swr, local_rng);
            oob_indices[i] = computeOOBIndices(bootstrap_indices, n);
            tree = make_unique<MultistateTree>(
                positions, std::move(bootstrap_indices), num_states, tree_save_predictions, vector<size_t>(),
                response_data, fh_weights_a, fh_weights_b, supplied_initial_distribution, component_aggregation);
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
                tree = make_unique<MultistateTree>(
                    positions, std::move(grow), num_states, tree_save_predictions, std::move(holdout),
                    response_data, fh_weights_a, fh_weights_b, supplied_initial_distribution, component_aggregation);

            } else {
                // if no double bootstrap, bootstrap the whole dataset and then split
                bootstrap_indices = sampleIndices(global_indices, subsample_size, swr, local_rng);
                pair<vector<size_t>, vector<size_t>> partition = partitionHonesty(bootstrap_indices, local_rng);
                oob_indices[i] = computeOOBIndices(bootstrap_indices, n);
                tree = make_unique<MultistateTree>(
                    positions, std::move(partition.first), num_states, tree_save_predictions,
                    std::move(partition.second), response_data, fh_weights_a, fh_weights_b,
                    supplied_initial_distribution, component_aggregation);
            }
        }

        uniform_int_distribution<size_t> dist(0, numeric_limits<size_t>::max());
        tree->initialise(data, mtry, min_node_size, max_depth, nsplits, splitrule, honest, dist(local_rng));
        // forest trees route observations directly, so remove the N-entry base allocation before growing any nodes
        tree->releasePredictionNodeIDs();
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

/*

Computes all predictions, both in-bag and OOB, result is a vector with two, four or five flattened vectors
depending on the parameters. First two vectors are always in-bag and OOB Nelson-Aalen estimators, and the
same structure applies to the remaining output vectors. If compute_initial = true, the next two vectors are
in-bag and OOB predicted initial distributions, and if compute_censoring = true, the OOB censoring predictions
are added to the result vector.

*/

vector<vector<double>> MultistateForest::computePredictions(bool compute_initial, bool compute_censoring) {
    if (component_aggregation) {
        return computeComponentPredictions(nullptr, compute_initial, compute_censoring);
    }
    const size_t num_obs = data->getNumberOfObs();
    const size_t prediction_size = num_unique_event_times * dim;

    // initialise vectors of predictions (in-bag and OOB), predicted initial distributions and censoring distributions
    vector<double> predictions(num_obs * prediction_size, 0);
    vector<double> oob_predictions(num_obs * prediction_size, 0);
    vector<double> predictions_init;
    vector<double> oob_predictions_init;
    vector<double> oob_censoring;
    if (compute_initial) {
        predictions_init.assign(num_obs * num_states, 0);
        oob_predictions_init.assign(num_obs * num_states, 0);
    }
    if (compute_censoring) {
        oob_censoring.assign(num_obs * num_unique_event_times, 0);
    }

    // resolve the derived pointers once, rather than performing a checked cast for every observation and tree
    vector<MultistateTree*> multistate_trees(ntrees);
    for (size_t tree_id = 0; tree_id < ntrees; ++tree_id) {
        multistate_trees[tree_id] = static_cast<MultistateTree*>(trees[tree_id].get());
    }
    // with left truncation, a leaf curve can be unavailable (NaN) and is then left out of the average at that time
    const bool left_truncated = data->isLeftTruncated();
    const vector<size_t>& event_censoring_time_ids = positions->grid->event_censoring_time_ids;

    #pragma omp parallel for schedule(static) num_threads(this->nworkers)
    for (size_t i = 0; i < num_obs; ++i) {
        const size_t prediction_offset = i * prediction_size;
        const size_t initial_offset = i * num_states;
        const size_t censoring_offset = i * num_unique_event_times;
        size_t num_oob_trees = 0;   // for keeping track of the number of trees where observation i is OOB
        size_t num_initial_trees = 0;       // trees whose leaf has an initial distribution (all trees without truncation)
        size_t num_oob_initial_trees = 0;   // ditto, restricted to the trees where observation i is OOB
        vector<size_t> censoring_counts;    // trees with an available curve at each time (left truncation only)
        if (compute_censoring && left_truncated) {
            censoring_counts.assign(num_unique_event_times, 0);
        }

        // compute the sum of all predictions for observation i
        for (size_t j = 0; j < ntrees; ++j) {
            MultistateTree* tree = multistate_trees[j];
            const size_t leaf_id = tree->predictionLeafID(i);
            const vector<double>& tree_prediction = tree->getNA()[leaf_id];
            const bool is_oob = oob_indices[j][i];

            for (size_t k = 0; k < prediction_size; ++k) {
                predictions[prediction_offset + k] += tree_prediction[k];
            }
            if (is_oob) {
                ++num_oob_trees;
                for (size_t k = 0; k < prediction_size; ++k) {
                    oob_predictions[prediction_offset + k] += tree_prediction[k];
                }
            }

            // a leaf without entries at time zero in itself or any ancestor (NaN) does not contribute an initial distribution
            if (compute_initial) {
                const vector<double>& tree_initial = tree->getInitDist()[leaf_id];
                if (!std::isnan(tree_initial[0])) {
                    ++num_initial_trees;
                    if (is_oob) {
                        ++num_oob_initial_trees;
                    }
                    for (size_t state = 0; state < num_states; ++state) {
                        predictions_init[initial_offset + state] += tree_initial[state];
                        if (is_oob) {
                            oob_predictions_init[initial_offset + state] += tree_initial[state];
                        }
                    }
                }
            }

            // as before, censoring predictions are OOB predictions and therefore only use OOB trees
            if (compute_censoring && is_oob) {
                const vector<double>& tree_censoring = tree->getKMCensoringFull()[leaf_id];
                for (size_t t = 0; t < num_unique_event_times; ++t) {
                    const size_t source_id = event_censoring_time_ids[t];
                    const double value = source_id < tree_censoring.size() ? tree_censoring[source_id] : 1.0;
                    if (!left_truncated) {
                        oob_censoring[censoring_offset + t] += value;
                    } else if (!std::isnan(value)) {
                        oob_censoring[censoring_offset + t] += value;
                        ++censoring_counts[t];
                    }
                }
            }
        }

        // normalise and save NA predictions
        for (size_t k = 0; k < prediction_size; ++k) {
            predictions[prediction_offset + k] /= ntrees;
            if (num_oob_trees > 0) {
                oob_predictions[prediction_offset + k] /= num_oob_trees;
            }
        }

        /*
          normalise and save initial distribution predictions, averaging over the trees with an initial distribution.
          As for the other OOB predictions, an observation without OOB trees keeps zeros; NaN marks an observation whose
          (OOB) trees all lack an initial distribution
        */
        if (compute_initial) {
            for (size_t state = 0; state < num_states; ++state) {
                if (num_initial_trees > 0) {
                    predictions_init[initial_offset + state] /= num_initial_trees;
                } else {
                    predictions_init[initial_offset + state] = numeric_limits<double>::quiet_NaN();
                }
                if (num_oob_initial_trees > 0) {
                    oob_predictions_init[initial_offset + state] /= num_oob_initial_trees;
                } else if (num_oob_trees > 0) {
                    oob_predictions_init[initial_offset + state] = numeric_limits<double>::quiet_NaN();
                }
            }
        }

        // normalise and save censoring distribution predictions (NaN where no OOB tree has an available curve)
        if (compute_censoring && num_oob_trees > 0) {
            for (size_t t = 0; t < num_unique_event_times; ++t) {
                if (!left_truncated) {
                    oob_censoring[censoring_offset + t] /= num_oob_trees;
                } else if (censoring_counts[t] > 0) {
                    oob_censoring[censoring_offset + t] /= censoring_counts[t];
                } else {
                    oob_censoring[censoring_offset + t] = numeric_limits<double>::quiet_NaN();
                }
            }
        }
    }

    // initializer-list construction copies every large vector, so append the optional results by move
    vector<vector<double>> result;
    result.reserve(2 + 2 * static_cast<size_t>(compute_initial) + static_cast<size_t>(compute_censoring));
    result.push_back(std::move(predictions));
    result.push_back(std::move(oob_predictions));
    if (compute_initial) {
        result.push_back(std::move(predictions_init));
        result.push_back(std::move(oob_predictions_init));
    }
    if (compute_censoring) {
        result.push_back(std::move(oob_censoring));
    }
    return result;
}

/*

Computes all predictions on a new dataset, result is a vector with one, two or three flattened vectors
depending on the parameters. First vector is always a flattened vector of Nelson-Aalen estimators. If
compute_initial = true, the next two vectors are 
in-bag and OOB predicted initial distributions, and if compute_censoring = true, the OOB censoring predictions
are added to the result vector.

*/

vector<vector<double>> MultistateForest::computePredictions(const Data& new_data, bool compute_initial, bool compute_censoring) {
    if (component_aggregation) {
        return computeComponentPredictions(&new_data, compute_initial, compute_censoring);
    }
    const size_t num_obs = new_data.getNumberOfObs();
    const size_t prediction_size = num_unique_event_times * dim;
    
    // initialise vectors of predicted NA estimators, initial distributions and censoring
    vector<double> predictions(num_obs * prediction_size, 0);
    vector<double> predictions_init, censoring;
    if (compute_initial) {
        predictions_init.assign(num_obs * num_states, 0);
    }
    if (compute_censoring) {
        censoring.assign(num_obs * num_unique_event_times, 0);
    }

    vector<MultistateTree*> multistate_trees(ntrees);
    for (size_t tree_id = 0; tree_id < ntrees; ++tree_id) {
        multistate_trees[tree_id] = static_cast<MultistateTree*>(trees[tree_id].get());
    }
    const bool left_truncated = data->isLeftTruncated();
    const vector<size_t>& event_censoring_time_ids = positions->grid->event_censoring_time_ids;

    #pragma omp parallel for schedule(static) num_threads(this->nworkers)
    for (size_t i = 0; i < num_obs; ++i) {
        const size_t prediction_offset = i * prediction_size;
        const size_t initial_offset = i * num_states;
        const size_t censoring_offset = i * num_unique_event_times;
        size_t num_initial_trees = 0;   // trees whose leaf has an initial distribution (all trees without truncation)
        vector<size_t> censoring_counts;    // trees with an available curve at each time (left truncation only)
        if (compute_censoring && left_truncated) {
            censoring_counts.assign(num_unique_event_times, 0);
        }

        // aggregate predictions over all trees for observation i
        for (size_t j = 0; j < ntrees; ++j) {
            MultistateTree* tree = multistate_trees[j];
            const size_t leaf_id = tree->predictionLeafID(new_data, i);
            const vector<double>& tree_prediction = tree->getNA()[leaf_id];
            for (size_t k = 0; k < prediction_size; ++k) {
                predictions[prediction_offset + k] += tree_prediction[k];
            }

            // a leaf without entries at time zero in itself or any ancestor (NaN) does not contribute an initial distribution
            if (compute_initial) {
                const vector<double>& tree_initial = tree->getInitDist()[leaf_id];
                if (!std::isnan(tree_initial[0])) {
                    ++num_initial_trees;
                    for (size_t state = 0; state < num_states; ++state) {
                        predictions_init[initial_offset + state] += tree_initial[state];
                    }
                }
            }
            if (compute_censoring) {
                const vector<double>& tree_censoring = tree->getKMCensoringFull()[leaf_id];
                for (size_t t = 0; t < num_unique_event_times; ++t) {
                    const size_t source_id = event_censoring_time_ids[t];
                    const double value = source_id < tree_censoring.size() ? tree_censoring[source_id] : 1.0;
                    if (!left_truncated) {
                        censoring[censoring_offset + t] += value;
                    } else if (!std::isnan(value)) {
                        censoring[censoring_offset + t] += value;
                        ++censoring_counts[t];
                    }
                }
            }
        }

        // normalise and save predictions
        for (size_t k = 0; k < prediction_size; ++k) {
            predictions[prediction_offset + k] /= ntrees;
        }

        // normalise and save predictions for initial distributions over the trees which have one (NaN if none has)
        if (compute_initial) {
            for (size_t state = 0; state < num_states; ++state) {
                if (num_initial_trees > 0) {
                    predictions_init[initial_offset + state] /= num_initial_trees;
                } else {
                    predictions_init[initial_offset + state] = numeric_limits<double>::quiet_NaN();
                }
            }
        }

        // normalise and save predictions for censoring distributions (NaN where no tree has an available curve)
        if (compute_censoring) {
            for (size_t t = 0; t < num_unique_event_times; ++t) {
                if (!left_truncated) {
                    censoring[censoring_offset + t] /= ntrees;
                } else if (censoring_counts[t] > 0) {
                    censoring[censoring_offset + t] /= censoring_counts[t];
                } else {
                    censoring[censoring_offset + t] = numeric_limits<double>::quiet_NaN();
                }
            }
        }
    }

    vector<vector<double>> result;
    result.reserve(1 + static_cast<size_t>(compute_initial) + static_cast<size_t>(compute_censoring));
    result.push_back(std::move(predictions));
    if (compute_initial) {
        result.push_back(std::move(predictions_init));
    }
    if (compute_censoring) {
        result.push_back(std::move(censoring));
    }
    return result;
}

// Populate leaf-level censoring estimators when they were not saved during fitting.
void MultistateForest::computePredictionsCensoring() {
    // component aggregation computes the observation-probability curves from the forest weights, not from leaf curves
    if (save_predictions || component_aggregation) {
        return;
    }
    clearVIMPCache();
    vector<string> tree_errors(ntrees);
    #pragma omp parallel for schedule(dynamic) num_threads(this->nworkers)
    for (size_t j = 0; j < ntrees; ++j) {
      try {
        MultistateTree* tree = static_cast<MultistateTree*>(trees[j].get());
        tree->computeCensoringKMLazy();
      } catch (const std::exception& error) {
        tree_errors[j] = error.what();
      }
    }
    for (const string& error : tree_errors) {
        if (!error.empty()) {
            throw runtime_error(error);
        }
    }
    save_predictions = true;
}

/*
  Error computation needs occupation probabilities and a censoring curve, not one N*T*S*S Nelson--Aalen output retained
  for the complete dataset. Average one observation at a time, immediately turn its averaged estimator into occupation
  probabilities, and reuse the large T*S*S workspace for the next observation. The rows of a block of observations are
  computed in parallel and then passed to consume, so only one block of rows is held at a time.
*/
void MultistateForest::computeErrorPredictions(const Data& new_data, const ErrorBlockConsumer& consume) {
    if (component_aggregation) {
        computeComponentErrorPredictions(new_data, consume);
        return;
    }
    if (!save_predictions) {
        computePredictionsCensoring();
    }
    const bool new_data_provided = new_data.getNumberOfObs() != 0;
    const size_t num_obs = new_data_provided ? new_data.getNumberOfObs() : data->getNumberOfObs();
    const size_t prediction_size = num_unique_event_times * dim;
    const size_t occupation_size = num_unique_event_times * num_states;
    const size_t num_censoring_times = positions->grid->censoring_times.size();

    vector<MultistateTree*> multistate_trees(ntrees);
    for (size_t tree_id = 0; tree_id < ntrees; ++tree_id) {
        multistate_trees[tree_id] = static_cast<MultistateTree*>(trees[tree_id].get());
    }

    /*
      Allocate the large workspaces before entering OpenMP so allocation failures remain ordinary C++ exceptions. Never
      create more copies than observations, which is particularly important for one-row prediction with many workers.
    */
    size_t num_error_workers = max(static_cast<size_t>(1), min(static_cast<size_t>(this->nworkers), max(static_cast<size_t>(1), num_obs)));
    const size_t block_rows = errorBlockRows(num_obs, occupation_size + num_censoring_times, num_error_workers);
    vector<double> occupation(block_rows * occupation_size, 0);
    vector<double> censoring(block_rows * num_censoring_times, 0);
    vector<vector<double>> average_na_workspaces(num_error_workers, vector<double>(prediction_size, 0));
    vector<vector<double>> average_initial_workspaces(num_error_workers, vector<double>(num_states, 0));
    vector<vector<double>> average_censoring_workspaces(num_error_workers, vector<double>(num_censoring_times, 0));
    // with left truncation, a leaf curve can be unavailable (NaN) and is then left out of the average at that time
    const bool left_truncated = data->isLeftTruncated();
    vector<vector<size_t>> censoring_count_workspaces(num_error_workers,
        vector<size_t>(left_truncated ? num_censoring_times : 0, 0));
    vector<vector<double>> previous_workspaces(num_error_workers, vector<double>(num_states, 0));
    vector<vector<double>> current_workspaces(num_error_workers, vector<double>(num_states, 0));

    for (size_t begin = 0; begin < num_obs; begin += block_rows) {
        const size_t end = min(num_obs, begin + block_rows);
        // an observation without (OOB) trees keeps all-zero rows
        fill(occupation.begin(), occupation.end(), 0);
        fill(censoring.begin(), censoring.end(), 0);

        #pragma omp parallel num_threads(num_error_workers)
        {
            size_t worker_id = static_cast<size_t>(omp_get_thread_num());
            vector<double>& average_na = average_na_workspaces[worker_id];
            vector<double>& average_initial = average_initial_workspaces[worker_id];
            vector<double>& average_censoring = average_censoring_workspaces[worker_id];
            vector<size_t>& censoring_counts = censoring_count_workspaces[worker_id];
            vector<double>& previous = previous_workspaces[worker_id];
            vector<double>& current = current_workspaces[worker_id];

            #pragma omp for schedule(static)
            for (size_t i = begin; i < end; ++i) {
                fill(average_na.begin(), average_na.end(), 0);
                fill(average_initial.begin(), average_initial.end(), 0);
                fill(average_censoring.begin(), average_censoring.end(), 0);
                fill(censoring_counts.begin(), censoring_counts.end(), 0);
                size_t contributing_trees = 0;
                size_t contributing_initial_trees = 0;   // contributing trees whose leaf has an initial distribution

                for (size_t j = 0; j < ntrees; ++j) {
                    // training errors are OOB errors; errors on new data average every tree
                    if (!new_data_provided && !oob_indices[j][i]) {
                        continue;
                    }
                    MultistateTree* tree = multistate_trees[j];
                    const size_t leaf_id = new_data_provided ? tree->predictionLeafID(new_data, i) :
                        tree->predictionLeafID(i);
                    const vector<double>& tree_na = tree->getNA()[leaf_id];
                    const vector<double>& tree_initial = tree->getInitDist()[leaf_id];
                    const vector<double>& tree_censoring = tree->getKMCensoringFull()[leaf_id];
                    ++contributing_trees;

                    for (size_t k = 0; k < prediction_size; ++k) {
                        average_na[k] += tree_na[k];
                    }
                    // a leaf without entries at time zero in itself or any ancestor (NaN) does not contribute an
                    // initial distribution
                    if (!std::isnan(tree_initial[0])) {
                        ++contributing_initial_trees;
                        for (size_t state = 0; state < num_states; ++state) {
                            average_initial[state] += tree_initial[state];
                        }
                    }
                    if (!left_truncated) {
                        for (size_t t = 0; t < num_censoring_times; ++t) {
                            average_censoring[t] += tree_censoring[t];
                        }
                    } else {
                        for (size_t t = 0; t < num_censoring_times; ++t) {
                            if (!std::isnan(tree_censoring[t])) {
                                average_censoring[t] += tree_censoring[t];
                                ++censoring_counts[t];
                            }
                        }
                    }
                }

                if (contributing_trees == 0) {
                    continue;   // preserve the existing all-zero result for an observation with no OOB trees
                }
                /*
                  without truncation every leaf has an initial distribution. With left truncation, an observation whose
                  OOB trees all lack one is treated like an observation without OOB trees in the training errors. (Such
                  trees have no estimation entries at time zero and therefore no curves either, so the weights would be
                  zero anyway; skipping the observation also avoids computing undefined occupation probabilities.)
                */
                if (!new_data_provided && contributing_initial_trees == 0) {
                    continue;
                }
                for (double& value : average_na) {
                    value /= contributing_trees;
                }
                // without any initial distribution, the occupation probabilities are undefined (NaN) here
                for (size_t state = 0; state < num_states; ++state) {
                    if (contributing_initial_trees > 0) {
                        average_initial[state] /= contributing_initial_trees;
                    } else {
                        average_initial[state] = numeric_limits<double>::quiet_NaN();
                    }
                }

                const size_t censoring_offset = (i - begin) * num_censoring_times;
                for (size_t t = 0; t < num_censoring_times; ++t) {
                    if (!left_truncated) {
                        censoring[censoring_offset + t] = average_censoring[t] / contributing_trees;
                    } else {
                        // unavailable at this time in every contributing tree: NaN gives zero weights
                        censoring[censoring_offset + t] = censoring_counts[t] > 0 ?
                            average_censoring[t] / censoring_counts[t] : numeric_limits<double>::quiet_NaN();
                    }
                }

                // occupation at zero is the averaged initial distribution
                const size_t occupation_offset = (i - begin) * occupation_size;
                copy(average_initial.begin(), average_initial.end(), previous.begin());
                copy(previous.begin(), previous.end(), occupation.begin() + occupation_offset);
                for (size_t t = 1; t < num_unique_event_times; ++t) {
                    fill(current.begin(), current.end(), 0);
                    const size_t current_matrix = t * dim;
                    const size_t previous_matrix = current_matrix - dim;
                    for (size_t from_state = 0; from_state < num_states; ++from_state) {
                        const double previous_probability = previous[from_state];
                        for (size_t to_state = 0; to_state < num_states; ++to_state) {
                            const size_t matrix_index = from_state * num_states + to_state;
                            double contribution = average_na[current_matrix + matrix_index] -
                                                  average_na[previous_matrix + matrix_index];
                            if (from_state == to_state) {
                                ++contribution;
                            }
                            current[to_state] += previous_probability * contribution;
                        }
                    }
                    copy(current.begin(), current.end(),
                         occupation.begin() + occupation_offset + t * num_states);
                    previous.swap(current);
                }
            }
        }
        consume(begin, end, occupation.data(), censoring.data());
    }
}

// function to clear all quantities related to VIMP calculation only, is called before growing the forest
// and before computing the KM censoring estimators in the leaves
void MultistateForest::clearVIMPCache() {
    vimp_cache_ready = false;
    vimp_observed_states.clear();
    vimp_uncensored.clear();
    vimp_first_endpoint_event_ids.clear();
    vimp_entry_event_ids.clear();
    vimp_tree_scorable.clear();
    vimp_tree_curves_available.clear();
    vimp_oob_indices.clear();
    vimp_oob_leaf_ids.clear();
    vimp_tree_uses_feature.clear();
    vimp_leaf_cache_ids.clear();
    vimp_leaf_occupation_probs.clear();
    vimp_leaf_event_h.clear();
    vimp_oob_endpoint_ipcw.clear();
    vimp_loo.clear();
    vimp_baseline_ready = false;
    vimp_baseline_error_type.clear();
    vimp_baseline_state_weights.clear();
    vimp_baseline_scores.clear();
}

/*
  this function computes all indices needed for computing VIMP across any feature, namely the indices
  needed in baseline computations, including populating the leaves with occupation probabilities, but
  only those needed for baseline computations, the rest are computed lazily (only when needed by e.g.
  a shuffled feature / random daughter assignment)
*/
void MultistateForest::prepareVIMPCache() {
    if (vimp_cache_ready) {
        return;
    }

    const size_t num_obs = data->getNumberOfObs();
    const size_t num_states = data->getNumberOfStates();
    const size_t num_vimp_times = num_unique_event_times;

    /*
      Use the same complete grid as the ordinary multi-state error. In particular, time zero measures changes in predicted
      initial distributions and the trapezoidal integration range is now identical for ordinary error and VIMP.
    */
    const vector<double>& vimp_event_times = positions->grid->event_times;
    // observed states from the raw response times, as in the ordinary multi-state error
    vimp_observed_states = observedStateIDsMultistate(*data, vimp_event_times);

    // vimp_uncensored[obs] is one when the final state was observed and zero when censoring occurred
    const vector<uint8_t>& censoring_states = data->getCensoringStates();
    vimp_uncensored.resize(num_obs);
    for (size_t obs = 0; obs < num_obs; ++obs) {
        vimp_uncensored[obs] = censoring_states[obs] == 0;
    }

    // compute the OOB indices (not as bools) and initialise all temporary VIMP values we need
    OOBNonBoolIndices(vimp_oob_indices, oob_indices);
    vimp_oob_leaf_ids.resize(ntrees);
    vimp_leaf_cache_ids.resize(ntrees);
    vimp_leaf_occupation_probs.resize(ntrees);
    vimp_leaf_event_h.resize(ntrees);
    vimp_oob_endpoint_ipcw.resize(ntrees);
    // the observation probability of each OOB observation at its endpoint in its own leaf (NaN if not witnessed)
    vector<vector<double>> endpoint_h(ntrees);
    vimp_tree_uses_feature.assign(ntrees, vector<bool>(data->getNumberOfFeatures(), false));

    // all trees in a forest share the same censoring grid and the exact H(t) and H(T-) lookup positions used by IPCW
    const size_t no_censoring_id = positions->grid->censoring_times.size();
    const vector<size_t>& event_censoring_ids = positions->grid->event_censoring_time_ids;

    // for the subject endpoint T_i, the largest censoring time strictly before T_i gives H(T_i-) (H(0) for an
    // absorption at time zero); recall that pure censoring times are not included in the unique event times
    const vector<double>& times = data->getTimes();
    vector<size_t> endpoint_censoring_ids(num_obs, no_censoring_id);
    vector<unsigned char> endpoint_witnessed(num_obs, 1);
    vimp_first_endpoint_event_ids.resize(num_obs);
    vimp_entry_event_ids.resize(num_obs);
    for (size_t obs = 0; obs < num_obs; ++obs) {
        double endpoint = times[data->getLastObservedTimes()[obs]];
        double entry_time = data->getEntryTime(obs);
        // determine the id of the endpoint
        vimp_first_endpoint_event_ids[obs] = static_cast<size_t>(distance(vimp_event_times.begin(), lower_bound(vimp_event_times.begin(), vimp_event_times.end(), endpoint)));
        // the state is not observed before entry (left truncation), so scoring starts at the first time at or after entry
        vimp_entry_event_ids[obs] = observedEntryEventTimeID(vimp_event_times, entry_time);
        // an absorption before entry (an observation entering after time zero in an absorbing state) gets no weight
        endpoint_witnessed[obs] = endpoint > entry_time || endpoint == 0;
        endpoint_censoring_ids[obs] = positions->endpointLeftLimitID(obs, endpoint);
    }
    const bool left_truncated = data->isLeftTruncated();
    vimp_tree_scorable.assign(ntrees, 1);
    vimp_tree_curves_available.assign(ntrees, 0);

    const size_t no_leaf_cache_id = numeric_limits<size_t>::max();
    vector<string> cache_errors(ntrees);
    #pragma omp parallel for schedule(dynamic) num_threads(this->nworkers)
    for (size_t j = 0; j < ntrees; ++j) {
      MultistateTree* tree = static_cast<MultistateTree*>(trees[j].get());
      /*
        the leaf curves on the full censoring grid are needed only here, at the score times of the original leaves and
        at the endpoints of the OOB observations. A tree without stored curves computes them now and frees them at the
        end of its iteration, so at most one tree per thread holds them
      */
      bool transient_curves = false;
      try {
        transient_curves = tree->ensureObservationCurves();
        vimp_tree_curves_available[j] = tree->observationCurvesAvailable();
        // fetch tree and initialise pointers (caches) to the different VIMP-related quantities for the
        // tree such as estimators and tree info
        const vector<vector<double>>& tree_na = tree->getNA();
        const vector<vector<double>>& tree_init = tree->getInitDist();
        vector<size_t>& leaf_cache_ids = vimp_leaf_cache_ids[j];
        leaf_cache_ids.assign(tree_na.size(), no_leaf_cache_id);
        vector<vector<double>>& occupation_cache = vimp_leaf_occupation_probs[j];
        vector<vector<double>>& event_h_cache = vimp_leaf_event_h[j];
        const vector<size_t>& tree_oob = vimp_oob_indices[j];
        const size_t num_oob_obs = tree_oob.size();
        const vector<vector<double>>& censoring_cache = tree->getKMCensoringFull();

        // here we check (in parallel) what nodes actually use the feature since if the feature
        // is never used by a particular tree, the contribution to the VIMP will be zero
        for (size_t node = 0; node < tree->getLeftDaughters().size(); ++node) {
            // ensures that we don't check terminal nodes (such nodes contain the placeholder value 0)
            if (tree->getLeftDaughters()[node] != 0) {
                vimp_tree_uses_feature[j][tree->getFeatureIDs()[node]] = true;
            }
        }

        // compute the leaf ids once and for all for OOB observations for this tree (j)
        vector<size_t>& leaf_ids = vimp_oob_leaf_ids[j];
        leaf_ids.resize(tree_oob.size());
        for (size_t row = 0; row < tree_oob.size(); ++row) {
            leaf_ids[row] = tree->predictionLeafID(tree_oob[row]);
        }

        /*
          baseline predictions and IPCW only use leaves reached by original
          OOB observations. Other occupation curves are populated lazily if
          a later feature permutation reaches them
        */
        vector<unsigned char> original_leaf(tree_na.size(), 0);
        for (size_t leaf_id : leaf_ids) {
            original_leaf[leaf_id] = 1;
        }
        for (size_t node = 0; node < tree_na.size(); ++node) {
            if (!original_leaf[node]) {
                continue;
            }
            const size_t cache_id = occupation_cache.size();
            leaf_cache_ids[node] = cache_id;
            occupation_cache.push_back(
                occupationProbabilitiesVIMP(tree_na[node], tree_init[node], num_states));
            event_h_cache.push_back(vector<double>(num_vimp_times, 1.0));
            vector<double>& event_h = event_h_cache.back();
            for (size_t t = 0; t < num_vimp_times; ++t) {
                // the leaf's probability of being under observation H(t), which is 1 before the first censoring time
                // (no_censoring_id); the weight 1 / nH(t) is formed when scoring, from the leave-one-tree-out average
                size_t censoring_id = event_censoring_ids[t];
                if (censoring_id != no_censoring_id) {
                    event_h[t] = censoring_cache[node][censoring_id];
                }
            }
        }

        // repeat the logic but for the endpoint, where the IPCW weight is 1 / nH(T_i-) after an observed absorption
        vector<double>& tree_endpoint_h = endpoint_h[j];
        tree_endpoint_h.assign(tree_oob.size(), numeric_limits<double>::quiet_NaN());
        for (size_t row = 0; row < tree_oob.size(); ++row) {
            size_t obs_id = tree_oob[row];
            if (!endpoint_witnessed[obs_id]) {
                continue;
            }
            size_t censoring_id = endpoint_censoring_ids[obs_id];
            tree_endpoint_h[row] = censoring_id == no_censoring_id ? 1.0 : censoring_cache[leaf_ids[row]][censoring_id];
        }

        /*
          with left truncation, a tree whose estimation sample has no entry at time zero has neither observation
          probabilities nor (unless supplied) initial distributions in its leaves, so it cannot score and is left out
        */
        if (left_truncated && !leaf_ids.empty()) {
            const size_t leaf_id = leaf_ids[0];
            if (std::isnan(censoring_cache[leaf_id][0]) || std::isnan(tree_init[leaf_id][0])) {
                vimp_tree_scorable[j] = 0;
            }
        }
      } catch (const std::exception& error) {
        cache_errors[j] = error.what();
      }
      if (transient_curves) {
          tree->releaseObservationCurves();
      }
    }

    for (const string& error : cache_errors) {
        if (!error.empty()) {
            clearVIMPCache();
            throw runtime_error(error);
        }
    }

    /*
      leave-one-tree-out observation probabilities (see LeaveOneTreeOutCurves in helper.h): the weight of an OOB
      observation in a tree uses H averaged over its other scorable OOB trees, so that it is the same whichever leaf of
      the tree the observation is sent to. The trees are added one at a time; within a tree the OOB observations differ
    */
    vimp_loo.reset(vimp_entry_event_ids, vimp_first_endpoint_event_ids);
    for (size_t j = 0; j < ntrees; ++j) {
        if (!vimp_tree_scorable[j]) {
            continue;
        }
        const vector<size_t>& tree_oob = vimp_oob_indices[j];
        const vector<size_t>& leaf_ids = vimp_oob_leaf_ids[j];
        #pragma omp parallel for schedule(static) num_threads(this->nworkers)
        for (size_t row = 0; row < tree_oob.size(); ++row) {
            const size_t obs_id = tree_oob[row];
            const vector<double>& event_h = vimp_leaf_event_h[j][vimp_leaf_cache_ids[j][leaf_ids[row]]];
            for (size_t t = vimp_entry_event_ids[obs_id]; t < vimp_first_endpoint_event_ids[obs_id]; ++t) {
                vimp_loo.add(obs_id, t, event_h[t]);
            }
            vimp_loo.addEndpoint(obs_id, endpoint_h[j][row]);
        }
    }
    for (size_t j = 0; j < ntrees; ++j) {
        const vector<size_t>& tree_oob = vimp_oob_indices[j];
        vector<double>& endpoint_ipcw = vimp_oob_endpoint_ipcw[j];
        endpoint_ipcw.assign(tree_oob.size(), 0);
        for (size_t row = 0; row < tree_oob.size(); ++row) {
            const size_t obs_id = tree_oob[row];
            if (!endpoint_witnessed[obs_id]) {
                continue;
            }
            const double h = vimp_loo.leaveOutEndpoint(obs_id, endpoint_h[j][row]);
            if (h > 0) {
                endpoint_ipcw[row] = 1.0 / (static_cast<double>(tree_oob.size()) * h);
            }
        }
    }

    vimp_cache_ready = true;
}

// computes the baseline score for VIMP, since this is the same across all features (used for all VIMP methods)
void MultistateForest::prepareVIMPBaseline(const string& error_type, const vector<double>& state_weights) {
    // check if the baseline VIMP quantities for this particular choice of error and state_weights have already been computed
    if (vimp_baseline_ready && vimp_baseline_error_type == error_type &&
        vimp_baseline_state_weights == state_weights) {
        return;
    }

    const size_t num_states = data->getNumberOfStates();
    const vector<double>& vimp_event_times = positions->grid->event_times;
    const size_t num_vimp_times = vimp_event_times.size();
    vector<double> baseline_scores(ntrees, 0);
    vector<string> tree_errors(ntrees);

    #pragma omp parallel for schedule(dynamic) num_threads(this->nworkers)
    for (size_t j = 0; j < ntrees; ++j) {
      try {
        if (vimp_oob_indices[j].empty() || !vimp_tree_scorable[j]) {
            continue;
        }
        // state contributions are consumed together during integration, so keep one accumulated value per time
        vector<double> score(num_vimp_times, 0);

        for (size_t row = 0; row < vimp_oob_indices[j].size(); ++row) {
            // fetch all relevant quantities for this observation
            size_t obs_id = vimp_oob_indices[j][row];
            size_t leaf_id = vimp_oob_leaf_ids[j][row];
            size_t cache_id = vimp_leaf_cache_ids[j][leaf_id];
            const vector<double>& occupation = vimp_leaf_occupation_probs[j][cache_id];
            const vector<double>& event_h = vimp_leaf_event_h[j][cache_id];
            size_t first_endpoint_event = vimp_first_endpoint_event_ids[obs_id];
            const double num_oob_obs = static_cast<double>(vimp_oob_indices[j].size());

            // the state is not observed (and has no weight) before the entry time
            for (size_t t = vimp_entry_event_ids[obs_id]; t < num_vimp_times; ++t) {
                // before the endpoint the IPCW weight is 1 / nH(t) with the leave-one-tree-out H, afterwards it is in
                // the vimp_oob_endpoint_ipcw vector
                double ipcw;
                if (t < first_endpoint_event) {
                    const double h = vimp_loo.leaveOut(obs_id, t, event_h[t]);
                    ipcw = h > 0 ? 1.0 / (num_oob_obs * h) : 0.0;
                } else {
                    ipcw = vimp_uncensored[obs_id] ? vimp_oob_endpoint_ipcw[j][row] : 0.0;
                }
                if (ipcw == 0) {
                    continue;
                }

                // compute the selected prediction loss
                size_t time_offset = t * num_states;
                size_t observed_state = vimp_observed_states[obs_id * num_vimp_times + t];
                if (error_type == "brier") {
                    double contribution = 0;
                    for (size_t k = 0; k < num_states; ++k) {
                        size_t offset = time_offset + k;
                        double prediction = occupation[offset];
                        double residual = k == observed_state ? 1.0 - prediction : prediction;
                        contribution += residual * residual * state_weights[k];
                    }
                    score[t] += ipcw * contribution;
                } else if (error_type == "spherical" && observed_state < num_states) {
                    score[t] += ipcw * sphericalLossVIMP(occupation, time_offset, observed_state, state_weights);
                } else if (error_type == "kl" && observed_state < num_states && state_weights[observed_state] != 0) {
                    size_t offset = time_offset + observed_state;
                    score[t] -= ipcw * log(probabilityForLogScore(occupation[offset])) * state_weights[observed_state];
                }
            }
        }
        // save the baseline score, which is the same across all features
        baseline_scores[j] = computeIntegratedScore(score, vimp_event_times).second;
      } catch (const std::exception& error) {
        tree_errors[j] = error.what();
      }
    }

    for (const string& error : tree_errors) {
        if (!error.empty()) {
            throw runtime_error(error);
        }
    }

    vimp_baseline_scores = std::move(baseline_scores);
    vimp_baseline_error_type = error_type;
    vimp_baseline_state_weights = state_weights;
    vimp_baseline_ready = true;
}

// simply a wrapper function for the two functions above with some messages
void MultistateForest::prepareVIMPComputation(size_t feature, const string& error_type,
                                              const vector<double>& state_weights) {
    if (error_type != "brier" && error_type != "kl" && error_type != "spherical") {
        throw runtime_error("Unknown choice of loss function. Choose 'brier', 'kl', or 'spherical'");
    }
    const size_t num_states = data->getNumberOfStates();
    if (state_weights.size() != num_states) {
        throw runtime_error("The number of state weights must equal the number of states");
    }
    if (ntrees == 0) {
        throw runtime_error("Cannot compute VIMP for a forest with zero trees");
    }
    if (feature >= data->getNumberOfFeatures()) {
        throw runtime_error("VIMP feature index is out of range");
    }
    if (num_unique_event_times <= 1) {
        throw runtime_error("Cannot compute multi-state VIMP without observed event times");
    }
    // the leaf curves are computed tree by tree in prepareVIMPCache when the trees do not hold them
    if (component_aggregation) {
        prepareLeafEstimators(false);
    }
    prepareVIMPCache();
    prepareVIMPBaseline(error_type, state_weights);
}

bool MultistateForest::vimpObservationCurvesAvailable() {
    if (component_aggregation) {
        prepareLeafEstimators(false);
    }
    prepareVIMPCache();
    for (unsigned char available : vimp_tree_curves_available) {
        if (available) {
            return true;
        }
    }
    return false;
}

// computes VIMP contribution for a single tree (tree_id) given the predicted VIMP leafs and the baseline values
// computed earlier
double MultistateForest::computeVIMPForLeafAssignments(size_t tree_id, const vector<size_t>& prediction_leaf_ids,
                                                       const string& error_type,
                                                       const vector<double>& state_weights, vector<double>& score) {
    const vector<size_t>& tree_oob = vimp_oob_indices[tree_id];
    if (prediction_leaf_ids.size() != tree_oob.size()) {
        throw runtime_error("Internal error: VIMP leaf assignments do not match the OOB sample");
    }

    // fetch tree and all relevant tree info
    MultistateTree* tree = static_cast<MultistateTree*>(trees[tree_id].get());
    const size_t num_states = data->getNumberOfStates();
    const vector<double>& vimp_event_times = positions->grid->event_times;
    const size_t num_score_event_times = vimp_event_times.size();
    const size_t no_leaf_cache_id = numeric_limits<size_t>::max();
    vector<size_t>& leaf_cache_ids = vimp_leaf_cache_ids[tree_id];
    vector<vector<double>>& occupation_cache = vimp_leaf_occupation_probs[tree_id];
    vector<vector<double>>& event_h_cache = vimp_leaf_event_h[tree_id];
    const vector<vector<double>>& tree_na = tree->getNA();
    const vector<vector<double>>& tree_init = tree->getInitDist();

    // here we compute occupation probabilities in a leaf if these have not already
    // been computed earlier when we prepared the baseline (in prepareVIMPCache)
    for (size_t leaf_id : prediction_leaf_ids) {
        if (leaf_id >= leaf_cache_ids.size()) {
            throw runtime_error("Internal error: VIMP routed an observation to an invalid leaf");
        }
        if (leaf_cache_ids[leaf_id] == no_leaf_cache_id) {
            leaf_cache_ids[leaf_id] = occupation_cache.size();
            occupation_cache.push_back(
                occupationProbabilitiesVIMP(tree_na[leaf_id], tree_init[leaf_id], num_states));
            // perturbed leaves only need occupation probabilities; keep cache indices aligned with an empty H entry
            event_h_cache.push_back(vector<double>());
        }
    }

    // fetch IPCW values and leaf IDs for the tree
    score.assign(num_score_event_times, 0);
    const vector<size_t>& original_leaf_ids = vimp_oob_leaf_ids[tree_id];

    for (size_t row = 0; row < tree_oob.size(); ++row) {
        const size_t obs_id = tree_oob[row];
        const size_t original_cache_id = leaf_cache_ids[original_leaf_ids[row]];
        const size_t prediction_cache_id = leaf_cache_ids[prediction_leaf_ids[row]];

        // the state is not observed (and has no weight) before the entry time
        for (size_t t = vimp_entry_event_ids[obs_id]; t < num_score_event_times; ++t) {
            /*
              below the endpoint the weight is 1 / nH(t) with the leave-one-tree-out H of the observation, which is
              the same whichever leaf the observation is sent to; after the endpoint it is the endpoint IPCW value if
              the observation is uncensored, and zero if it is censored, so that it contributes zero to the score
            */
            double ipcw;
            if (t < vimp_first_endpoint_event_ids[obs_id]) {
                const double h = vimp_loo.leaveOut(obs_id, t, event_h_cache[original_cache_id][t]);
                ipcw = h > 0 ? 1.0 / (static_cast<double>(tree_oob.size()) * h) : 0.0;
            } else {
                ipcw = vimp_uncensored[obs_id] ? vimp_oob_endpoint_ipcw[tree_id][row] : 0.0;
            }
            if (ipcw == 0) {
                continue;
            }
            const size_t time_offset = t * num_states;
            const size_t observed_state = vimp_observed_states[obs_id * num_score_event_times + t];
            if (error_type == "brier") {
                double contribution = 0;
                for (size_t state = 0; state < num_states; ++state) {
                    const size_t offset = time_offset + state;
                    const double prediction = occupation_cache[prediction_cache_id][offset];
                    const double residual = state == observed_state ?
                        1.0 - prediction : prediction;
                    contribution += residual * residual * state_weights[state];
                }
                score[t] += ipcw * contribution;
            } else if (error_type == "spherical" && observed_state < num_states) {
                score[t] += ipcw * sphericalLossVIMP(
                    occupation_cache[prediction_cache_id], time_offset, observed_state, state_weights);
            } else if (error_type == "kl" && observed_state < num_states &&
                       state_weights[observed_state] != 0) {
                const size_t offset = time_offset + observed_state;
                score[t] -= ipcw * log(probabilityForLogScore(
                    occupation_cache[prediction_cache_id][offset])) * state_weights[observed_state];
            }
        }
    }

    // finally, compute VIMP for this tree (we use the normalised version by convention)
    return computeIntegratedScore(score, vimp_event_times).second - vimp_baseline_scores[tree_id];
}

// computes VIMP for multi-state forests using permutation of the feature values across OOB observations
double MultistateForest::computeVIMPPermute(size_t feature, int feature_seed, const string& error_type, const vector<double>& state_weights) {
    vector<double> tree_vimp;
    vector<unsigned char> tree_valid;
    computeVIMPTreesPermute(feature, feature_seed, error_type, state_weights, tree_vimp, tree_valid);
    return aggregateTreeVIMP(tree_vimp, tree_valid);
}

// the VIMP contribution of every tree and whether the tree can score (has OOB observations and leaf curves)
void MultistateForest::computeVIMPTreesPermute(size_t feature, int feature_seed, const string& error_type,
                                               const vector<double>& state_weights, vector<double>& tree_vimp,
                                               vector<unsigned char>& tree_valid) {
    prepareVIMPComputation(feature, error_type, state_weights);

    tree_vimp.assign(ntrees, 0);
    tree_valid.assign(ntrees, 0);
    vector<string> tree_errors(ntrees);

    #pragma omp parallel num_threads(this->nworkers)
    {
        vector<double> shuffled_oob_values;
        vector<size_t> shuffled_leaf_ids;
        vector<double> score_shuffled;

        #pragma omp for schedule(dynamic)
        for (size_t i = 0; i < ntrees; ++i) {
          try {
            // fetch tree and the indices for its OOB observations
            MultistateTree* tree = static_cast<MultistateTree*>(trees[i].get());
            const vector<size_t>& tree_oob_indices = vimp_oob_indices[i];
            const size_t num_oob_obs = tree_oob_indices.size();
            if (num_oob_obs == 0 || !vimp_tree_scorable[i]) continue;
            tree_valid[i] = 1;
            // if the feature is never split upon, the VIMP contribution is zero, 
            // and the tree can be safely skipped
            if (!vimp_tree_uses_feature[i][feature]) {
                continue;
            }

            // fetch feature values and shuffle these
            shuffled_oob_values.resize(num_oob_obs);
            for (size_t j = 0; j < num_oob_obs; ++j) {
                shuffled_oob_values[j] = data->get_x(tree_oob_indices[j], feature);
            }
            mt19937 local_rng = makeVIMPTreeRNG(feature_seed, i);
            shuffle(shuffled_oob_values.begin(), shuffled_oob_values.end(), local_rng);

            // compute the leaf that the shuffled observation ends up and check whether it is the same
            // as the original one, in which case we may again skip the VIMP computation entirely
            const vector<size_t>& original_leaf_ids = vimp_oob_leaf_ids[i];
            shuffled_leaf_ids.resize(num_oob_obs);
            bool any_leaf_changed = false;
            for (size_t j = 0; j < num_oob_obs; ++j) {
                shuffled_leaf_ids[j] = tree->predictionLeafIDPermuted(tree_oob_indices[j], feature, shuffled_oob_values[j]);
                any_leaf_changed = any_leaf_changed || shuffled_leaf_ids[j] != original_leaf_ids[j];
            }
            if (!any_leaf_changed) {
                continue;
            }

            // this is where the actual tree VIMP computation takes place
            tree_vimp[i] = computeVIMPForLeafAssignments(i, shuffled_leaf_ids, error_type, state_weights, score_shuffled);
          } catch (const std::exception& error) {
            tree_errors[i] = error.what();
          }
        }
    }

    for (const string& error : tree_errors) {
        if (!error.empty()) {
            throw runtime_error(error);
        }
    }
}

// computes VIMP for multi-state forests using random daughter assignment when the feature of interest
// is encountered across OOB observations
double MultistateForest::computeVIMPRandom(size_t feature, int feature_seed, const string& error_type, const vector<double>& state_weights) {
    vector<double> tree_vimp;
    vector<unsigned char> tree_valid;
    computeVIMPTreesRandom(feature, feature_seed, error_type, state_weights, tree_vimp, tree_valid);
    return aggregateTreeVIMP(tree_vimp, tree_valid);
}

void MultistateForest::computeVIMPTreesRandom(size_t feature, int feature_seed, const string& error_type,
                                              const vector<double>& state_weights, vector<double>& tree_vimp,
                                              vector<unsigned char>& tree_valid) {
    prepareVIMPComputation(feature, error_type, state_weights);

    tree_vimp.assign(ntrees, 0);
    tree_valid.assign(ntrees, 0);
    vector<string> tree_errors(ntrees);

    #pragma omp parallel num_threads(this->nworkers)
    {
        vector<size_t> random_leaf_ids;
        vector<double> score_random;

        #pragma omp for schedule(dynamic)
        for (size_t i = 0; i < ntrees; ++i) {
          try {
            // fetch tree and the indices for its OOB observations
            MultistateTree* tree = static_cast<MultistateTree*>(trees[i].get());
            const vector<size_t>& tree_oob = vimp_oob_indices[i];
            const size_t num_oob_obs = tree_oob.size();
            if (num_oob_obs == 0 || !vimp_tree_scorable[i]) {
                continue;
            }
            tree_valid[i] = 1;
            // if the feature is never split upon, the VIMP contribution is zero, 
            // and the tree can be safely skipped
            if (!vimp_tree_uses_feature[i][feature]) {
                continue;
            }

            // compute the leaf that the observation ends up after random daughter assignment and check whether
            // it is the same as the original one, in which case we may again skip the VIMP computation entirely
            mt19937 local_rng = makeVIMPTreeRNG(feature_seed, i);
            const vector<size_t>& original_leaf_ids = vimp_oob_leaf_ids[i];
            random_leaf_ids.resize(num_oob_obs);
            bool any_leaf_changed = false;
            for (size_t row = 0; row < num_oob_obs; ++row) {
                random_leaf_ids[row] = tree->predictionLeafIDVIMP(tree_oob[row], feature, local_rng);
                any_leaf_changed = any_leaf_changed || random_leaf_ids[row] != original_leaf_ids[row];
            }
            if (!any_leaf_changed) {
                continue;
            }

            // this is where the actual tree VIMP computation takes place
            tree_vimp[i] = computeVIMPForLeafAssignments(i, random_leaf_ids, error_type, state_weights, score_random);
          } catch (const std::exception& error) {
            tree_errors[i] = error.what();
          }
        }
    }

    for (const string& error : tree_errors) {
        if (!error.empty()) {
            throw runtime_error(error);
        }
    }
}

// aggregates VIMP over the whole forest: the average contribution of the trees which can score
double MultistateForest::aggregateTreeVIMP(const vector<double>& tree_vimp, const vector<unsigned char>& tree_valid) const {
    double total_vimp = 0;
    size_t valid_trees = 0;
    for (size_t i = 0; i < ntrees; ++i) {
        if (tree_valid[i]) {
            total_vimp += tree_vimp[i];
            ++valid_trees;
        }
    }
    if (valid_trees == 0) {
        throw runtime_error("Cannot compute VIMP without OOB observations");
    }
    return total_vimp / static_cast<double>(valid_trees);
}

// component aggregation
//--------------------------------------------------------------------------------------

/*
  Component aggregation averages the components of the leaf estimators rather than the estimators: with the forest
  weights w_i of an observation (see ComponentWeights), the Nelson--Aalen increments are

      dA_jk(t) = sum_i w_i dN_ijk(t) / sum_i w_i Y_ij(t),

  the initial distribution is the weighted share of the observations entering at time zero in each state, and the
  probability of being under observation is the product-limit construction of observationProbabilityCurve for the
  weighted sample. These are the leaf estimators of a single tree (where the weights are equal within the leaf), and
  the forest computes them from the leaf memberships at prediction time. All counts are integers (the weights in
  units), computed with the same operations as the leaf estimators, so a forest of one tree reproduces its leaf
  estimators exactly. A weighted sample without entries at time zero uses the nearest ancestors of the leaves with
  such entries, weighted in the same way, as a leaf uses its nearest ancestor.
*/

void MultistateForest::prepareComponentWorkspace(ComponentWorkspace& workspace) const {
    const size_t num_obs = data->getNumberOfObs();
    workspace.nodes.reserve(ntrees);
    workspace.ancestor_nodes.reserve(ntrees);
    workspace.weights.prepare(num_obs);
    workspace.ancestor_weights.prepare(num_obs);
    workspace.jumps.assign(num_unique_event_times * dim, 0);
    workspace.at_risk.assign(num_unique_event_times * num_states, 0);
    workspace.censored.assign(num_unique_event_times * num_states, 0);
    workspace.entered.assign(num_unique_event_times * num_states, 0);
    workspace.current_at_risk.assign(num_states, 0);
}

// mirrors computeMultistateQuantities (addObservationToQuantities and materialiseAtRisk) and leafNA of the trees
void MultistateForest::componentNelsonAalen(const ComponentWeights& weights, ComponentWorkspace& workspace,
                                            double* result) const {
    const MultistateResponseData& response = *response_data;
    const size_t risk_size = num_unique_event_times * num_states;
    const bool delayed_entry = response.has_delayed_entry;
    vector<int64_t>& jumps = workspace.jumps;
    vector<int64_t>& at_risk = workspace.at_risk;
    vector<int64_t>& censored = workspace.censored;
    vector<int64_t>& entered = workspace.entered;
    fill(jumps.begin(), jumps.end(), 0);
    fill(at_risk.begin(), at_risk.end(), 0);
    fill(censored.begin(), censored.end(), 0);
    if (delayed_entry) {
        fill(entered.begin(), entered.end(), 0);
    }

    for (uint32_t observation : weights.touched) {
        const int64_t weight = weights.units[observation];
        const size_t entry_id = response.entry_risk_ids[observation];
        if (entry_id < num_states) {
            at_risk[entry_id] += weight;
        } else if (delayed_entry && entry_id < risk_size) {
            entered[entry_id] += weight;
        }
        const size_t censoring_id = response.censoring_risk_ids[observation];
        if (censoring_id < risk_size) {
            censored[censoring_id] += weight;
        }
        for (size_t j = response.transition_offsets[observation]; j < response.transition_offsets[observation + 1]; ++j) {
            jumps[response.transition_ids[j]] += weight;
        }
    }

    // the weighted numbers at risk, as in materialiseAtRisk
    vector<int64_t>& current = workspace.current_at_risk;
    copy(at_risk.begin(), at_risk.begin() + num_states, current.begin());
    for (size_t t = 1; t < num_unique_event_times; ++t) {
        const size_t previous_jump_index = (t - 1) * dim;
        for (const MultistateValidJumpInfo& jump : response.valid_jumps) {
            const int64_t count = jumps[previous_jump_index + jump.matrix_index];
            if (count != 0) {
                current[jump.from_state] -= count;
                current[jump.to_state] += count;
            }
        }
        const size_t risk_index = t * num_states;
        if (delayed_entry) {
            for (size_t state = 0; state < num_states; ++state) {
                current[state] += entered[risk_index + state];
            }
        }
        for (size_t state = 0; state < num_states; ++state) {
            current[state] -= censored[risk_index + state];
            at_risk[risk_index + state] = current[state];
        }
    }

    // the weighted Nelson--Aalen estimator, as in leafNA
    fill(result, result + num_unique_event_times * dim, 0.0);
    for (size_t t = 1; t < num_unique_event_times; ++t) {
        const size_t matrix_index = t * dim;
        copy(result + matrix_index - dim, result + matrix_index, result + matrix_index);
        for (const MultistateValidJumpInfo& jump : response.valid_jumps) {
            const int64_t count = jumps[matrix_index + jump.matrix_index];
            const int64_t number_at_risk = at_risk[t * num_states + jump.from_state];
            if (count != 0 && number_at_risk != 0) {
                const double increment = static_cast<double>(count) / static_cast<double>(number_at_risk);
                result[matrix_index + jump.matrix_index] += increment;
                result[matrix_index + jump.from_state * num_states + jump.from_state] -= increment;
            }
        }
    }
}

bool MultistateForest::collectAncestorWeights(ComponentWorkspace& workspace) const {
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

// mirrors computeInitialDist of the trees (and zeroEntryDistribution for the ancestor fallback)
bool MultistateForest::componentInitialDistribution(ComponentWorkspace& workspace, double* result) const {
    if (supplied_initial_distribution != nullptr) {
        copy(supplied_initial_distribution->begin(), supplied_initial_distribution->end(), result);
        return true;
    }
    const vector<size_t>& entry_risk_ids = response_data->entry_risk_ids;
    vector<int64_t>& counts = workspace.current_at_risk;
    fill(counts.begin(), counts.end(), 0);
    int64_t num_zero_entries = 0;
    for (uint32_t observation : workspace.weights.touched) {
        const size_t entry_id = entry_risk_ids[observation];
        if (entry_id < num_states) {
            counts[entry_id] += workspace.weights.units[observation];
            num_zero_entries += workspace.weights.units[observation];
        }
    }
    if (num_zero_entries > 0) {
        const double inverse_num_obs = 1.0 / static_cast<double>(num_zero_entries);
        for (size_t state = 0; state < num_states; ++state) {
            result[state] = static_cast<double>(counts[state]) * inverse_num_obs;
        }
        return true;
    }

    // no weighted entry at time zero: the nearest ancestors with such entries, or unavailable (NaN) without any
    if (!collectAncestorWeights(workspace)) {
        fill(result, result + num_states, numeric_limits<double>::quiet_NaN());
        return false;
    }
    fill(counts.begin(), counts.end(), 0);
    num_zero_entries = 0;
    for (uint32_t observation : workspace.ancestor_weights.touched) {
        const size_t entry_id = entry_risk_ids[observation];
        if (entry_id < num_states) {
            counts[entry_id] += workspace.ancestor_weights.units[observation];
            num_zero_entries += workspace.ancestor_weights.units[observation];
        }
    }
    for (size_t state = 0; state < num_states; ++state) {
        result[state] = static_cast<double>(counts[state]) / static_cast<double>(num_zero_entries);
    }
    return true;
}

// mirrors the leaf curves of the trees (computeCensoringKMExternal and computeLeafEstimatorsLazy)
void MultistateForest::componentObservationCurve(ComponentWorkspace& workspace) const {
    const size_t num_censoring_times = positions->grid->censoring_times.size();
    const vector<uint8_t>& censoring_states = data->getCensoringStates();
    bool has_zero_entries = false;
    weightedObservationProbabilityCurve(num_censoring_times, workspace.weights.touched, workspace.weights.units,
                                        workspace.weights.total, positions->censoring_entry_ids,
                                        positions->censoring_endpoint_ids, censoring_states, has_zero_entries,
                                        workspace.curve, workspace.curve_records);
    if (!data->isLeftTruncated() || has_zero_entries) {
        return;
    }
    if (!collectAncestorWeights(workspace)) {
        workspace.curve.reset(numeric_limits<double>::quiet_NaN());
        return;
    }
    weightedObservationProbabilityCurve(num_censoring_times, workspace.ancestor_weights.touched,
                                        workspace.ancestor_weights.units, workspace.ancestor_weights.total,
                                        positions->censoring_entry_ids, positions->censoring_endpoint_ids,
                                        censoring_states, has_zero_entries, workspace.curve, workspace.curve_records);
}

/*
  The component-aggregated predictions, with the layouts of computePredictions: for the training data (new_data is
  nullptr) the Nelson--Aalen estimators of all trees and of the OOB trees, the initial distributions of all trees and of
  the OOB trees if compute_initial, and the OOB observation probabilities at the event times if compute_censoring; for
  new data, those of all trees. As for estimator aggregation, the OOB estimates of an observation without OOB trees are
  zero, and an unavailable initial distribution or observation probability is NaN
*/
vector<vector<double>> MultistateForest::computeComponentPredictions(const Data* new_data, bool compute_initial,
                                                                     bool compute_censoring) {
    const bool training = new_data == nullptr;
    const size_t num_obs = training ? data->getNumberOfObs() : new_data->getNumberOfObs();
    const size_t prediction_size = num_unique_event_times * dim;
    const size_t num_censoring_times = positions->grid->censoring_times.size();
    const vector<size_t>& event_censoring_time_ids = positions->grid->event_censoring_time_ids;

    vector<double> predictions(num_obs * prediction_size, 0);
    vector<double> oob_predictions(training ? num_obs * prediction_size : 0, 0);
    vector<double> predictions_init;
    vector<double> oob_predictions_init;
    vector<double> censoring;
    if (compute_initial) {
        predictions_init.assign(num_obs * num_states, 0);
        if (training) {
            oob_predictions_init.assign(num_obs * num_states, 0);
        }
    }
    if (compute_censoring) {
        censoring.assign(num_obs * num_unique_event_times, 0);
    }

    // allocate the workspaces before entering OpenMP, never more of them than observations
    const size_t num_workers = max(static_cast<size_t>(1), min(static_cast<size_t>(this->nworkers), num_obs));
    vector<ComponentWorkspace> workspaces(num_workers);
    for (ComponentWorkspace& workspace : workspaces) {
        prepareComponentWorkspace(workspace);
    }
    vector<vector<size_t>> leaf_workspaces(num_workers, vector<size_t>(ntrees, 0));
    vector<string> worker_errors(num_workers);

    #pragma omp parallel num_threads(num_workers)
    {
        const size_t worker_id = static_cast<size_t>(omp_get_thread_num());
        ComponentWorkspace& workspace = workspaces[worker_id];
        vector<size_t>& leaf_ids = leaf_workspaces[worker_id];

        #pragma omp for schedule(dynamic, 16)
        for (size_t i = 0; i < num_obs; ++i) {
          if (!worker_errors[worker_id].empty()) {
              continue;
          }
          try {
            for (size_t j = 0; j < ntrees; ++j) {
                leaf_ids[j] = training ? trees[j]->predictionLeafID(i) : trees[j]->predictionLeafID(*new_data, i);
            }

            // the estimators of all trees
            workspace.nodes.clear();
            for (size_t j = 0; j < ntrees; ++j) {
                workspace.nodes.emplace_back(trees[j].get(), leaf_ids[j]);
            }
            collectComponentWeights(workspace.nodes, workspace.weights);
            componentNelsonAalen(workspace.weights, workspace, predictions.data() + i * prediction_size);
            if (compute_initial) {
                componentInitialDistribution(workspace, predictions_init.data() + i * num_states);
            }
            if (training) {
                // the OOB estimators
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
                componentNelsonAalen(workspace.weights, workspace, oob_predictions.data() + i * prediction_size);
                if (compute_initial) {
                    componentInitialDistribution(workspace, oob_predictions_init.data() + i * num_states);
                }
            }
            if (compute_censoring) {
                componentObservationCurve(workspace);
                double* row = censoring.data() + i * num_unique_event_times;
                for (size_t t = 0; t < num_unique_event_times; ++t) {
                    const size_t source_id = event_censoring_time_ids[t];
                    row[t] = source_id < num_censoring_times ? workspace.curve.at(source_id) : 1.0;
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

    vector<vector<double>> result;
    result.reserve(2 + 2 * static_cast<size_t>(compute_initial) + static_cast<size_t>(compute_censoring));
    result.push_back(std::move(predictions));
    if (training) {
        result.push_back(std::move(oob_predictions));
    }
    if (compute_initial) {
        result.push_back(std::move(predictions_init));
        if (training) {
            result.push_back(std::move(oob_predictions_init));
        }
    }
    if (compute_censoring) {
        result.push_back(std::move(censoring));
    }
    return result;
}

/*
  The component-aggregated occupation probabilities and observation probabilities used by the errors (see
  computeErrorPredictions), a block of observations at a time. The observation-probability curve of an observation is
  passed in compressed form (see MultistateScoreAccumulator): its values at the event times and its left limit at the
  observation's endpoint, which are all the weights need. As for estimator aggregation, the training (OOB) errors leave
  out an observation without OOB trees or without an initial distribution (with an all-zero occupation row), and an
  observation of new data without an initial distribution gets NaN occupation probabilities
*/
void MultistateForest::computeComponentErrorPredictions(const Data& new_data, const ErrorBlockConsumer& consume) {
    const bool new_data_provided = new_data.getNumberOfObs() != 0;
    const Data& score_data = new_data_provided ? new_data : *data;
    const size_t num_obs = score_data.getNumberOfObs();
    unique_ptr<MultistatePositions> new_positions;
    if (new_data_provided) {
        new_positions = make_unique<MultistatePositions>(new_data, positions->grid);
    }
    const MultistatePositions& score_positions = new_data_provided ? *new_positions : *positions;

    const size_t prediction_size = num_unique_event_times * dim;
    const size_t occupation_size = num_unique_event_times * num_states;
    const size_t row_size = num_unique_event_times + 1;
    const size_t num_censoring_times = positions->grid->censoring_times.size();
    const vector<size_t>& event_censoring_time_ids = positions->grid->event_censoring_time_ids;
    const vector<double>& times = score_data.getTimes();
    const vector<size_t>& last_observed_times = score_data.getLastObservedTimes();
    const size_t num_workers = max(static_cast<size_t>(1), min(static_cast<size_t>(this->nworkers), num_obs));
    const size_t block_rows = errorBlockRows(num_obs, occupation_size + row_size, num_workers);
    vector<double> occupation(block_rows * occupation_size, 0);
    vector<double> compressed(block_rows * row_size, 0);
    vector<ComponentWorkspace> workspaces(num_workers);
    for (ComponentWorkspace& workspace : workspaces) {
        prepareComponentWorkspace(workspace);
    }
    vector<vector<size_t>> leaf_workspaces(num_workers, vector<size_t>(ntrees, 0));
    vector<vector<double>> na_workspaces(num_workers, vector<double>(prediction_size, 0));
    vector<vector<double>> initial_workspaces(num_workers, vector<double>(num_states, 0));
    vector<vector<double>> previous_workspaces(num_workers, vector<double>(num_states, 0));
    vector<vector<double>> current_workspaces(num_workers, vector<double>(num_states, 0));
    vector<string> worker_errors(num_workers);

    for (size_t begin = 0; begin < num_obs; begin += block_rows) {
        const size_t end = min(num_obs, begin + block_rows);
        // an unscored observation keeps all-zero occupation probabilities
        fill(occupation.begin(), occupation.end(), 0);
        fill(compressed.begin(), compressed.end(), 0);

        #pragma omp parallel num_threads(num_workers)
        {
            const size_t worker_id = static_cast<size_t>(omp_get_thread_num());
            ComponentWorkspace& workspace = workspaces[worker_id];
            vector<size_t>& leaf_ids = leaf_workspaces[worker_id];
            vector<double>& na = na_workspaces[worker_id];
            vector<double>& initial = initial_workspaces[worker_id];
            vector<double>& previous = previous_workspaces[worker_id];
            vector<double>& current = current_workspaces[worker_id];

            #pragma omp for schedule(dynamic, 16)
            for (size_t i = begin; i < end; ++i) {
              if (!worker_errors[worker_id].empty()) {
                  continue;
              }
              try {
                double* row = compressed.data() + (i - begin) * row_size;
                const size_t left_limit_id = score_positions.endpointLeftLimitID(i, times[last_observed_times[i]]);

                workspace.nodes.clear();
                for (size_t j = 0; j < ntrees; ++j) {
                    // training errors are OOB errors; errors on new data use every tree
                    if (!new_data_provided && !oob_indices[j][i]) {
                        continue;
                    }
                    const size_t leaf_id = new_data_provided ? trees[j]->predictionLeafID(new_data, i) :
                        trees[j]->predictionLeafID(i);
                    workspace.nodes.emplace_back(trees[j].get(), leaf_id);
                }
                bool scored = !workspace.nodes.empty();
                if (scored) {
                    collectComponentWeights(workspace.nodes, workspace.weights);
                    const bool initial_available = componentInitialDistribution(workspace, initial.data());
                    scored = new_data_provided || initial_available;
                }
                if (!scored) {
                    // the compressed curve of an all-zero full-grid curve, as an unscored observation has with
                    // estimators
                    for (size_t t = 0; t < num_unique_event_times; ++t) {
                        row[t] = event_censoring_time_ids[t] < num_censoring_times ? 0.0 : 1.0;
                    }
                    row[num_unique_event_times] = left_limit_id < num_censoring_times ? 0.0 : 1.0;
                    continue;
                }

                // occupation probabilities: the initial distribution times the product integral of the estimator
                componentNelsonAalen(workspace.weights, workspace, na.data());
                const size_t occupation_offset = (i - begin) * occupation_size;
                copy(initial.begin(), initial.end(), previous.begin());
                copy(previous.begin(), previous.end(), occupation.begin() + occupation_offset);
                for (size_t t = 1; t < num_unique_event_times; ++t) {
                    fill(current.begin(), current.end(), 0);
                    const size_t current_matrix = t * dim;
                    const size_t previous_matrix = current_matrix - dim;
                    for (size_t from_state = 0; from_state < num_states; ++from_state) {
                        const double previous_probability = previous[from_state];
                        for (size_t to_state = 0; to_state < num_states; ++to_state) {
                            const size_t matrix_index = from_state * num_states + to_state;
                            double contribution = na[current_matrix + matrix_index] -
                                                  na[previous_matrix + matrix_index];
                            if (from_state == to_state) {
                                ++contribution;
                            }
                            current[to_state] += previous_probability * contribution;
                        }
                    }
                    copy(current.begin(), current.end(), occupation.begin() + occupation_offset + t * num_states);
                    previous.swap(current);
                }

                // the observation probabilities at the event times and just before the endpoint
                componentObservationCurve(workspace);
                for (size_t t = 0; t < num_unique_event_times; ++t) {
                    const size_t source_id = event_censoring_time_ids[t];
                    row[t] = source_id < num_censoring_times ? workspace.curve.at(source_id) : 1.0;
                }
                row[num_unique_event_times] = left_limit_id < num_censoring_times ?
                    workspace.curve.at(left_limit_id) : 1.0;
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
        consume(begin, end, occupation.data(), compressed.data());
    }
}

void MultistateForest::prepareLeafEstimators(bool with_curves) {
    if (!component_aggregation) {
        return;
    }
    vector<string> tree_errors(ntrees);
    #pragma omp parallel for schedule(dynamic) num_threads(this->nworkers)
    for (size_t j = 0; j < ntrees; ++j) {
      try {
        MultistateTree* tree = static_cast<MultistateTree*>(trees[j].get());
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

void MultistateForest::releaseLeafEstimators() {
    if (!component_aggregation) {
        return;
    }
    // the variable importance caches hold leaf curves as well
    clearVIMPCache();
    for (unique_ptr<Tree>& tree : trees) {
        static_cast<MultistateTree*>(tree.get())->releaseLeafEstimators();
    }
}
