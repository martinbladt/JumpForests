/*

Functions for multi-state trees

*/

#include "TreeMultistate.h"
#include "TreeSurvival.h"
#include <cmath>
#include <map>

namespace {

/*
  Fleming--Harrington statistics are unchanged when all weights for one transition are multiplied by a common
  positive constant. Work on the log scale and normalise the largest usable weight to one. This avoids losing an
  otherwise valid statistic when large exponents make every raw pow() result underflow to zero.
*/
long double flemingHarringtonLogWeight(double occupation_probability, double a, double b) {
    long double probability = static_cast<long double>(occupation_probability);
    long double log_weight = 0;
    if (a > 0) {
        if (probability <= 0) {
            return -numeric_limits<long double>::infinity();
        }
        log_weight += static_cast<long double>(a) * log(probability);
    }
    if (b > 0) {
        if (probability >= 1) {
            return -numeric_limits<long double>::infinity();
        }
        log_weight += static_cast<long double>(b) * log1p(-probability);
    }
    return log_weight;
}

}


// constructor for MultistateTree
//--------------------------------------------------------------------------------------

// estimation_indices is only used for honest trees, and response_data is only supplied by forests
MultistateTree::MultistateTree(shared_ptr<const MultistatePositions> positions, vector<size_t> subset_indices,
                               uint8_t num_states, bool save_predictions, vector<size_t> estimation_indices,
                               shared_ptr<const MultistateResponseData> response_data,
                               shared_ptr<const vector<double>> fh_weights_a,
                               shared_ptr<const vector<double>> fh_weights_b,
                               shared_ptr<const vector<double>> supplied_initial_distribution,
                               bool store_members) :
    grid {positions != nullptr ? positions->grid : nullptr}, positions {std::move(positions)}, num_states {num_states},
    dim {static_cast<size_t>(num_states) * num_states}, save_predictions {save_predictions},
    supplied_initial_distribution {std::move(supplied_initial_distribution)},
    forest_tree {response_data != nullptr},
    fh_weights_a {std::move(fh_weights_a)}, fh_weights_b {std::move(fh_weights_b)},
    response_data {std::move(response_data)} {
    if (grid == nullptr) {
        throw runtime_error("A multi-state tree needs the positions of its training data on the time grids");
    }
    if (this->supplied_initial_distribution != nullptr && this->supplied_initial_distribution->size() != num_states) {
        throw runtime_error("The supplied initial distribution must contain one probability per state");
    }
    if (store_members && (!forest_tree || save_predictions)) {
        throw runtime_error("Internal error: leaf memberships are only kept by forest trees without saved leaf curves");
    }
    this->store_members = store_members;
    this->node_obs.push_back(std::move(subset_indices));
    this->holdout_node_obs.push_back(std::move(estimation_indices));
    this->num_unique_event_times = grid->event_times.size();
    this->num_censoring_times = grid->censoring_times.size();
    this->node_sizes.push_back(this->node_obs[0].size());
    this->num_jumps.resize(num_unique_event_times * dim);
    this->num_at_risk.resize(num_unique_event_times * num_states);
    this->num_censored.resize(num_unique_event_times * num_states);
}

shared_ptr<const MultistateResponseData> prepareMultistateResponseData(const Data& data, const MultistatePositions& positions,
                                                                       size_t num_states) {
    const vector<size_t>& response_event_time_ids = positions.response_event_time_ids;
    if (response_event_time_ids.size() != data.getTimes().size()) {
        throw runtime_error("The multi-state response positions do not match the training data");
    }
    const size_t num_unique_event_times = positions.grid->event_times.size();
    auto result = make_shared<MultistateResponseData>();
    size_t dim = num_states * num_states;

    // save both the state indices and the flattened matrix index for each transition which can occur
    const vector<pair<uint8_t, uint8_t>> data_valid_jumps = data.getValidJumps();
    result->valid_jumps.reserve(data_valid_jumps.size());
    for (const auto& jump : data_valid_jumps) {
        size_t from_state = static_cast<size_t>(jump.first - 1);
        size_t to_state = static_cast<size_t>(jump.second - 1);
        result->valid_jumps.push_back({from_state, to_state, from_state * num_states + to_state});
    }

    result->feature_indices.resize(data.getNumberOfFeatures());
    for (size_t feature = 0; feature < result->feature_indices.size(); ++feature) {
        result->feature_indices[feature] = feature;
    }

    /*
      convert every padded response path to a compact range of flattened transition indices. A forest consequently pays
      this cost once, rather than once for every tree, and parallel trees only retain a small shared pointer to the result.
    */
    const vector<uint8_t>& states = data.getStates();
    const vector<size_t>& last_observed_times = data.getLastObservedTimes();
    const vector<uint8_t>& censoring_states = data.getCensoringStates();
    size_t max_response_length = data.getMaxResponseLength();
    size_t num_obs = data.getNumberOfObs();
    size_t risk_array_size = num_unique_event_times * num_states;

    result->initial_state_ids.resize(num_obs);
    result->transition_offsets.resize(num_obs + 1);
    result->transition_ids.reserve(num_obs);   // roughly one transition per observation is a useful initial estimate
    result->censoring_risk_ids.assign(num_obs, risk_array_size);
    result->entry_risk_ids.assign(num_obs, risk_array_size);
    vector<size_t> zero_entry_counts(num_states, 0);
    size_t num_zero_entries = 0;

    for (size_t i = 0; i < num_obs; ++i) {
        size_t response_index = i * max_response_length;
        result->initial_state_ids[i] = states[response_index] - 1;
        result->transition_offsets[i] = result->transition_ids.size();

        /*
          the response ID of the first position is the entry time on the event-time grid: zero for an observation that
          enters at time zero and otherwise the first grid time after its entry (see computeResponseEventTimeIDsMultistate)
        */
        size_t entry_time_id = response_event_time_ids[response_index];
        if (entry_time_id == 0) {
            ++zero_entry_counts[result->initial_state_ids[i]];
            ++num_zero_entries;
        } else {
            result->has_delayed_entry = true;
        }
        if (entry_time_id < num_unique_event_times) {
            result->entry_risk_ids[i] = entry_time_id * num_states + result->initial_state_ids[i];
        }

        for (size_t j = 1; j < max_response_length && states[response_index + j] != 0; ++j) {
            size_t current_state = static_cast<size_t>(states[response_index + j] - 1);
            size_t previous_state = static_cast<size_t>(states[response_index + j - 1] - 1);
            if (current_state != previous_state) {
                size_t event_time_id = response_event_time_ids[response_index + j];
                result->transition_ids.push_back(
                  event_time_id * dim + previous_state * num_states + current_state);
            }
        }

        uint8_t censoring_state = censoring_states[i];
        // censoring occurs
        if (censoring_state != 0) {
            size_t censoring_time_id = response_event_time_ids[last_observed_times[i]];
            if (censoring_time_id < num_unique_event_times) {
                result->censoring_risk_ids[i] = censoring_time_id * num_states + censoring_state - 1;
            }
        }
    }
    result->transition_offsets[num_obs] = result->transition_ids.size();
    result->transition_ids.shrink_to_fit();

    // the pooled initial distribution of all entries at time zero is the final fallback for the weighted splitting rules
    if (num_zero_entries > 0) {
        result->zero_entry_distribution.resize(num_states);
        for (size_t state = 0; state < num_states; ++state) {
            result->zero_entry_distribution[state] = static_cast<double>(zero_entry_counts[state]) / static_cast<double>(num_zero_entries);
        }
    }
    return result;
}

// functions for growing multi-state trees
//--------------------------------------------------------------------------------------

void MultistateTree::reserveTreeMemory(size_t num_obs) {
    // use the minimal node size to estimate the largest plausible tree and cap unusually large reservations
    size_t max_terminal_nodes = min_node_size == 0 ? max(static_cast<size_t>(1), num_obs) :
      max(static_cast<size_t>(1), num_obs / min_node_size);
    size_t max_num_nodes = min(2 * max_terminal_nodes - 1, static_cast<size_t>(1024));

    node_obs.reserve(max_num_nodes);
    if (honest) {
        holdout_node_obs.reserve(max_num_nodes);
    }
    node_sizes.reserve(max_num_nodes);
    left_daughters.reserve(max_num_nodes);
    feature_IDs.reserve(max_num_nodes);
    thresholds.reserve(max_num_nodes);
    depths.reserve(max_num_nodes);
    na.reserve(max_num_nodes);
    init_dist.reserve(max_num_nodes);
    init_sources.reserve(max_num_nodes);
    if (save_predictions) {
        KM_censoring_full.reserve(max_num_nodes);
        if (!forest_tree) {
            KM_censoring.reserve(max_num_nodes);
        }
    }
}

void MultistateTree::prepareMultistateData() {
    if (multistate_data_prepared) {
        return;
    }

    reserveTreeMemory(node_obs[0].size());

    // standalone trees construct this once here; all trees in a forest receive the same immutable representation
    if (response_data == nullptr) {
        response_data = prepareMultistateResponseData(*data, *positions, num_states);
    }

    /*
      the root has no ancestor for leaf estimation. For the occupation-probability weighted splitting rules, a root without
      entries at time zero falls back on the pooled distribution of all such entries in the data (empty if there are none)
    */
    inherited_estimation_init.assign(1, vector<double>());
    inherited_split_init.assign(1, response_data->zero_entry_distribution);
    if (response_data->has_delayed_entry) {
        num_entered.assign(num_unique_event_times * num_states, 0);
        num_entered_daughter.assign(num_unique_event_times * num_states, 0);
        if (!store_members) {
            inherited_observation_curves.assign(1, nullptr);    // the root has no ancestor
        }
    }

    // retain the exact estimation sample, including bootstrap multiplicities, if censoring is computed lazily
    // (a tree keeping its leaf memberships computes the curves from those instead)
    if (!save_predictions && !store_members) {
        const vector<size_t>& estimation_sample = honest ? holdout_node_obs[0] : node_obs[0];
        if (data->getNumberOfObs() > numeric_limits<uint32_t>::max()) {
            throw runtime_error("Lazy multi-state censoring supports at most 2^32 - 1 observations");
        }
        censoring_indices.reserve(estimation_sample.size());
        for (size_t observation : estimation_sample) {
            censoring_indices.push_back(static_cast<uint32_t>(observation));
        }
    }

    // turn the splitting-rule string into a small integer once instead of comparing strings for every split
    if (splitrule == "gehan") {
        splitrule_id = MultistateSplitRule::Gehan;
    } else if (splitrule == "taroneware") {
        splitrule_id = MultistateSplitRule::TaroneWare;
    } else if (splitrule == "conserve") {
        splitrule_id = MultistateSplitRule::Conserve;
    } else if (splitrule == "approxlogrank") {
        splitrule_id = MultistateSplitRule::ApproxLogRank;
    } else if (splitrule == "petoprentice") {
        splitrule_id = MultistateSplitRule::PetoPrentice;
    } else if (splitrule == "flemingharrington") {
        splitrule_id = MultistateSplitRule::FlemingHarrington;
    } else {
        splitrule_id = MultistateSplitRule::LogRank;
    }

    // the weighted rules need occupation probabilities, which cannot be computed without some initial distribution
    if ((splitrule_id == MultistateSplitRule::PetoPrentice || splitrule_id == MultistateSplitRule::FlemingHarrington) &&
        supplied_initial_distribution == nullptr && response_data->zero_entry_distribution.empty()) {
        throw runtime_error("The petoprentice and flemingharrington splitting rules need trajectories entering at time zero "
                            "or a supplied initial distribution");
    }

    if (splitrule_id == MultistateSplitRule::FlemingHarrington) {
        if (fh_weights_a == nullptr || fh_weights_b == nullptr ||
            fh_weights_a->size() != num_states || fh_weights_b->size() != num_states) {
            throw runtime_error(
              "Fleming--Harrington exponents must contain one value per state");
        }
        for (size_t j = 0; j < num_states; ++j) {
            if (!isfinite((*fh_weights_a)[j]) || (*fh_weights_a)[j] < 0 ||
                !isfinite((*fh_weights_b)[j]) || (*fh_weights_b)[j] < 0) {
                throw runtime_error(
                  "Fleming--Harrington exponents must contain finite non-negative values");
            }
        }
    }
    multistate_data_prepared = true;
}

void MultistateTree::addObservationToQuantities(size_t observation, vector<size_t>& jumps, vector<size_t>& at_risk,
                                                vector<size_t>& censored, vector<size_t>& entered) {
    /*
      the first row of at_risk holds the state counts of the observations entering at time zero and remains the time-zero
      row. A left-truncated observation instead joins the risk set at the first event time after its entry time
    */
    size_t entry_id = response_data->entry_risk_ids[observation];
    if (entry_id < num_states) {
        ++at_risk[entry_id];
    } else if (entry_id < entered.size()) {
        ++entered[entry_id];
    }

    // censoring actually occurs
    size_t censoring_id = response_data->censoring_risk_ids[observation];
    if (censoring_id < censored.size()) {
        ++censored[censoring_id];
    }

    // use the compact representation with offsets and IDs to update number of jumps
    for (size_t j = response_data->transition_offsets[observation]; j < response_data->transition_offsets[observation + 1]; ++j) {
        ++jumps[response_data->transition_ids[j]];
    }
}

void MultistateTree::materialiseAtRisk(const vector<size_t>& jumps, const vector<size_t>& censored, const vector<size_t>& entered,
                                       vector<size_t>& at_risk) {
    const bool delayed_entry = response_data->has_delayed_entry;

    // start with the state counts at time zero and update these counts as time advances
    current_num_at_risk.assign(at_risk.begin(), at_risk.begin() + num_states);
    for (size_t t = 1; t < num_unique_event_times; ++t) {
        size_t previous_jump_index = (t - 1) * dim;

        // a jump at the preceding time removes one individual from its old state and adds it to its new state
        for (const MultistateValidJumpInfo& jump : response_data->valid_jumps) {
            size_t count = jumps[previous_jump_index + jump.matrix_index];
            if (count != 0) {
                current_num_at_risk[jump.from_state] -= count;
                current_num_at_risk[jump.to_state] += count;
            }
        }

        /*
          a delayed entry joins the risk set at the first event time after its entry time, i.e. it is at risk on (L, R].
          Entries are added before censoring is removed, so an observation entering and leaving at the same grid time
          is never counted (and unsigned counts cannot wrap around)
        */
        size_t risk_index = t * num_states;
        if (delayed_entry) {
            for (size_t state = 0; state < num_states; ++state) {
                current_num_at_risk[state] += entered[risk_index + state];
            }
        }

        // censoring at t removes an individual before the at-risk counts at t are stored
        for (size_t state = 0; state < num_states; ++state) {
            current_num_at_risk[state] -= censored[risk_index + state];
            at_risk[risk_index + state] = current_num_at_risk[state];
        }
    }
}

void MultistateTree::computeMultistateQuantities(const vector<size_t>& indices, vector<size_t>& jumps, vector<size_t>& at_risk) {
    jumps.assign(num_unique_event_times * dim, 0);
    at_risk.assign(num_unique_event_times * num_states, 0);
    num_censored.assign(num_unique_event_times * num_states, 0);
    if (response_data->has_delayed_entry) {
        num_entered.assign(num_unique_event_times * num_states, 0);
    }

    for (size_t i : indices) {
        addObservationToQuantities(i, jumps, at_risk, num_censored, num_entered);
    }
    materialiseAtRisk(jumps, num_censored, num_entered, at_risk);
}

void MultistateTree::resetDaughterQuantities() {
    num_jumps_daughter.assign(num_unique_event_times * dim, 0);
    num_at_risk_daughter.assign(num_unique_event_times * num_states, 0);
    // the parent's censoring counts have already been materialised, so the same workspace is reused for daughters
    num_censored.assign(num_unique_event_times * num_states, 0);
    if (response_data->has_delayed_entry) {
        num_entered_daughter.assign(num_unique_event_times * num_states, 0);
    }
}

// whether some of the given observations enter at time zero
bool MultistateTree::hasZeroEntry(const vector<size_t>& indices) const {
    for (size_t i : indices) {
        if (data->getEntryTime(i) == 0) {
            return true;
        }
    }
    return false;
}

// state distribution among the given observations entering at time zero (empty if none of them does)
vector<double> MultistateTree::zeroEntryDistribution(const vector<size_t>& indices) const {
    vector<double> counts(num_states, 0);
    double num_zero_entries = 0;
    for (size_t i : indices) {
        size_t entry_id = response_data->entry_risk_ids[i];
        if (entry_id < num_states) {
            ++counts[entry_id];
            ++num_zero_entries;
        }
    }
    if (num_zero_entries == 0) {
        return {};
    }
    for (double& count : counts) {
        count /= num_zero_entries;
    }
    return counts;
}

/*
  the initial distribution used by the occupation-probability weighted rules in a node: the supplied distribution, the
  distribution of the node's own entries at time zero (the time-zero row of the parent at-risk counts, which must be
  computed from the node's splitting sample before calling this) or, without such entries, the nearest ancestor's
*/
vector<double> MultistateTree::nodeSplitInitialDistribution(size_t node_index) const {
    if (supplied_initial_distribution != nullptr) {
        return *supplied_initial_distribution;
    }
    double num_zero_entries = 0;
    for (size_t state = 0; state < num_states; ++state) {
        num_zero_entries += static_cast<double>(num_at_risk[state]);
    }
    if (num_zero_entries == 0) {
        return inherited_split_init[node_index];
    }
    vector<double> result(num_states);
    for (size_t state = 0; state < num_states; ++state) {
        result[state] = static_cast<double>(num_at_risk[state]) / num_zero_entries;
    }
    return result;
}

void MultistateTree::prepareJumpEventTimeIDs() {
    if (jump_event_time_ids.size() != response_data->valid_jumps.size()) {
        jump_event_time_ids.resize(response_data->valid_jumps.size());
    }
    for (size_t jump_id = 0; jump_id < response_data->valid_jumps.size(); ++jump_id) {
        const MultistateValidJumpInfo& jump = response_data->valid_jumps[jump_id];
        vector<size_t>& event_ids = jump_event_time_ids[jump_id];
        event_ids.clear();   // retain capacity from the preceding node instead of reallocating the same sparse list
        for (size_t t = 0; t < num_unique_event_times; ++t) {
            if (num_jumps[t * dim + jump.matrix_index] != 0) {
                event_ids.push_back(t);
            }
        }
    }
}

void MultistateTree::prepareSplitOccupationProbabilities(const vector<double>& initial_distribution) {
    parent_occupation_probs.assign(num_unique_event_times * num_states, 0);
    if (num_unique_event_times == 0 || initial_distribution.size() != num_states) {
        return;
    }

    // the parent-node initial probabilities (own, inherited or supplied, see nodeSplitInitialDistribution)
    copy(initial_distribution.begin(), initial_distribution.end(), parent_occupation_probs.begin());

    /*
      Update the probability row directly with the pooled Nelson--Aalen increments.
      This is the same Aalen--Johansen recursion used for predictions, but avoids
      constructing a complete cumulative transition-hazard array for every node.
    */
    for (size_t t = 1; t < num_unique_event_times; ++t) {
        size_t probability_index = t * num_states;
        size_t previous_probability_index = probability_index - num_states;
        copy(parent_occupation_probs.begin() + previous_probability_index,
             parent_occupation_probs.begin() + probability_index,
             parent_occupation_probs.begin() + probability_index);

        for (const MultistateValidJumpInfo& jump : response_data->valid_jumps) {
            size_t count = num_jumps[t * dim + jump.matrix_index];
            size_t at_risk = num_at_risk[t * num_states + jump.from_state];
            if (count == 0 || at_risk == 0) {
                continue;
            }
            double probability_change = parent_occupation_probs[previous_probability_index + jump.from_state] * static_cast<double>(count) / static_cast<double>(at_risk);
            parent_occupation_probs[probability_index + jump.from_state] -= probability_change;
            parent_occupation_probs[probability_index + jump.to_state] += probability_change;
        }
    }
}

void MultistateTree::bestSplitContinuous(size_t node_index, size_t feature, double& best_split_val, size_t& best_feature, vector<double>& best_threshold) {
    const vector<size_t>& current_node_obs = node_obs[node_index];

    // samples split points
    vector<double> split_points;
    size_t nsplits_final = sampleSplitPoints(split_points, current_node_obs, feature);

    // no possible splits
    if (nsplits_final == 0) {
        return;
    }

    /*
      place each observation in the largest split where it belongs to the right daughter. Sweeping the buckets backwards
      then adds every response path exactly once, while the old implementation added it separately to every smaller split
    */
    vector<vector<size_t>> split_buckets(nsplits_final);
    for (size_t i : current_node_obs) {
        double feature_value = data->get_x(i, feature);
        /*
          missing feature values are sent right, which agrees with prediction where NaN <= threshold is false.
          Otherwise, determine the index of the first split point larger than or equal to the feature value.
          This index is also the number right nodes, the observation belongs to and this number minus 1 is
          the index of the largest threshold where the observation still goes to the right
        */
        size_t num_splits_right = std::isnan(feature_value) ? nsplits_final : static_cast<size_t>(lower_bound(split_points.begin(), split_points.end(), feature_value) - split_points.begin());
        if (num_splits_right != 0) {
            split_buckets[num_splits_right - 1].push_back(i);
        }
    }

    // the parent's censoring and entry counts have already been materialised and can now be reused by the daughter sweep
    resetDaughterQuantities();
    vector<double> split_values(nsplits_final, -1);
    size_t current_num_obs_right = 0;

    for (size_t s = nsplits_final; s-- > 0;) {
        for (size_t observation : split_buckets[s]) {
            addObservationToQuantities(observation, num_jumps_daughter, num_at_risk_daughter, num_censored, num_entered_daughter);
            ++current_num_obs_right;
        }
        size_t num_obs_left = current_node_obs.size() - current_num_obs_right;
        if (current_num_obs_right < min_node_size || num_obs_left < min_node_size) {
            continue;
        }

        materialiseAtRisk(num_jumps_daughter, num_censored, num_entered_daughter, num_at_risk_daughter);
        split_values[s] = computeSplitValue(num_jumps_daughter, num_at_risk_daughter);
    }

    // inspect split values in their original ascending order to retain deterministic tie handling
    for (size_t i = 0; i < nsplits_final; ++i) {
        if (split_values[i] > best_split_val) {
            best_split_val = split_values[i];
            best_feature = feature;
            // save the threshold which was actually evaluated, also when only some feature values were sampled
            best_threshold = {split_points[i]};
        }
    }
}

void MultistateTree::bestSplitCategorical(size_t node_index, size_t feature, double& best_split_val, size_t& best_feature, vector<double>& best_threshold) {
    const vector<size_t>& current_node_obs = node_obs[node_index];
    vector<double> feature_values = data->getValues(current_node_obs, feature);
    bool has_missing_values = any_of(
      feature_values.begin(), feature_values.end(),
      [](double value) { return std::isnan(value); });
    feature_values.erase(remove_if(feature_values.begin(), feature_values.end(), [](double value) { return std::isnan(value); }), feature_values.end());
    feature_values = uniqueValues(std::move(feature_values));
    size_t num_feature_values = feature_values.size();
    size_t num_partition_values = min(num_feature_values, static_cast<size_t>(63));

    unordered_set<uint64_t> partition_masks;
    // generate partitions (breaks if no possible splits)
    if (generateCategoricalPartitions(
          feature_values, partition_masks, has_missing_values)) {
        return;
    }

    // group observations once, so a partition only visits categories included by its bitmask
    vector<vector<size_t>> category_observations(num_feature_values);
    for (size_t i : current_node_obs) {
        double feature_value = data->get_x(i, feature);
        if (std::isnan(feature_value)) {
            continue;   // as during prediction, missing categorical values belong to the right daughter
        }
        size_t category = static_cast<size_t>(lower_bound(feature_values.begin(), feature_values.end(), feature_value) - feature_values.begin());
        if (category < num_feature_values) {
            category_observations[category].push_back(i);
        }
    }

    // consider each partition (bitmask)
    for (const auto& mask : partition_masks) {
        size_t num_obs_left = 0;
        // partition masks have 63 usable bits; any additional categories always remain in the right daughter
        for (size_t category = 0; category < num_partition_values; ++category) {
            if (category < 63 && ((mask >> category) & 1)) {
                num_obs_left += category_observations[category].size();
            }
        }
        size_t num_obs_right = current_node_obs.size() - num_obs_left;
        if (num_obs_left < min_node_size || num_obs_right < min_node_size) {
            continue;
        }

        // reuse the same censoring and entry workspaces which were used for the parent and earlier partitions
        resetDaughterQuantities();
        for (size_t category = 0; category < num_partition_values; ++category) {
            if (category < 63 && ((mask >> category) & 1)) {
                for (size_t i : category_observations[category]) {
                    addObservationToQuantities(i, num_jumps_daughter, num_at_risk_daughter, num_censored, num_entered_daughter);
                }
            }
        }
        materialiseAtRisk(num_jumps_daughter, num_censored, num_entered_daughter, num_at_risk_daughter);
        double split_val = computeSplitValue(num_jumps_daughter, num_at_risk_daughter);

        if (split_val > best_split_val) {
            best_split_val = split_val;
            best_feature = feature;
            best_threshold.clear();
            for (size_t category = 0; category < num_partition_values; ++category) {
                if (category < 63 && ((mask >> category) & 1)) {
                    best_threshold.push_back(feature_values[category]);
                }
            }
        }
    }
}

void MultistateTree::makeLeaf(size_t node_index) {
    // compute the matrices of Nelson--Aalen estimators and the vector of predicted initial distributions
    if (store_members) {
        // component aggregation keeps the estimation sample of the leaf instead of its curves
        recordLeafMembers(node_index, honest ? holdout_node_obs[node_index] : node_obs[node_index]);
        na.push_back(vector<double>());
    } else {
        computeNA(node_index);
    }
    computeInitialDist(node_index);

    if (save_predictions) {
        computeCensoringKM(node_index);
    }

    // update tree info
    feature_IDs.push_back(0);
    thresholds.push_back({});

    /*
      A standalone tree keeps training leaf IDs for its public prediction methods. Forest predictions already have to
      route OOB and external observations and therefore route every row, avoiding an N-entry size_t vector in every tree.
    */
    if (!forest_tree) {
        for (size_t i : node_obs[node_index]) {
            prediction_node_IDs[i] = node_index;
        }
        if (honest) {
            for (size_t i : holdout_node_obs[node_index]) {
                prediction_node_IDs[i] = node_index;
            }
        }
    }

    // response indices are no longer needed once all leaf quantities and training leaf IDs have been saved
    vector<size_t>().swap(node_obs[node_index]);
    if (honest) {
        vector<size_t>().swap(holdout_node_obs[node_index]);
    }
}

// function to create a split for a multi-state tree. returns true if leaf, otherwise false
bool MultistateTree::createSplit(size_t node_index) {
    // initialise response summaries and quantities which are reused throughout the tree only once
    prepareMultistateData();

    const vector<size_t>& current_node_obs = node_obs[node_index];

    // if no split is possible, make the node a leaf
    if (current_node_obs.size() < 2 * min_node_size || depths[node_index] >= max_depth) {
        const vector<size_t>& estimation_obs = honest ? holdout_node_obs[node_index] : current_node_obs;
        if (store_members) {
            computeLeafInitialCounts(estimation_obs);
        } else {
            computeMultistateQuantities(estimation_obs, num_jumps, num_at_risk);
        }
        makeLeaf(node_index);
        return true;
    }

    computeMultistateQuantities(current_node_obs, num_jumps, num_at_risk);   // update parent multi-state info
    prepareJumpEventTimeIDs();                                               // empty event times cannot affect most split rules

    // own (or nearest-ancestor) initial distribution of the splitting sample, which is also passed on to the daughters
    vector<double> split_initial_distribution = nodeSplitInitialDistribution(node_index);

    // the Peto-Prentice and Fleming-Harrington splitting rules both need occupation probabilities to be computed
    if (splitrule_id == MultistateSplitRule::PetoPrentice || splitrule_id == MultistateSplitRule::FlemingHarrington) {
        prepareSplitOccupationProbabilities(split_initial_distribution);
    }

    // with delayed entry, not all observations are in the time-zero row, which "conserve" uses as initial node sizes
    if (splitrule_id == MultistateSplitRule::Conserve && response_data->has_delayed_entry) {
        parent_entries_by_state.assign(num_at_risk.begin(), num_at_risk.begin() + num_states);
        for (size_t t = 1; t < num_unique_event_times; ++t) {
            for (size_t state = 0; state < num_states; ++state) {
                parent_entries_by_state[state] += num_entered[t * num_states + state];
            }
        }
    }

    double best_split_val = -1.0;
    size_t best_feature = 0;
    vector<double> best_threshold;
    vector<size_t> best_left_indices;
    vector<size_t> best_right_indices;
    
    // only used for honesty
    vector<size_t> holdout_left_indices;
    vector<size_t> holdout_right_indices;

    // sample mtry features from the vector prepared once at the root
    vector<size_t> sampled_features = sampleIndices(response_data->feature_indices, mtry, false, random_number_generator);
    const vector<bool>& categorical = data->getCategorical();

    // now consider each of the sampled features
    for (size_t i : sampled_features) {
        if (categorical[i]) {
            bestSplitCategorical(node_index, i, best_split_val, best_feature, best_threshold);
        }
        else {
            bestSplitContinuous(node_index, i, best_split_val, best_feature, best_threshold);
        }
    }
    // if no best split is found, make the node a leaf
    if (best_split_val < 0) {
        if (honest && store_members) {
            computeLeafInitialCounts(holdout_node_obs[node_index]);
        } else if (honest) {
            computeMultistateQuantities(holdout_node_obs[node_index], num_jumps, num_at_risk);
        }
        // otherwise, use parent survival info already computed earlier
        makeLeaf(node_index);
        return true;
    }

    // construct both daughter index sets only once, after all features and split points have been compared
    bool categorical_split = categorical[best_feature];
    best_left_indices.reserve(current_node_obs.size());
    best_right_indices.reserve(current_node_obs.size());
    for (size_t i : current_node_obs) {
        double feature_value = data->get_x(i, best_feature);
        bool goes_left = categorical_split ? find(best_threshold.begin(), best_threshold.end(), feature_value) != best_threshold.end() : feature_value <= best_threshold[0];
        if (goes_left) {
            best_left_indices.push_back(i);
        } else {
            best_right_indices.push_back(i);
        }
    }

    // update the holdout index sets in exactly the same way if the tree is honest
    if (honest) {
        const vector<size_t>& current_holdout_node_obs = holdout_node_obs[node_index];
        holdout_left_indices.reserve(current_holdout_node_obs.size());
        holdout_right_indices.reserve(current_holdout_node_obs.size());
        for (size_t i : current_holdout_node_obs) {
            double feature_value = data->get_x(i, best_feature);
            bool goes_left = categorical_split ? find(best_threshold.begin(), best_threshold.end(), feature_value) != best_threshold.end() : feature_value <= best_threshold[0];
            if (goes_left) {
                holdout_left_indices.push_back(i);
            } else {
                holdout_right_indices.push_back(i);
            }
        }
    }

    /*
      an honest leaf must contain estimation observations. If the selected split empties one holdout daughter, keep the
      current node as a leaf instead of borrowing growing observations and silently weakening honesty.
    */
    if (honest && (holdout_left_indices.empty() || holdout_right_indices.empty())) {
        if (store_members) {
            computeLeafInitialCounts(holdout_node_obs[node_index]);
        } else {
            computeMultistateQuantities(holdout_node_obs[node_index], num_jumps, num_at_risk);
        }
        makeLeaf(node_index);
        return true;
    }

    /*
      a daughter leaf without entries at time zero uses the initial distribution of its nearest ancestor which has such
      entries. Leaf estimates use the estimation sample: the holdout observations for honest trees and otherwise the
      node's own observations (with bootstrap multiplicities, as in the leaf estimator)
    */
    vector<double> estimation_initial_distribution;
    if (supplied_initial_distribution == nullptr) {
        if (honest) {
            estimation_initial_distribution = zeroEntryDistribution(holdout_node_obs[node_index]);
        } else {
            estimation_initial_distribution = zeroEntryDistribution(current_node_obs);
        }
        if (estimation_initial_distribution.empty()) {
            estimation_initial_distribution = inherited_estimation_init[node_index];
        }
    }
    inherited_estimation_init.push_back(estimation_initial_distribution);
    inherited_estimation_init.push_back(std::move(estimation_initial_distribution));
    inherited_split_init.push_back(split_initial_distribution);
    inherited_split_init.push_back(std::move(split_initial_distribution));

    /*
      with left truncation, the observation-probability curve of a leaf needs entries at time zero in its estimation
      sample. A daughter without them (and therefore every node below it) uses the curve of the nearest ancestor with
      such entries, which is this node if its own estimation sample has some. The curve is only computed when needed
    */
    if (response_data->has_delayed_entry && !store_members) {
        const vector<size_t>& parent_estimation = honest ? holdout_node_obs[node_index] : current_node_obs;
        const vector<size_t>& left_estimation = honest ? holdout_left_indices : best_left_indices;
        const vector<size_t>& right_estimation = honest ? holdout_right_indices : best_right_indices;
        const bool left_has_zero_entries = hasZeroEntry(left_estimation);
        const bool right_has_zero_entries = hasZeroEntry(right_estimation);
        shared_ptr<const vector<double>> parent_curve;
        if (!left_has_zero_entries || !right_has_zero_entries) {
            if (hasZeroEntry(parent_estimation)) {
                bool parent_has_zero_entries = false;
                parent_curve = make_shared<const vector<double>>(
                    observationProbabilityCurve(parent_estimation, parent_has_zero_entries));
            } else {
                parent_curve = inherited_observation_curves[node_index];
            }
        }
        inherited_observation_curves.push_back(left_has_zero_entries ? nullptr : parent_curve);
        inherited_observation_curves.push_back(right_has_zero_entries ? nullptr : parent_curve);
        inherited_observation_curves[node_index].reset();   // an internal node never needs its own fallback again
    }

    // a best split was found, update the tree
    node_sizes.push_back(best_left_indices.size());
    node_sizes.push_back(best_right_indices.size());
    node_obs.push_back(std::move(best_left_indices));          // construct left daughter
    node_obs.push_back(std::move(best_right_indices));         // construct right daughter
    feature_IDs.push_back(best_feature);
    thresholds.push_back(std::move(best_threshold));
    na.push_back(vector<double>());
    init_dist.push_back(vector<double>());
    init_sources.push_back(static_cast<uint8_t>(InitialDistributionSource::InternalNode));
    if (save_predictions) {
        KM_censoring_full.push_back(vector<double>());
        if (!forest_tree) {
            KM_censoring.push_back(vector<double>());
        }
    }

    // for honest trees, update the holdout indices
    if (honest) {
        holdout_node_obs.push_back(std::move(holdout_left_indices));
        holdout_node_obs.push_back(std::move(holdout_right_indices));
    }

    // the parent indices are no longer needed after its two daughters have been constructed
    vector<size_t>().swap(node_obs[node_index]);
    if (honest) {
        vector<size_t>().swap(holdout_node_obs[node_index]);
    }
    return false;
}

/*
  computes the initial distribution in a leaf. The estimator only uses the observations entering at time zero, whose
  state counts form the time-zero row of the at-risk array computed from the leaf's estimation sample. Without such
  observations, the leaf uses the nearest ancestor with entries at time zero; NaN marks a leaf without any such ancestor
*/
void MultistateTree::computeInitialDist(size_t node_index) {
    if (supplied_initial_distribution != nullptr) {
        this->init_dist.push_back(*supplied_initial_distribution);
        init_sources.push_back(static_cast<uint8_t>(InitialDistributionSource::Supplied));
        return;
    }

    size_t num_zero_entries = 0;
    for (size_t state = 0; state < num_states; ++state) {
        num_zero_entries += num_at_risk[state];
    }
    if (num_zero_entries > 0) {
        vector<double> init_dist(num_states, 0);
        double inverse_num_obs = 1.0 / static_cast<double>(num_zero_entries);
        for (size_t state = 0; state < num_states; ++state) {
            init_dist[state] = static_cast<double>(num_at_risk[state]) * inverse_num_obs;
        }
        this->init_dist.push_back(std::move(init_dist));
        init_sources.push_back(static_cast<uint8_t>(InitialDistributionSource::Estimated));
    } else if (!inherited_estimation_init[node_index].empty()) {
        this->init_dist.push_back(inherited_estimation_init[node_index]);
        init_sources.push_back(static_cast<uint8_t>(InitialDistributionSource::Ancestor));
    } else {
        this->init_dist.push_back(vector<double>(num_states, numeric_limits<double>::quiet_NaN()));
        init_sources.push_back(static_cast<uint8_t>(InitialDistributionSource::Unavailable));
    }
}

// computes the matrix of Nelson--Aalen estimators in node node_index
void MultistateTree::computeNA(size_t node_index) {
    this->na.push_back(leafNA());
}

/*
  the time-zero row of the at-risk array of a leaf's estimation sample, its entries at time zero by state, which is all
  computeInitialDist needs. A tree keeping its leaf memberships computes no leaf curves while growing
*/
void MultistateTree::computeLeafInitialCounts(const vector<size_t>& indices) {
    fill(num_at_risk.begin(), num_at_risk.begin() + num_states, 0);
    for (size_t i : indices) {
        const size_t entry_id = response_data->entry_risk_ids[i];
        if (entry_id < num_states) {
            ++num_at_risk[entry_id];
        }
    }
}

// the Nelson--Aalen estimator of the jump and at-risk counts in num_jumps and num_at_risk
vector<double> MultistateTree::leafNA() const {
    vector<double> na(num_unique_event_times * dim, 0);

    // each cumulative matrix starts as the preceding matrix, after which only observed transitions have to be updated
    for (size_t t = 1; t < num_unique_event_times; ++t) {
        size_t matrix_index = t * dim;
        copy(na.begin() + matrix_index - dim, na.begin() + matrix_index, na.begin() + matrix_index);

        for (const MultistateValidJumpInfo& jump : response_data->valid_jumps) {
            size_t count = num_jumps[matrix_index + jump.matrix_index];
            size_t at_risk = num_at_risk[t * num_states + jump.from_state];
            if (count != 0 && at_risk != 0) {
                double increment = static_cast<double>(count) / static_cast<double>(at_risk);
                na[matrix_index + jump.matrix_index] += increment;
                // the diagonal is minus the sum of the off-diagonal entries in its row
                na[matrix_index + jump.from_state * num_states + jump.from_state] -= increment;
            }
        }
    }
    return na;
}

void MultistateTree::computeCensoringKM(size_t node_index) {
    const vector<size_t>& indices = honest ? holdout_node_obs[node_index] : node_obs[node_index];
    computeCensoringKMExternal(indices, node_index);
}

// the observation-probability curve of a multi-state sample on the censoring grid (see the shared recursion in helper.h)
vector<double> observationProbabilityCurve(const Data& data, const MultistatePositions& positions,
                                           const vector<size_t>& indices, bool& has_zero_entries) {
    return observationProbabilityCurve(positions.grid->censoring_times.size(), indices, positions.censoring_entry_ids,
                                       positions.censoring_endpoint_ids, data.getCensoringStates(), has_zero_entries);
}

vector<double> MultistateTree::observationProbabilityCurve(const vector<size_t>& indices, bool& has_zero_entries) const {
    if (positions == nullptr) {
        throw runtime_error("The positions of the training data on the time grids are no longer available");
    }
    return ::observationProbabilityCurve(*data, *positions, indices, has_zero_entries);
}

void MultistateTree::computeCensoringKMExternal(const vector<size_t>& indices, size_t node_index) {
    bool has_zero_entries = false;
    vector<double> KM_full = observationProbabilityCurve(indices, has_zero_entries);

    /*
      with left truncation, a leaf without entries at time zero uses the curve of its nearest ancestor with such entries,
      and the curve is unavailable (NaN) without such an ancestor
    */
    if (data->isLeftTruncated() && !has_zero_entries) {
        const shared_ptr<const vector<double>> fallback = node_index < inherited_observation_curves.size() ?
            inherited_observation_curves[node_index] : nullptr;
        if (fallback != nullptr) {
            KM_full = *fallback;
        } else {
            KM_full.assign(num_censoring_times, numeric_limits<double>::quiet_NaN());
        }
    }

    // a forest stores only the full curves; a standalone tree also reports the curve on the event-time grid
    vector<double> KM_event;
    if (!forest_tree) {
        const vector<size_t>& event_censoring_time_ids = grid->event_censoring_time_ids;
        KM_event.assign(num_unique_event_times, 1);
        for (size_t t = 0; t < num_unique_event_times; ++t) {
            if (event_censoring_time_ids[t] < num_censoring_times) {
                KM_event[t] = KM_full[event_censoring_time_ids[t]];
            }
        }
    }
    if (node_index < KM_censoring_full.size()) {
        KM_censoring_full[node_index] = std::move(KM_full);
    } else {
        KM_censoring_full.push_back(std::move(KM_full));
    }
    if (!forest_tree && node_index < KM_censoring.size()) {
        KM_censoring[node_index] = std::move(KM_event);
    } else if (!forest_tree) {
        KM_censoring.push_back(std::move(KM_event));
    }
}

/*
  Populate censoring estimators after fitting from exactly the same estimation sample which was used in the leaves.
  Keeping the original indices is important here: repeated bootstrap indices are repeated observations in the KM risk
  set, while honest trees must use their holdout sample rather than every observation which happens to route to a leaf.
*/
void MultistateTree::computeCensoringKMLazy() {
    if (store_members) {
        // a tree keeping its leaf memberships computes all its leaf curves from those
        computeLeafEstimatorsLazy();
        return;
    }
    if (censoring_km_ready) {
        return;
    }
    if (censoring_indices.empty()) {
        throw runtime_error("Cannot compute multi-state censoring from an empty estimation sample");
    }

    resizeKM();
    vector<vector<size_t>> leaf_groups(num_nodes);
    for (uint32_t observation : censoring_indices) {
        // route directly through the fitted tree; forest-owned trees are allowed to discard prediction_node_IDs
        leaf_groups[predictionLeafID(observation)].push_back(observation);
    }

    for (size_t node_id = 0; node_id < num_nodes; ++node_id) {
        if (!leaf_groups[node_id].empty()) {
            computeCensoringKMExternal(leaf_groups[node_id], node_id);
        }
    }

    // once the leaf estimators exist, neither the bootstrap indices nor the training positions are needed again
    vector<uint32_t>().swap(censoring_indices);
    vector<shared_ptr<const vector<double>>>().swap(inherited_observation_curves);
    positions.reset();
    censoring_km_ready = true;
}

/*
  component aggregation: the leaf Nelson--Aalen estimators and observation-probability curves from the leaf memberships.
  The counts of a leaf's estimation sample do not depend on the order of its observations, so the estimators equal those
  computed while growing. A leaf without entries at time zero in its estimation sample uses the curve of its nearest
  ancestor with such entries, whose estimation sample is the range of that node, exactly as while growing
*/
void MultistateTree::computeLeafEstimatorsLazy() {
    if (!store_members || leaf_estimators_ready) {
        return;
    }
    if (response_data == nullptr || positions == nullptr) {
        throw runtime_error("Internal error: the leaf memberships have lost their training data");
    }
    na.assign(num_nodes, vector<double>());
    KM_censoring_full.assign(num_nodes, vector<double>());
    num_jumps.assign(num_unique_event_times * dim, 0);
    num_at_risk.assign(num_unique_event_times * num_states, 0);
    num_censored.assign(num_unique_event_times * num_states, 0);
    if (response_data->has_delayed_entry) {
        num_entered.assign(num_unique_event_times * num_states, 0);
    }

    const bool left_truncated = data->isLeftTruncated();
    map<uint32_t, shared_ptr<const vector<double>>> ancestor_curves;
    vector<size_t> indices;
    for (size_t node = 0; node < num_nodes; ++node) {
        if (left_daughters[node] != 0) {
            continue;
        }
        indices.assign(members.begin() + member_begin[node], members.begin() + member_end[node]);
        computeMultistateQuantities(indices, num_jumps, num_at_risk);
        na[node] = leafNA();

        bool has_zero_entries = false;
        vector<double> curve = observationProbabilityCurve(indices, has_zero_entries);
        if (left_truncated && !has_zero_entries) {
            const uint32_t ancestor = zero_entry_nodes[node];
            if (ancestor == noNode()) {
                curve.assign(num_censoring_times, numeric_limits<double>::quiet_NaN());
            } else {
                shared_ptr<const vector<double>>& cached = ancestor_curves[ancestor];
                if (cached == nullptr) {
                    vector<size_t> ancestor_indices(members.begin() + member_begin[ancestor], members.begin() + member_end[ancestor]);
                    bool ancestor_has_zero_entries = false;
                    cached = make_shared<const vector<double>>(observationProbabilityCurve(ancestor_indices, ancestor_has_zero_entries));
                }
                curve = *cached;
            }
        }
        KM_censoring_full[node] = std::move(curve);
    }

    vector<size_t>().swap(num_jumps);
    vector<size_t>().swap(num_at_risk);
    vector<size_t>().swap(num_censored);
    vector<size_t>().swap(num_entered);
    leaf_estimators_ready = true;
    censoring_km_ready = true;
}

void MultistateTree::releaseLeafEstimators() {
    if (!store_members) {
        return;
    }
    vector<vector<double>>(num_nodes).swap(na);
    vector<vector<double>>().swap(KM_censoring_full);
    leaf_estimators_ready = false;
    censoring_km_ready = false;
}

bool MultistateTree::observationCurvesAvailable() const {
    if (store_members) {
        // some estimation observation enters at time zero exactly when the root (the whole estimation sample) has one
        return !zero_entry_nodes.empty() && zero_entry_nodes[0] != noNode();
    }
    for (const vector<double>& curve : KM_censoring_full) {
        if (!curve.empty()) {
            return !std::isnan(curve[0]);
        }
    }
    return false;
}

// splitting rules for multi-state trees
//--------------------------------------------------------------------------------------

double MultistateTree::computeSplitValue(const vector<size_t>& num_jumps_daughter, const vector<size_t>& num_at_risk_daughter) {
    switch (splitrule_id) {
        case MultistateSplitRule::LogRank:
            return logRank(num_jumps_daughter, num_at_risk_daughter);
        case MultistateSplitRule::Gehan:
            return Gehan(num_jumps_daughter, num_at_risk_daughter);
        case MultistateSplitRule::TaroneWare:
            return TaroneWare(num_jumps_daughter, num_at_risk_daughter);
        case MultistateSplitRule::Conserve:
            return conserve(num_jumps_daughter, num_at_risk_daughter);
        case MultistateSplitRule::ApproxLogRank:
            return approxLogRank(num_jumps_daughter, num_at_risk_daughter);
        case MultistateSplitRule::PetoPrentice:
            return petoPrentice(num_jumps_daughter, num_at_risk_daughter);
        case MultistateSplitRule::FlemingHarrington:
            return flemingHarrington(num_jumps_daughter, num_at_risk_daughter);
    }
    return -1;
}

double MultistateTree::logRank(const vector<size_t>& num_jumps_daughter, const vector<size_t>& num_at_risk_daughter) {
    double LR = 0;
    for (size_t jump_id = 0; jump_id < response_data->valid_jumps.size(); ++jump_id) {
        const MultistateValidJumpInfo& jump = response_data->valid_jumps[jump_id];
        double sum_num = 0;
        double sum_den = 0;

        // event times without this transition have zero contribution and were collected once for the parent node
        for (size_t t : jump_event_time_ids[jump_id]) {
            const double d = static_cast<double>(num_jumps[t * dim + jump.matrix_index]);
            const double d1 = static_cast<double>(num_jumps_daughter[t * dim + jump.matrix_index]);
            const double Y = static_cast<double>(num_at_risk[t * num_states + jump.from_state]);
            const double Y1 = static_cast<double>(num_at_risk_daughter[t * num_states + jump.from_state]);

            // state-specific risk sets can be replenished later, so an unusable time is skipped rather than ending the loop
            if (Y < 2 || Y1 < 1) {
                continue;
            }
            double at_risk_frac = Y1 / Y;
            sum_num += d1 - d * at_risk_frac;
            sum_den += d * at_risk_frac * (1.0 - at_risk_frac) * (Y - d) / (Y - 1.0);
        }

        if (sum_den != 0) {
            LR += sum_num * sum_num / sum_den;
        }
    }
    return LR > 0 ? LR : -1;
}

double MultistateTree::Gehan(const vector<size_t>& num_jumps_daughter, const vector<size_t>& num_at_risk_daughter) {
    double G = 0;
    for (size_t jump_id = 0; jump_id < response_data->valid_jumps.size(); ++jump_id) {
        const MultistateValidJumpInfo& jump = response_data->valid_jumps[jump_id];
        double sum_num = 0;
        double sum_den = 0;

        for (size_t t : jump_event_time_ids[jump_id]) {
            const double d = static_cast<double>(num_jumps[t * dim + jump.matrix_index]);
            const double d1 = static_cast<double>(num_jumps_daughter[t * dim + jump.matrix_index]);
            const double Y = static_cast<double>(num_at_risk[t * num_states + jump.from_state]);
            const double Y1 = static_cast<double>(num_at_risk_daughter[t * num_states + jump.from_state]);
            if (Y < 2 || Y1 < 1) {
                continue;
            }
            sum_num += Y * d1 - d * Y1;
            sum_den += d * Y1 * (Y - Y1) * (Y - d) / (Y - 1.0);
        }

        if (sum_den != 0) {
            G += sum_num * sum_num / sum_den;
        }
    }
    return G > 0 ? G : -1;
}

double MultistateTree::TaroneWare(const vector<size_t>& num_jumps_daughter, const vector<size_t>& num_at_risk_daughter) {
    double TW = 0;
    for (size_t jump_id = 0; jump_id < response_data->valid_jumps.size(); ++jump_id) {
        const MultistateValidJumpInfo& jump = response_data->valid_jumps[jump_id];
        double sum_num = 0;
        double sum_den = 0;

        for (size_t t : jump_event_time_ids[jump_id]) {
            const double d = static_cast<double>(num_jumps[t * dim + jump.matrix_index]);
            const double d1 = static_cast<double>(num_jumps_daughter[t * dim + jump.matrix_index]);
            const double Y = static_cast<double>(num_at_risk[t * num_states + jump.from_state]);
            const double Y1 = static_cast<double>(num_at_risk_daughter[t * num_states + jump.from_state]);
            if (Y < 2 || Y1 < 1) {
                continue;
            }
            double at_risk_frac = Y1 / Y;
            sum_num += sqrt(Y) * (d1 - d * at_risk_frac);
            sum_den += d * Y1 * (1.0 - at_risk_frac) * (Y - d) / (Y - 1.0);
        }

        if (sum_den != 0) {
            TW += sum_num * sum_num / sum_den;
        }
    }
    return TW > 0 ? TW : -1;
}

// WARNING: This splitting rule may be completely nonsensical for multi-states (but it seems to work with the absolute value fix)
double MultistateTree::conserve(const vector<size_t>& num_jumps_daughter, const vector<size_t>& num_at_risk_daughter) {
    /*
      the daughters are weighted by their initial sizes in the source state. Without left truncation these are the
      time-zero at-risk counts; with delayed entry, every observation counts once in its state at entry
    */
    const bool delayed_entry = response_data->has_delayed_entry;
    vector<size_t> daughter_entries_by_state;
    if (delayed_entry) {
        daughter_entries_by_state.assign(num_at_risk_daughter.begin(), num_at_risk_daughter.begin() + num_states);
        for (size_t t = 1; t < num_unique_event_times; ++t) {
            for (size_t state = 0; state < num_states; ++state) {
                daughter_entries_by_state[state] += num_entered_daughter[t * num_states + state];
            }
        }
    }

    double cons = 0;
    for (const MultistateValidJumpInfo& jump : response_data->valid_jumps) {
        double NAsum1 = 0;
        double NAsum2 = 0;
        double sum1_jump = 0;
        double sum2_jump = 0;

        for (size_t t = 0; t + 1 < num_unique_event_times; ++t) {
            size_t matrix_index = t * dim + jump.matrix_index;
            size_t d1 = num_jumps_daughter[matrix_index];
            size_t d2 = num_jumps[matrix_index] - d1;
            size_t at_risk1 = num_at_risk_daughter[t * num_states + jump.from_state];
            size_t at_risk2 = num_at_risk[t * num_states + jump.from_state] - at_risk1;
            if (d1 != 0 && at_risk1 != 0) {
                NAsum1 += static_cast<double>(d1) / at_risk1;
            }
            if (d2 != 0 && at_risk2 != 0) {
                NAsum2 += static_cast<double>(d2) / at_risk2;
            }

            size_t at_risk1_next = num_at_risk_daughter[(t + 1) * num_states + jump.from_state];
            size_t at_risk2_next = num_at_risk[(t + 1) * num_states + jump.from_state] - at_risk1_next;
            // unlike in survival, a state can gain individuals, hence the absolute differences
            size_t difference1 = at_risk1 > at_risk1_next ? at_risk1 - at_risk1_next : at_risk1_next - at_risk1;
            size_t difference2 = at_risk2 > at_risk2_next ? at_risk2 - at_risk2_next : at_risk2_next - at_risk2;
            sum1_jump += difference1 * at_risk1_next * NAsum1;
            sum2_jump += difference2 * at_risk2_next * NAsum2;
        }

        size_t parent_initial = delayed_entry ? parent_entries_by_state[jump.from_state] : num_at_risk[jump.from_state];
        if (parent_initial != 0) {
            size_t daughter_initial = delayed_entry ? daughter_entries_by_state[jump.from_state] : num_at_risk_daughter[jump.from_state];
            size_t other_initial = parent_initial - daughter_initial;
            cons += (daughter_initial * sum1_jump + other_initial * sum2_jump) / parent_initial;
        }
    }
    return 1.0 / (1.0 + cons);
}

double MultistateTree::approxLogRank(const vector<size_t>& num_jumps_daughter, const vector<size_t>& num_at_risk_daughter) {
    double aLR = 0;
    for (size_t jump_id = 0; jump_id < response_data->valid_jumps.size(); ++jump_id) {
        const MultistateValidJumpInfo& jump = response_data->valid_jumps[jump_id];
        double D1 = 0;
        double D = 0;
        double sum_num = 0;

        for (size_t t : jump_event_time_ids[jump_id]) {
            const double d = static_cast<double>(num_jumps[t * dim + jump.matrix_index]);
            const double d1 = static_cast<double>(num_jumps_daughter[t * dim + jump.matrix_index]);
            const double Y = static_cast<double>(num_at_risk[t * num_states + jump.from_state]);
            const double Y1 = static_cast<double>(num_at_risk_daughter[t * num_states + jump.from_state]);
            if (Y == 0) {
                continue;
            }
            sum_num += d1 - Y1 * d / Y;
            D1 += d1;
            D += d;
        }

        double denominator_squared = (D1 - sum_num) * (D - D1 + sum_num);
        if (denominator_squared > 0 && D > 0) {
            aLR += abs(sqrt(D) * sum_num / sqrt(denominator_squared));
        }
    }
    return aLR > 0 ? aLR : -1;
}

double MultistateTree::petoPrentice(const vector<size_t>& num_jumps_daughter, const vector<size_t>& num_at_risk_daughter) {
    double PP = 0;
    for (size_t jump_id = 0; jump_id < response_data->valid_jumps.size(); ++jump_id) {
        const MultistateValidJumpInfo& jump = response_data->valid_jumps[jump_id];
        double sum_num = 0;
        double sum_den = 0;

        for (size_t t : jump_event_time_ids[jump_id]) {
            const double d = static_cast<double>(num_jumps[t * dim + jump.matrix_index]);
            const double d1 = static_cast<double>(num_jumps_daughter[t * dim + jump.matrix_index]);
            const double Y = static_cast<double>(num_at_risk[t * num_states + jump.from_state]);
            const double Y1 = static_cast<double>(num_at_risk_daughter[t * num_states + jump.from_state]);
            if (Y < 2 || Y1 < 1) {
                continue;
            }

            const double at_risk_frac = Y1 / Y;
            const double weight = parent_occupation_probs[t * num_states + jump.from_state] * Y / (1.0 + Y);
            sum_num += weight * (d1 - d * at_risk_frac);
            sum_den += weight * weight * d * at_risk_frac * (1.0 - at_risk_frac) * (Y - d) / (Y - 1.0);
        }

        if (sum_den > 0) {
            PP += sum_num / sqrt(sum_den);
        }
    }

    PP = abs(PP);
    return PP > 0 ? PP : -1;
}

/*
  Fleming--Harrington weights use the left limit p_s(t-) of the parent occupation probability, i.e. the previous grid row
  (jumps are never mapped to grid index 0, so t >= 1). The weight is then predictable and the two-state model reduces to
  the classical G^{a,b} statistic with weights S(t-)^a (1 - S(t-))^b
*/
double MultistateTree::flemingHarrington(const vector<size_t>& num_jumps_daughter, const vector<size_t>& num_at_risk_daughter) {
    long double FH = 0;
    for (size_t jump_id = 0; jump_id < response_data->valid_jumps.size(); ++jump_id) {
        const MultistateValidJumpInfo& jump = response_data->valid_jumps[jump_id];
        long double max_log_weight = -numeric_limits<long double>::infinity();

        // Find a transition-specific scale without computing potentially underflowing raw weights.
        for (size_t t : jump_event_time_ids[jump_id]) {
            const double d = static_cast<double>(num_jumps[t * dim + jump.matrix_index]);
            const double Y = static_cast<double>(num_at_risk[t * num_states + jump.from_state]);
            const double Y1 = static_cast<double>(num_at_risk_daughter[t * num_states + jump.from_state]);
            if (Y < 2 || Y1 < 1 || Y1 >= Y || d >= Y) {
                continue;
            }

            const double occupation_probability = clamp(parent_occupation_probs[(t - 1) * num_states + jump.from_state], 0.0, 1.0);
            const long double log_weight = flemingHarringtonLogWeight(occupation_probability, (*fh_weights_a)[jump.from_state], (*fh_weights_b)[jump.from_state]);
            max_log_weight = max(max_log_weight, log_weight);
        }
        if (!isfinite(max_log_weight)) {
            continue;
        }

        long double sum_num = 0;
        long double sum_den = 0;
        for (size_t t : jump_event_time_ids[jump_id]) {
            const double d = static_cast<double>(num_jumps[t * dim + jump.matrix_index]);
            const double d1 = static_cast<double>(num_jumps_daughter[t * dim + jump.matrix_index]);
            const double Y = static_cast<double>(num_at_risk[t * num_states + jump.from_state]);
            const double Y1 = static_cast<double>(num_at_risk_daughter[t * num_states + jump.from_state]);
            if (Y < 2 || Y1 < 1 || Y1 >= Y || d >= Y) {
                continue;
            }

            const double occupation_probability = clamp(parent_occupation_probs[(t - 1) * num_states + jump.from_state], 0.0, 1.0);
            const long double log_weight = flemingHarringtonLogWeight(occupation_probability, (*fh_weights_a)[jump.from_state], (*fh_weights_b)[jump.from_state]);
            if (!isfinite(log_weight)) {
                continue;
            }
            const long double weight = exp(log_weight - max_log_weight);
            const long double at_risk_frac = static_cast<long double>(Y1 / Y);
            sum_num += weight * (d1 - d * at_risk_frac);
            sum_den += weight * weight * d * at_risk_frac * (1.0 - at_risk_frac) * (Y - d) / (Y - 1.0);
        }

        if (sum_den > 0) {
            FH += sum_num / sqrt(sum_den);
        }
    }

    FH = abs(FH);
    if (!isfinite(FH) || FH <= 0) {
        return -1;
    }
    return static_cast<double>(FH);
}

/*
  Error computations need occupation probabilities and censoring predictions, not one complete Nelson--Aalen matrix for
  every observation. Compute an occupation curve once for each visited leaf and copy the much smaller curve to its rows.
  This removes a num_states factor from the observation-level prediction memory used during scoring.
*/
vector<vector<double>> MultistateTree::computeErrorPredictions(const Data& new_data) {
    bool new_data_provided = new_data.getNumberOfObs() != 0;
    size_t num_obs = new_data_provided ? new_data.getNumberOfObs() : data->getNumberOfObs();
    size_t occupation_size = num_unique_event_times * num_states;

    vector<double> occupation_probabilities(num_obs * occupation_size);
    vector<double> censoring(num_obs * num_censoring_times);
    vector<vector<double>> occupation_cache(num_nodes);

    for (size_t i = 0; i < num_obs; ++i) {
        size_t leaf_id = new_data_provided ? predictionLeafID(new_data, i) : predictionLeafID(i);
        vector<double>& leaf_occupation = occupation_cache[leaf_id];

        // observations in the same leaf have identical Nelson--Aalen estimators and initial distributions
        if (leaf_occupation.empty()) {
            leaf_occupation = occupationProbabilitiesCpp(na[leaf_id], init_dist[leaf_id], num_states, 1);
        }
        copy(leaf_occupation.begin(), leaf_occupation.end(),
             occupation_probabilities.begin() + i * occupation_size);

        const vector<double>& leaf_censoring = KM_censoring_full[leaf_id];
        copy(leaf_censoring.begin(), leaf_censoring.end(), censoring.begin() + i * num_censoring_times);
    }

    vector<vector<double>> result;
    result.reserve(2);
    result.push_back(std::move(occupation_probabilities));
    result.push_back(std::move(censoring));
    return result;
}

// error estimation for multi-state trees
//--------------------------------------------------------------------------------------

/*
  Inverse probability of observation weights for the multi-state scores, one row of weights on the event-time grid per
  observation, each already divided by the number of observations. observation_probabilities holds one curve H on the
  censoring grid per observation (the leaf or averaged leaf estimates). With entry time L, endpoint T and uncensored
  meaning that the final state was reached (an absorption), an observation at event time t has weight
  * 1 / H(t) if L <= t < T (under observation and not yet absorbed),
  * 1 / H(T-) if T <= t, the endpoint is uncensored and the absorption was witnessed (L < T), with H(0-) := H(0) for an
    observation absorbed at time zero (entering at time zero in an absorbing state),
  * 0 otherwise: before entry, after censoring, or for an observation entering after time zero in an absorbing state.
  H(t) is the curve at the last censoring-grid time at or before t, and H(T-) the curve at the last grid time before T.
  Without left truncation, H is the censoring survival function and these are the usual inverse probability of
  censoring weights, computed with the same floating-point operations as before.
*/
namespace {
/*
  the weights of computeIPCWMultistate, with the observation probabilities of an observation at an event time and just
  before its endpoint given by probability_at(row, j) and probability_before_endpoint(row, endpoint)
*/
template <typename ProbabilityAt, typename ProbabilityBeforeEndpoint>
vector<double> computeIPCWMultistateCore(const Data& data, const MultistatePositions& positions,
                                         ProbabilityAt probability_at, ProbabilityBeforeEndpoint probability_before_endpoint) {
    const vector<double>& unique_event_times = positions.grid->event_times;
    const size_t num_obs = data.getNumberOfObs();
    const size_t num_unique_event_times = unique_event_times.size();
    const vector<double>& times = data.getTimes();
    const vector<size_t>& last_observed_times = data.getLastObservedTimes();
    const vector<uint8_t>& censoring_states = data.getCensoringStates();
    vector<double> weights(num_obs * num_unique_event_times, 0);

    for (size_t row = 0; row < num_obs; ++row) {
        const double time = times[last_observed_times[row]];
        const double entry_time = data.getEntryTime(row);
        const bool uncensored = censoring_states[row] == 0;
        // an absorption is witnessed if it happens after entry; absorption at time zero follows an entry at time zero
        const bool witnessed = uncensored && (time > entry_time || time == 0);

        // H(T-): the curve at the last grid time before T, or H(0) for an absorption at time zero
        const double censoring_before_event = probability_before_endpoint(row, time);

        for (size_t j = 0; j < num_unique_event_times; ++j) {
            // the state is unobserved before the entry time
            if (unique_event_times[j] < entry_time) {
                continue;
            }
            size_t index = row * num_unique_event_times + j;
            if (time <= unique_event_times[j] && uncensored) {
                if (witnessed && censoring_before_event > 0) {
                    weights[index] = 1 / (num_obs * censoring_before_event);
                }
            }
            else if (time > unique_event_times[j]) {
                double cens = probability_at(row, j);
                if (cens > 0) {
                    weights[index] = 1 / (num_obs * cens);
                }
            }
            // the remaining case (censored before the event time) has weight zero
        }
    }
    return weights;
}
}

vector<double> computeIPCWMultistate(const Data& data, const MultistatePositions& positions,
                                     const vector<double>& observation_probabilities) {
    // the last grid time at or before each event time (num_censoring_times if there is none)
    const vector<size_t>& censoring_time_ids = positions.grid->event_censoring_time_ids;
    const size_t num_obs = data.getNumberOfObs();
    const size_t num_censoring_times = positions.grid->censoring_times.size();
    if (observation_probabilities.size() != num_obs * num_censoring_times) {
        throw invalid_argument("The observation-probability curves do not match the observations and censoring grid");
    }
    if (positions.censoring_endpoint_ids.size() != num_obs) {
        throw invalid_argument("The multi-state response positions do not match the data");
    }
    return computeIPCWMultistateCore(data, positions,
        [&](size_t row, size_t j) {
            return censoring_time_ids[j] == num_censoring_times ? 1.0 :
                observation_probabilities[row * num_censoring_times + censoring_time_ids[j]];
        },
        [&](size_t row, double time) {
            const size_t left_limit_id = positions.endpointLeftLimitID(row, time);
            return left_limit_id < num_censoring_times ?
                observation_probabilities[row * num_censoring_times + left_limit_id] : 1.0;
        });
}

vector<double> computeIPCWMultistateCompressed(const Data& data, const MultistatePositions& positions,
                                               const vector<double>& compressed_probabilities) {
    const size_t num_obs = data.getNumberOfObs();
    const size_t row_size = positions.grid->event_times.size() + 1;
    if (compressed_probabilities.size() != num_obs * row_size) {
        throw invalid_argument("The compressed observation probabilities do not match the observations and event times");
    }
    if (positions.censoring_endpoint_ids.size() != num_obs) {
        throw invalid_argument("The multi-state response positions do not match the data");
    }
    return computeIPCWMultistateCore(data, positions,
        [&](size_t row, size_t j) {
            return compressed_probabilities[row * row_size + j];
        },
        [&](size_t row, double) {
            return compressed_probabilities[row * row_size + row_size - 1];
        });
}

// same function as above but where the occupation probabilities are instead given by a flattened vector
vector<double> computeBrierScoreCppMultistate(const vector<bool>& states_ind, const vector<double>& weights, const vector<double>& unique_event_times,
                                              const vector<double>& occupation_probs, const vector<double>& state_weights) {
    size_t num_unique_event_times = unique_event_times.size();
    size_t num_states = state_weights.size();
    size_t num_obs = weights.size() / num_unique_event_times;
    vector<double> brier(num_unique_event_times * num_states, 0);

    for (size_t i = 0; i < num_obs; ++i) {
        size_t obs_index = i * num_unique_event_times * num_states;
        for (size_t t = 0; t < num_unique_event_times; ++t) {
            size_t time_index = obs_index + t * num_states;
            double ipcw = weights[i * num_unique_event_times + t];
            if (ipcw == 0) {
                continue;
            }
            // difference to survival: need to compute a contribution to the score across all states
            for (size_t j = 0; j < num_states; ++j) {
                double residual = occupation_probs[time_index + j] - static_cast<double>(states_ind[time_index + j]);
                brier[t * num_states + j] += ipcw * residual * residual * state_weights[j];
            }
        }
    }
    return brier;
}

// same function as above but where the occupation probabilities are instead given by a flattened vector
vector<double> computeKLScoreCppMultistate(const vector<bool>& states_ind, const vector<double>& weights, const vector<double>& unique_event_times,
                                           const vector<double>& occupation_probs, const vector<double>& state_weights) {
    size_t num_unique_event_times = unique_event_times.size();
    size_t num_states = state_weights.size();
    size_t num_obs = weights.size() / num_unique_event_times;
    vector<double> kl(num_unique_event_times * num_states, 0);

    for (size_t i = 0; i < num_obs; ++i) {
        size_t obs_index = i * num_unique_event_times * num_states;
        for (size_t t = 0; t < num_unique_event_times; ++t) {
            size_t time_index = obs_index + t * num_states;
            double ipcw = weights[i * num_unique_event_times + t];
            if (ipcw == 0) {
                continue;
            }
            for (size_t j = 0; j < num_states; ++j) {
                if (states_ind[time_index + j] && state_weights[j] != 0) {
                    double occupation_probability = probabilityForLogScore(occupation_probs[time_index + j]);
                    kl[t * num_states + j] -= ipcw * log(occupation_probability) * state_weights[j];
                }
            }
        }
    }
    return kl;
}

vector<double> computeSphericalScoreCppMultistate(const vector<bool>& states_ind, const vector<double>& weights, const vector<double>& unique_event_times,
                                                  const vector<double>& occupation_probs, const vector<double>& state_weights) {
    size_t num_unique_event_times = unique_event_times.size();
    size_t num_states = state_weights.size();
    size_t num_obs = weights.size() / num_unique_event_times;
    vector<double> spherical(num_unique_event_times * num_states, 0);

    for (size_t i = 0; i < num_obs; ++i) {
        size_t obs_index = i * num_unique_event_times * num_states;
        for (size_t t = 0; t < num_unique_event_times; ++t) {
            size_t time_index = obs_index + t * num_states;
            double ipcw = weights[i * num_unique_event_times + t];
            if (ipcw == 0) {
                continue;
            }
            // compute the sum appearing in the denominator
            double den = 0;
            for (size_t j = 0; j < num_states; ++j) {
                den += state_weights[j] * occupation_probs[time_index + j] * occupation_probs[time_index + j];
            }
            den = sqrt(den);

            for (size_t j = 0; j < num_states; ++j) {
                if (states_ind[time_index + j]) {
                    double reward = den > 0 ? state_weights[j] * occupation_probs[time_index + j] / den : 0;
                    spherical[t * num_states + j] += ipcw * (1 - reward);
                }
            }
        }
    }
    return spherical;
}

// miscellaneous functions related to multi-states
//--------------------------------------------------------------------------------------

/*
  computes the vector of unique event times for multi-state data, excluding censoring and (left-truncation) entry times.
  Each padded trajectory is scanned separately, so the entry of one observation is never compared with the final
  (padding) entry of the preceding observation
*/
vector<double> uniqueEventTimesMultistate(const vector<double>& times, const vector<uint8_t>& states, size_t max_response_length) {
    if (max_response_length == 0 || times.size() != states.size() || times.size() % max_response_length != 0) {
        throw invalid_argument("Invalid flattened multi-state response data");
    }
    vector<double> result;
    result.push_back(0);    // 0 is always included

    // pick out the transition times, i.e. the times that are neither entry times nor censoring times
    for (size_t offset = 0; offset < times.size(); offset += max_response_length) {
        for (size_t j = 1; j < max_response_length && states[offset + j] != 0; ++j) {
            if (times[offset + j] != 0 && states[offset + j] != states[offset + j - 1]) {
                result.push_back(times[offset + j]);
            }
        }
    }

    // now sort the values and remove duplicates
    sort(result.begin(), result.end());
    auto last = unique(result.begin(), result.end());
    result.erase(last, result.end());   // save memory
    result.shrink_to_fit();
    return result;
}

/*
  the censoring grid contains the event times and every endpoint. With max_response_length > 0, it also contains every
  entry time, which are all zero without left truncation. The observation-probability curves then only change at grid
  times, so a curve is exactly represented by its values on the grid
*/
vector<double> uniqueCensoringTimesMultistate(const vector<double>& unique_event_times, const vector<double>& times,
                                              const vector<size_t>& last_observed_times, size_t max_response_length) {
    vector<double> result = unique_event_times;
    result.reserve(unique_event_times.size() + 2 * last_observed_times.size());
    for (size_t id : last_observed_times) {
        result.push_back(times[id]);
    }
    if (max_response_length > 0) {
        for (size_t offset = 0; offset < times.size(); offset += max_response_length) {
            result.push_back(times[offset]);
        }
    }

    sort(result.begin(), result.end());
    auto last = unique(result.begin(), result.end());
    result.erase(last, result.end());
    // this grid is retained by the fitted tree, so release capacity left by duplicate endpoints
    result.shrink_to_fit();
    return result;
}

/*
  maps each response time to the fitted event-time grid. When the grid is thinned, several successive transitions can
  otherwise map to the same time. Keep the mapped transitions strictly ordered within each observation, and delay censoring
  until after the final mapped transition, so the binned paths remain valid paths.
*/
vector<size_t> computeResponseEventTimeIDsMultistate(const vector<double>& unique_event_times, const vector<double>& times,
                                                     const vector<uint8_t>& states, uint8_t max_response_length) {
    if (times.size() != states.size() || max_response_length == 0 || times.size() % max_response_length != 0) {
        throw invalid_argument("Invalid flattened multi-state response data");
    }
    if (unique_event_times.empty()) {
        throw invalid_argument("The multi-state event-time grid cannot be empty");
    }

    const size_t num_event_times = unique_event_times.size();
    const size_t num_obs = times.size() / max_response_length;
    vector<size_t> response_event_time_ids(times.size(), 0);
    vector<size_t> transition_positions;
    vector<size_t> mapped_transition_ids;
    transition_positions.reserve(max_response_length - 1);
    mapped_transition_ids.reserve(max_response_length - 1);

    for (size_t obs = 0; obs < num_obs; ++obs) {
        const size_t offset = obs * max_response_length;

        // determine the response length of the observation 
        // (the total number of states occupied until absorption)
        size_t response_length = 1;
        while (response_length < max_response_length && states[offset + response_length] != 0) {
            ++response_length;
        }

        // reuse these two small buffers instead of allocating them separately for every observation
        transition_positions.clear();
        mapped_transition_ids.clear();

        for (size_t j = 1; j < response_length; ++j) {
            const size_t index = offset + j;
            // means that censoring has occured
            if (states[index] == states[index - 1]) {
                continue;
            }

            // find the smallest unique event time larger than or equal to the current observation time
            auto it = lower_bound(unique_event_times.begin(), unique_event_times.end(), times[index]);
            // find the number of steps from the first unique event time until the current observation time
            size_t event_time_id = static_cast<size_t>(it - unique_event_times.begin());
            // ensures that we don't choose an event time which is out of bounds
            if (event_time_id >= num_event_times) {
                event_time_id = num_event_times - 1;
            }
            transition_positions.push_back(index);
            mapped_transition_ids.push_back(event_time_id);
        }

        // we compute the number of transitions separately to ensure that the grid is big enough to handle it
        const size_t num_transitions = mapped_transition_ids.size();
        if (num_transitions >= num_event_times) {
            throw invalid_argument("num_event_times is too small to preserve the order of a multi-state response path");
        }

        // prefer the existing lower-bound mapping and only move a transition when
        // thinning would collapse it onto an earlier transition from the same path
        for (size_t j = 0; j < num_transitions; ++j) {
            // ensure that the earliest jump time is never zero and that a new transition always gets its own time
            const size_t earliest_id = j == 0 ? 1 : mapped_transition_ids[j - 1] + 1;
            mapped_transition_ids[j] = max(mapped_transition_ids[j], earliest_id);
        }

        // near the right edge there may not be room to move transitions forward
        // move the affected tail backwards while retaining strict ordering
        if (num_transitions > 0 && mapped_transition_ids.back() >= num_event_times) {
            mapped_transition_ids.back() = num_event_times - 1;
            for (size_t j = num_transitions - 1; j > 0; --j) {
                mapped_transition_ids[j - 1] = min(mapped_transition_ids[j - 1], mapped_transition_ids[j] - 1);
            }
        }

        for (size_t j = 0; j < num_transitions; ++j) {
            response_event_time_ids[transition_positions[j]] = mapped_transition_ids[j];
        }

        /*
          the first position holds the entry time. An observation entering at time zero belongs to the time-zero row;
          a left-truncated observation is at risk on (L, R] and therefore joins at the first grid time after L (which
          may be past the final grid time). Thinning can move the first transition before that time, in which case
          entry is moved back so the observation is at risk when its first transition is counted
        */
        size_t entry_time_id = 0;
        if (times[offset] > 0) {
            entry_time_id = static_cast<size_t>(
                upper_bound(unique_event_times.begin(), unique_event_times.end(), times[offset]) - unique_event_times.begin());
            if (num_transitions > 0) {
                entry_time_id = min(entry_time_id, mapped_transition_ids.front());
            }
        }
        response_event_time_ids[offset] = entry_time_id;

        if (response_length >= 2) {
            const size_t last_index = offset + response_length - 1;
            // if censoring occurs
            if (states[last_index] == states[last_index - 1]) {
                // determine the first element in unique_event_times larger than the current time
                auto it = upper_bound(unique_event_times.begin(), unique_event_times.end(), times[last_index]);
                // determine number of jumps until the censoring time
                size_t censoring_time_id = static_cast<size_t>(it - unique_event_times.begin());
                // for ensuring that censoring always occurs after the final event has taken place
                if (num_transitions > 0) {
                    censoring_time_id = max(censoring_time_id, mapped_transition_ids.back() + 1);
                }
                response_event_time_ids[last_index] = censoring_time_id;
            }
        }
    }
    return response_event_time_ids;
}

// the time grids of a multi-state model, derived from the training data (see the definition)
MultistateGrid::MultistateGrid(const Data& data, size_t num_event_times) {
    event_times = uniqueEventTimesMultistate(data.getTimes(), data.getStates(), data.getMaxResponseLength());

    // if the user has specified a number of event times, thin the vector of unique event times
    if (num_event_times > 0) {
        event_times = thinUniqueEventTimes(event_times, num_event_times);
    }
    censoring_times = uniqueCensoringTimesMultistate(event_times, data.getTimes(), data.getLastObservedTimes(),
                                                     data.getMaxResponseLength());

    const size_t num_event_grid_times = event_times.size();
    const size_t num_censoring_times = censoring_times.size();
    event_censoring_time_ids.assign(num_event_grid_times, num_censoring_times);
    size_t censoring_time_id = 0;
    for (size_t t = 0; t < num_event_grid_times; ++t) {
        // both grids are sorted, so one forward pass replaces a separate binary search for every event time
        while (censoring_time_id + 1 < num_censoring_times && censoring_times[censoring_time_id + 1] <= event_times[t]) {
            ++censoring_time_id;
        }
        if (censoring_time_id < num_censoring_times && censoring_times[censoring_time_id] <= event_times[t]) {
            event_censoring_time_ids[t] = censoring_time_id;
        }
    }
}

// the positions of the response paths of data on the grids of a fitted model (see the definition)
MultistatePositions::MultistatePositions(const Data& data, shared_ptr<const MultistateGrid> grid) : grid {std::move(grid)} {
    if (this->grid == nullptr) {
        throw invalid_argument("The multi-state time grids are missing");
    }
    const vector<double>& times = data.getTimes();
    const vector<size_t>& last_observed_times = data.getLastObservedTimes();
    const vector<double>& censoring_times = this->grid->censoring_times;
    response_event_time_ids = computeResponseEventTimeIDsMultistate(this->grid->event_times, times, data.getStates(),
                                                                    data.getMaxResponseLength());

    const size_t num_obs = data.getNumberOfObs();
    censoring_endpoint_ids.resize(num_obs);
    censoring_entry_ids.assign(num_obs, 0);
    for (size_t i = 0; i < num_obs; ++i) {
        const double endpoint = times[last_observed_times[i]];
        censoring_endpoint_ids[i] = static_cast<size_t>(
            lower_bound(censoring_times.begin(), censoring_times.end(), endpoint) - censoring_times.begin());
        // a left-truncated observation joins the censoring risk set at the first censoring-grid time after its entry
        const double entry_time = data.getEntryTime(i);
        if (entry_time > 0) {
            censoring_entry_ids[i] = static_cast<size_t>(
                upper_bound(censoring_times.begin(), censoring_times.end(), entry_time) - censoring_times.begin());
        }
    }
}

size_t MultistatePositions::endpointLeftLimitID(size_t observation, double endpoint) const {
    const vector<double>& censoring_times = grid->censoring_times;
    const size_t endpoint_id = censoring_endpoint_ids[observation];
    if (endpoint_id > 0) {
        return endpoint_id - 1;
    }
    // the first grid time is at or after the endpoint, so the endpoint is itself a grid time only if it equals the first
    return !censoring_times.empty() && censoring_times[0] <= endpoint ? 0 : censoring_times.size();
}

/*
  the first event time at which the state of a trajectory is observed: zero for an entry at time zero and otherwise the
  first event time at or after the entry time L, since the state at entry is recorded
*/
size_t observedEntryEventTimeID(const vector<double>& event_times, double entry_time) {
    if (entry_time <= 0) {
        return 0;
    }
    return static_cast<size_t>(lower_bound(event_times.begin(), event_times.end(), entry_time) - event_times.begin());
}

/*
  the observed state ID of every response path at every event time, num_states where the state is not observed.
  Scoring reads the raw response times and not their grid IDs (computeResponseEventTimeIDsMultistate), which serve the
  estimation: these move a transition after the last grid time back onto the grid (e.g. in new data) and keep the
  transitions of a path on distinct grid times (thinning, transitions at the same time). Here the state at event time t
  is the state after every transition at or before t, as for the inverse probability of observation weights
  (computeIPCWMultistate). It is observed from the first event time at or after the entry time and, for a censored
  path, up to the last event time at or before the censoring time
*/
vector<uint8_t> observedStateIDsMultistate(const Data& data, const vector<double>& event_times) {
    const vector<double>& times = data.getTimes();
    const vector<uint8_t>& states = data.getStates();
    const vector<size_t>& last_observed_times = data.getLastObservedTimes();
    const vector<uint8_t>& censoring_states = data.getCensoringStates();
    const size_t max_response_length = data.getMaxResponseLength();
    const size_t num_obs = data.getNumberOfObs();
    const size_t num_event_times = event_times.size();
    const uint8_t missing_state = data.getNumberOfStates();
    vector<uint8_t> result(num_obs * num_event_times, missing_state);

    for (size_t i = 0; i < num_obs; ++i) {
        // determine the actual response length from the padded data representation
        const size_t response_offset = i * max_response_length;
        size_t response_length = 1;
        while (response_length < max_response_length && states[response_offset + response_length] != 0) {
            ++response_length;
        }

        // the state of a censored path is observed up to the last event time at or before the censoring time
        size_t end_id = num_event_times;
        if (censoring_states[i] != 0) {
            const double censoring_time = times[last_observed_times[i]];
            end_id = static_cast<size_t>(
                upper_bound(event_times.begin(), event_times.end(), censoring_time) - event_times.begin());
        }

        uint8_t current_state = states[response_offset] - 1;
        size_t next_response_position = 1;
        // the state of a left-truncated trajectory is not observed before it enters
        for (size_t t = observedEntryEventTimeID(event_times, data.getEntryTime(i)); t < end_id; ++t) {
            // transitions at or before t change the observed state at t, while a repeated final state only marks censoring
            while (next_response_position < response_length) {
                const size_t response_index = response_offset + next_response_position;
                if (states[response_index] == states[response_index - 1]) {
                    ++next_response_position;
                    continue;
                }
                if (times[response_index] > event_times[t]) {
                    break;
                }
                current_state = states[response_index] - 1;
                ++next_response_position;
            }
            result[i * num_event_times + t] = current_state;
        }
    }
    return result;
}

// one true state indicator at each observed time (see observedStateIDsMultistate), flattened as (observation, time, state)
vector<bool> computeStateIndicatorsMultistate(const Data& data, const MultistatePositions& positions) {
    const size_t num_states = data.getNumberOfStates();
    const vector<uint8_t> observed_states = observedStateIDsMultistate(data, positions.grid->event_times);
    vector<bool> result(observed_states.size() * num_states, false);
    for (size_t index = 0; index < observed_states.size(); ++index) {
        if (observed_states[index] < num_states) {
            result[index * num_states + observed_states[index]] = true;
        }
    }
    return result;
}

// computes occupation probabilities from flattened Nelson-Aalen estimators and one initial distribution per estimator
vector<double> occupationProbabilitiesCpp(const vector<double>& na, const vector<double>& init, size_t num_states, size_t num_estimators) {
    if (num_estimators == 0 || num_states == 0) {
        return {};
    }
    size_t stride_length = na.size() / num_estimators;
    size_t dim = num_states * num_states;
    size_t num_unique_event_times = stride_length / dim;
    vector<double> result(num_estimators * num_unique_event_times * num_states, 0);     // num_estimators corresponds to num_obs
    vector<double> previous(num_states, 0);
    vector<double> current(num_states, 0);

    /*
      we only need init * product integral, not the full product-integral matrix. Update that probability row directly,
      reducing both the working memory and one complete matrix dimension in the computation (rolling matrix approach)
    */
    for (size_t estimator = 0; estimator < num_estimators; ++estimator) {
        size_t init_index = estimator * num_states;
        size_t result_index = estimator * num_unique_event_times * num_states;
        copy(init.begin() + init_index, init.begin() + init_index + num_states, previous.begin());
        copy(previous.begin(), previous.end(), result.begin() + result_index);          // p(0) = init

        size_t na_index = estimator * num_unique_event_times * dim;
        for (size_t t = 1; t < num_unique_event_times; ++t) {
            fill(current.begin(), current.end(), 0);
            size_t current_matrix = na_index + t * dim;
            size_t previous_matrix = current_matrix - dim;
            for (size_t from_state = 0; from_state < num_states; ++from_state) {
                double previous_probability = previous[from_state];
                for (size_t to_state = 0; to_state < num_states; ++to_state) {
                    size_t matrix_index = from_state * num_states + to_state;
                    double contribution = na[current_matrix + matrix_index] - na[previous_matrix + matrix_index];
                    if (from_state == to_state) {
                        ++contribution;
                    }
                    current[to_state] += previous_probability * contribution;
                }
            }
            copy(current.begin(), current.end(), result.begin() + result_index + t * num_states);
            previous.swap(current);
        }
    }
    return result;
}
