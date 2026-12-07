#include "Tree.h"

#include <cmath>

void Tree::initialise(shared_ptr<Data> data, unsigned int mtry, unsigned int min_node_size, double max_depth,
                      unsigned int nsplits, string splitrule, bool honest, unsigned int seed, double splitrule_par) {
    // initialise with the chosen hyperparameters
    this->data = data;
    this->mtry = mtry;
    this->min_node_size = min_node_size;
    this->nsplits = nsplits;
    this->splitrule = splitrule;
    this->splitrule_par = splitrule_par;
    this->honest = honest;
    this->max_depth = max_depth;

    // initialise tree info
    num_nodes = 1;
    num_terminal_nodes = 0;
    prediction_node_IDs = vector<size_t>(data->getNumberOfObs(), 0);

    // set seed
    random_number_generator.seed(seed);
}

void Tree::setRNG(mt19937 rng) {
    random_number_generator = rng;
}

void Tree::recordLeafMembers(size_t node_index, const vector<size_t>& estimation_obs) {
    if (data->getNumberOfObs() > static_cast<size_t>(noNode())) {
        throw runtime_error("Component aggregation supports at most 2^32 - 1 training observations");
    }
    if (leaf_member_lists.size() <= node_index) {
        leaf_member_lists.resize(node_index + 1);
    }
    vector<uint32_t>& leaf = leaf_member_lists[node_index];
    leaf.reserve(estimation_obs.size());
    for (size_t observation : estimation_obs) {
        leaf.push_back(static_cast<uint32_t>(observation));
    }
}

size_t Tree::predictionLeafID(const vector<double>& x) {
    size_t current_node = 0;
    const vector<bool>& categorical = data->getCategorical();
    while (left_daughters[current_node] != 0) { // while not yet in a terminal node
        size_t split_feature = feature_IDs[current_node];
        size_t left_daughter = left_daughters[current_node];
        // if the feature is categorical, check whether the coordinate of x belongs to the left or right subset
        if (categorical[split_feature]) {
            const vector<double>& left_subset = thresholds[current_node];
            if (find(left_subset.begin(), left_subset.end(), x[split_feature]) != left_subset.end()) {
                current_node = left_daughter;
            }
            else {
                // right daughter is always the left plus one
                current_node = left_daughter + 1;
            }
        }
        // if the feature is continuous, check whether the coordinate of x is below the threshold
        else {
            if (x[split_feature] <= thresholds[current_node][0]) {
                current_node = left_daughter;
            }
            else {
                // right daughter is always the left plus one
                current_node = left_daughter + 1;
            }
        }
    }
    return(current_node);
}

size_t Tree::predictionLeafID(size_t observation) {
    return predictionLeafID(*data, observation);
}

size_t Tree::predictionLeafID(const Data& prediction_data, size_t observation) {
    size_t current_node = 0;
    const vector<bool>& categorical = data->getCategorical();
    const double* x = prediction_data.get_x_row_ptr(observation);
    while (left_daughters[current_node] != 0) {
        size_t split_feature = feature_IDs[current_node];
        double value = x[split_feature];
        if (categorical[split_feature]) {
            const vector<double>& left_subset = thresholds[current_node];
            current_node = find(left_subset.begin(), left_subset.end(), value) != left_subset.end() ?
                left_daughters[current_node] : left_daughters[current_node] + 1;
        } else {
            current_node = value <= thresholds[current_node][0] ?
                left_daughters[current_node] : left_daughters[current_node] + 1;
        }
    }
    return current_node;
}

size_t Tree::predictionLeafIDPermuted(size_t observation, size_t feature, double value) {
    size_t current_node = 0;
    const vector<bool>& categorical = data->getCategorical();
    const double* x = data->get_x_row_ptr(observation);
    while (left_daughters[current_node] != 0) {
        size_t split_feature = feature_IDs[current_node];
        double split_value = split_feature == feature ? value : x[split_feature];
        if (categorical[split_feature]) {
            const vector<double>& left_subset = thresholds[current_node];
            current_node = find(left_subset.begin(), left_subset.end(), split_value) != left_subset.end() ?
                left_daughters[current_node] : left_daughters[current_node] + 1;
        } else {
            current_node = split_value <= thresholds[current_node][0] ?
                left_daughters[current_node] : left_daughters[current_node] + 1;
        }
    }
    return current_node;
}

size_t Tree::predictionLeafIDVIMP(size_t observation, size_t feature, mt19937& rng) {
    size_t current_node = 0;
    const vector<bool>& categorical = data->getCategorical();
    const double* x = data->get_x_row_ptr(observation);
    while (left_daughters[current_node] != 0) {
        size_t split_feature = feature_IDs[current_node];
        if (split_feature == feature) {
            size_t left_daughter = left_daughters[current_node];
            discrete_distribution<size_t> daughter_id({
                static_cast<double>(node_sizes[left_daughter]),
                static_cast<double>(node_sizes[left_daughter + 1])
            });
            current_node = left_daughter + daughter_id(rng);
        } else {
            double value = x[split_feature];
            if (categorical[split_feature]) {
                const vector<double>& left_subset = thresholds[current_node];
                current_node = find(left_subset.begin(), left_subset.end(), value) != left_subset.end() ?
                    left_daughters[current_node] : left_daughters[current_node] + 1;
            } else {
                current_node = value <= thresholds[current_node][0] ?
                    left_daughters[current_node] : left_daughters[current_node] + 1;
            }
        }
    }
    return current_node;
}

// samples split points for continuous splits, returns number of final split points (zero indicates no possible splits)
size_t Tree::sampleSplitPoints(vector<double>& split_points, const vector<size_t>& indices, size_t feature) {
  // extract candidate split points
  vector<double> potential_split_points = data->getValues(indices, feature);
  bool has_missing_values = any_of(
    potential_split_points.begin(), potential_split_points.end(),
    [](double value) { return std::isnan(value); });
  potential_split_points.erase(remove_if(potential_split_points.begin(), potential_split_points.end(),
    [](double value) { return std::isnan(value); }), potential_split_points.end());

  // sort and remove duplicates to obtain the final set of candidate split points
  sort(potential_split_points.begin(), potential_split_points.end());
  potential_split_points.erase(unique(potential_split_points.begin(), potential_split_points.end()), potential_split_points.end());

  // no possible splits
  if (potential_split_points.empty() ||
      (potential_split_points.size() < 2 && !has_missing_values)) {
      return 0;
  }

  // now sample nsplits points
  size_t nsplits_final;
  if (potential_split_points.size() <= nsplits) {
      split_points = potential_split_points;
      nsplits_final = potential_split_points.size();
  } else {
      sample(potential_split_points.begin(), potential_split_points.end(), back_inserter(split_points), nsplits, random_number_generator);
      nsplits_final = nsplits;
  }
  sort(split_points.begin(), split_points.end());
  return nsplits_final;
}

// samples partitions for categorical splits, returns true if no possible splits
bool Tree::generateCategoricalPartitions(
    const vector<double>& feature_values,
    unordered_set<uint64_t>& partition_masks,
    bool has_missing_values) {
    size_t num_feature_values = feature_values.size();

    if (num_feature_values == 0 ||
        (num_feature_values < 2 && !has_missing_values)) {
        return true;
    }
    if (num_feature_values > 63) {  // prevent 64 bit-integer overflow
        num_feature_values = 63;
    }

    // Without missing values, complementary subsets describe the same split,
    // so fix the final category in the right daughter. Missing values are
    // always routed right, which breaks that symmetry: both orientations (and
    // all observed categories versus missing) must then remain candidates.
    uint64_t total_partitions = has_missing_values ?
        (1ULL << num_feature_values) - 1 :
        (1ULL << (num_feature_values - 1)) - 1;
    size_t num_splits_to_try = nsplits;
    if (nsplits > total_partitions) {
        num_splits_to_try = total_partitions;
    }

    // sample unique partition IDs (bitmasks)
    uniform_int_distribution<uint64_t> dist(1, total_partitions);
    while(partition_masks.size() < num_splits_to_try) {
        partition_masks.insert(dist(random_number_generator));
    }
    return false;
}

bool Tree::admissibleSplit(size_t num_left, size_t num_right, size_t num_holdout_left, size_t num_holdout_right) const {
    if (!honest) {
        return num_left >= min_node_size && num_right >= min_node_size;
    }
    return num_left > 0 && num_right > 0 && num_holdout_left >= min_node_size && num_holdout_right >= min_node_size;
}

bool Tree::tooSmallToSplit(size_t node_index) const {
    if (!honest) {
        return node_obs[node_index].size() < 2 * static_cast<size_t>(min_node_size);
    }
    return node_obs[node_index].size() < 2 || holdout_node_obs[node_index].size() < 2 * static_cast<size_t>(min_node_size);
}

vector<size_t> Tree::holdoutRightCounts(size_t node_index, size_t feature, const vector<double>& split_points) const {
    if (!honest) {
        return {};
    }
    // bucket each observation by the number of split points below its value, as for the splitting sample
    size_t num_split_points = split_points.size();
    vector<size_t> bucket_counts(num_split_points + 1, 0);
    for (size_t i : holdout_node_obs[node_index]) {
        double feature_value = data->get_x(i, feature);
        size_t bucket = std::isnan(feature_value) ? num_split_points :
          lower_bound(split_points.begin(), split_points.end(), feature_value) - split_points.begin();
        ++bucket_counts[bucket];
    }
    // an observation in bucket b goes right for every split point below b
    vector<size_t> right_counts(num_split_points, 0);
    size_t current_count = 0;
    for (size_t bucket = num_split_points; bucket > 0; --bucket) {
        current_count += bucket_counts[bucket];
        right_counts[bucket - 1] = current_count;
    }
    return right_counts;
}

vector<size_t> Tree::holdoutCategoryCounts(size_t node_index, size_t feature, const vector<double>& feature_values) const {
    if (!honest) {
        return {};
    }
    vector<size_t> category_counts(feature_values.size(), 0);
    for (size_t i : holdout_node_obs[node_index]) {
        double feature_value = data->get_x(i, feature);
        if (std::isnan(feature_value)) {
            continue;
        }
        auto position = lower_bound(feature_values.begin(), feature_values.end(), feature_value);
        if (position != feature_values.end() && *position == feature_value) {
            ++category_counts[position - feature_values.begin()];
        }
    }
    return category_counts;
}

size_t Tree::holdoutLeftCount(const vector<size_t>& category_counts, uint64_t mask) {
    size_t count = 0;
    for (size_t category = 0; category < category_counts.size() && category < 63; ++category) {
        if ((mask >> category) & 1) {
            count += category_counts[category];
        }
    }
    return count;
}

// function to grow a tree
void Tree::grow() {
  // maybe bootstrap weights should be here if we choose to implement general bootstrap schemes

  size_t num_queue = 1;
  size_t depth = 0;
  size_t left_most_node = 0;

  // while not all nodes terminal, continue growing the tree
  size_t i = 0;
  depths.push_back(depth);
  while (num_queue > 0) {
    bool is_leaf = createSplit(i);
    if (is_leaf) {
        num_queue--;
        left_daughters.push_back(0);  // 0 indicates no daughters
        num_terminal_nodes++;
    }
    else {
        num_queue++;
        left_daughters.push_back(num_nodes);
        num_nodes += 2;
        if (i >= left_most_node) {
            depth++;
            left_most_node = num_nodes - 2;
        }
        // only for info, technically redundant
        depths.push_back(depth);
        depths.push_back(depth);
    }
    i++;
  }

  tree_depth = depth;
  cleanUpTree();
}
