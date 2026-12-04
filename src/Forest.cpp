#include "Forest.h"

#include <numeric>

mt19937 makeVIMPTreeRNG(int feature_seed, size_t tree_id) {
    seed_seq::result_type seed_data[2] = {
        static_cast<seed_seq::result_type>(feature_seed),
        static_cast<seed_seq::result_type>(tree_id)
    };
    seed_seq tree_seed(seed_data, seed_data + 2);
    return mt19937(tree_seed);
}

void collectComponentWeights(const vector<pair<const Tree*, size_t>>& nodes, ComponentWeights& weights) {
    weights.clear();
    const uint64_t exact_limit = static_cast<uint64_t>(1) << 53;
    const uint64_t rounded_scale = static_cast<uint64_t>(1) << 62;

    // the number of contributing nodes and the least common multiple of their sizes, while it is small enough
    uint64_t num_nodes = 0;
    uint64_t common_multiple = 1;
    bool exact = true;
    for (const pair<const Tree*, size_t>& item : nodes) {
        const uint64_t size = item.first->memberEnd(item.second) - item.first->memberBegin(item.second);
        if (size == 0) {
            continue;
        }
        ++num_nodes;
        if (exact) {
            const uint64_t factor = common_multiple / std::gcd(common_multiple, size);
            if (factor > exact_limit / size) {
                exact = false;
            } else {
                common_multiple = factor * size;
            }
        }
    }
    if (num_nodes == 0) {
        return;
    }
    if (exact && common_multiple > exact_limit / num_nodes) {
        exact = false;
    }

    for (const pair<const Tree*, size_t>& item : nodes) {
        const Tree* tree = item.first;
        const size_t begin = tree->memberBegin(item.second);
        const size_t end = tree->memberEnd(item.second);
        const uint64_t size = end - begin;
        if (size == 0) {
            continue;
        }
        const int64_t unit = static_cast<int64_t>(exact ? common_multiple / size : rounded_scale / (num_nodes * size));
        const vector<uint32_t>& members = tree->getMembers();
        for (size_t k = begin; k < end; ++k) {
            const uint32_t observation = members[k];
            if (weights.units[observation] == 0) {
                weights.touched.push_back(observation);
            }
            weights.units[observation] += unit;
        }
        weights.total += unit * static_cast<int64_t>(size);
    }
}

void Forest::initialise(shared_ptr<Data> data, unsigned int mtry, unsigned int min_node_size, double max_depth, unsigned int nsplits,
                        string splitrule, unsigned int ntrees, bool honest, bool swr, double sample_rate, bool double_bootstrap,
                        unsigned int seed, unsigned int nworkers, double splitrule_par) {
    // initialise with the chosen hyperparameters
    this->data = data;
    this->mtry = mtry;
    this->min_node_size = min_node_size;
    this->nsplits = nsplits;
    this->ntrees = ntrees;
    this->trees.reserve(ntrees);
    this->seed = seed;
    this->splitrule = splitrule;
    this->splitrule_par = splitrule_par;
    this->honest = honest;
    this->swr = swr;
    this->sample_rate = sample_rate;
    this->double_bootstrap = double_bootstrap;
    this->max_depth = max_depth;
    
    // set number of threads to use during fitting and predicting
    int max_workers = thread::hardware_concurrency();
    if (nworkers <= max_workers && nworkers >= 1) {
        this->nworkers = nworkers;
    } else {
        this->nworkers = max_workers;
    }
    random_number_generator.seed(seed);
}

void Forest::computeForestQuantities() {
    double total_num_nodes = 0;
    double total_num_terminal_nodes = 0;
    double sum_tree_depth = 0;
    
    // update tree info
    for (const auto& tree : trees) {
        total_num_nodes += tree->getNumberOfNodes();
        total_num_terminal_nodes += tree->getNumberOfTerminalNodes();
        sum_tree_depth += tree->getTreeDepth();
    }
    
    double num_trees = static_cast<double>(ntrees);
    this->avg_num_nodes = total_num_nodes/num_trees;
    this->avg_num_terminal_nodes = total_num_terminal_nodes/num_trees;
    this->avg_tree_depth = sum_tree_depth/num_trees;
}

// translates the matrix of booleans into a matrix of actual indices
void OOBNonBoolIndices(vector<vector<size_t>>& oob_indices_non_bool, const vector<vector<bool>>& oob_indices) {
    size_t ntrees = oob_indices.size();
    size_t num_obs = oob_indices[0].size();
    oob_indices_non_bool.clear();
    oob_indices_non_bool.reserve(ntrees);
    for (size_t i = 0; i < ntrees; ++i) {
        vector<size_t> indices;
        for (size_t j = 0; j < num_obs; ++j) {
            if (oob_indices[i][j]) {
                indices.push_back(j);
            }
        }
        oob_indices_non_bool.push_back(indices);
    }
}
