#ifndef FOREST_H
#define FOREST_H

#include "Data.h"
#include "Tree.h"
#ifdef _OPENMP
#include <omp.h>
#else
inline int omp_get_thread_num() { return 0; }
#endif
#include <thread>
#include <limits>

// Creates a deterministic, tree-specific RNG for parallel VIMP computations.
mt19937 makeVIMPTreeRNG(int feature_seed, size_t tree_id);

/*
  Forest weights for component aggregation. For a prediction from the trees b = 1, ..., B' (all trees, or the OOB trees
  of a training observation), each with a node L_b (usually the leaf of the prediction) whose estimation sample holds
  observation i c_ib times, the forest weight of training observation i is

      w_i = (1 / B') sum_b c_ib / |L_b|,    |L_b| = sum_i c_ib,

  so the weights sum to one. Component-averaged estimators are ratios of weighted counts, which do not depend on the
  scale of the weights, so the weights are kept as exact integer multiples ("units") of a common unit:
  * if B' times the least common multiple M of the node sizes is at most 2^53, observation i gets sum_b c_ib M / |L_b|
    units. These are exact, and so are all weighted counts and their conversions to double; a single tree (B' = 1)
    gives unit weights, so its estimators are bit-for-bit those of its leaf;
  * otherwise a node contributes floor(2^62 / (B' |L_b|)) units per member, which perturbs the relative weights of the
    trees by at most B' |L_b| / 2^62.
  Integer counts make an empty weighted risk set exactly zero and keep every count of jumps out of a state at most the
  weighted number at risk in it, without floating-point cancellation.
*/
struct ComponentWeights {
  vector<int64_t> units;      // weight of each training observation (zero for observations without weight)
  vector<uint32_t> touched;   // the training observations with a positive weight
  int64_t total = 0;          // total weight in units
  void prepare(size_t num_obs) {
    if (units.size() != num_obs) {
      units.assign(num_obs, 0);
      touched.clear();
      total = 0;
    }
    clear();
  }
  void clear() {
    for (uint32_t observation : touched) {
      units[observation] = 0;
    }
    touched.clear();
    total = 0;
  }
};

// collects the forest weights of the estimation samples of the given nodes, one (tree, node) pair per tree
void collectComponentWeights(const vector<pair<const Tree*, size_t>>& nodes, ComponentWeights& weights);

class Forest {
public:
  // function to initialise a general Forest (later add more options such as OOB, honesty etc.)
  void initialise(shared_ptr<Data> data, unsigned int mtry, unsigned int min_node_size, double max_depth,
                  unsigned int nsplits, string splitrule, unsigned int ntrees, bool honest,
                  bool swr, double sample_rate, bool double_bootstrap, unsigned int seed,
                  unsigned int nworkers,
                  double splitrule_par = numeric_limits<double>::quiet_NaN());

  virtual ~Forest() = default;

  // functions to get forest info
  const double getAvgNumberOfTerminalNodes() const {
    return avg_num_terminal_nodes;
  }
  const double getAvgNumberOfNodes() const {
    return avg_num_nodes;
  }
  const double getAvgTreeDepth() const {
    return avg_tree_depth;
  }
  shared_ptr<Data> getData() const {
    return data;
  }
  const vector<vector<bool>>& getOOBIndices() const {
    return oob_indices;
  }
  const vector<unique_ptr<Tree>>& getTrees() const {
    return trees;
  }
  // component aggregation (survival and multi-state forests): forest-weighted estimators from leaf memberships
  bool isComponent() const {
    return component_aggregation;
  }

protected:
  // pointer to the data
  shared_ptr<Data> data;

  // the trees in the forest
  vector<unique_ptr<Tree>> trees;

  // forest information
  int seed;                                   // global seed for the forest, can be set by user

  // hyperparameters
  unsigned int mtry;              // number of variables randomly selected for each split
  unsigned int min_node_size;     // minimal number of observations in each node
  unsigned int nsplits;           // number of split values to consider after feature is chosen
  unsigned int ntrees;            // number of trees in the forest
  string splitrule;               // splitting rule
  double splitrule_par;           // optional scalar parameter used by parameterised splitting rules
  bool swr;                       // sampling with replacement (true) or not (false)
  double sample_rate;             // the subsampling rate (if double_bootstrap == true, applies to both subsets)
  bool double_bootstrap;          // use bootstrap separately (true) or not (false), only relevant when honest == true
  bool honest;                    // true if the trees in the forest are honest, otherwise false
  double max_depth;               // maximum allowed depth of a tree in the forest

  // other options (need to think about this further)
  unsigned int nworkers;
  bool save_predictions;              // if true, save predictions for each observation, allowing for much
                                      // faster error computations at the cost of increased memory usage
  bool component_aggregation = false; // aggregate leaf components (forest weights) instead of leaf estimators
  vector<vector<bool>> oob_indices;   // the oob indices for each tree

  // misc. information
  vector<size_t> num_terminal_nodes;    // number of terminal nodes in each tree
  vector<size_t> num_nodes;             // number of nodes in each tree
  vector<size_t> tree_depths;           // the depth of each tree
  double avg_num_terminal_nodes;        // average number of terminal nodes
  double avg_num_nodes;                 // average number of nodes
  double avg_tree_depth;                // the average depth of the trees

  // random number generator
  mt19937 random_number_generator;

  // function to compute all quantities of interest after the forest is grown
  void computeForestQuantities();
};

void OOBNonBoolIndices(vector<vector<size_t>>& oob_indices_non_bool, const vector<vector<bool>>& oob_indices);
#endif // FOREST_H
