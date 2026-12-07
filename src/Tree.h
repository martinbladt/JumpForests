// some of these include statements should probably be moved later
#ifndef TREE_H
#define TREE_H

#include "Data.h"
#include <memory>
#include <optional>
#include <limits>

using namespace std;

class Tree {
public:
  // function to initialise a general Tree (later many more options should be added such as honesty, max_depth etc.)
  void initialise(shared_ptr<Data> data, unsigned int mtry, unsigned int min_node_size, double max_depth,
                  unsigned int nsplits, string splitrule, bool honest, unsigned int seed,
                  double splitrule_par = numeric_limits<double>::quiet_NaN());
  void setRNG(mt19937 rng);

  virtual ~Tree() = default;

  // grows the tree
  void grow();

  // returns the ID of the leaf containing x
  size_t predictionLeafID(const vector<double>& x);
  // returns the leaf for a training observation without materialising its feature row
  size_t predictionLeafID(size_t observation);
  // returns the leaf for an observation in another dataset without materialising its feature row
  size_t predictionLeafID(const Data& prediction_data, size_t observation);
  // as above, but substitutes one feature value (used by permutation VIMP)
  size_t predictionLeafIDPermuted(size_t observation, size_t feature, double value);
  // as above, but routes a training observation without materialising its feature row
  size_t predictionLeafIDVIMP(size_t observation, size_t feature, mt19937& rng);

  // returns the size of the node containing x
  size_t nodeSize(const vector<double>& x) {
    return node_sizes[predictionLeafID(x)];
  }

  // functions to get tree info
  const vector<size_t>& getLeftDaughters() const {
    return left_daughters;
  }

  const vector<size_t>& getFeatureIDs() const {
    return feature_IDs;
  }

  const vector<vector<double>> getThresholds() const {
    return thresholds;
  }

  const vector<size_t> getDepths() const {
    return depths;
  }

  size_t getNumberOfTerminalNodes() const {
    return num_terminal_nodes;
  }

  size_t getNumberOfNodes() const {
    return num_nodes;
  }

  size_t getTreeDepth() const {
    return tree_depth;
  }

  const vector<size_t>& getPredictionNodeIDs() const {
    return prediction_node_IDs;
  }

  shared_ptr<Data> getData() const {
    return data;
  }

  /*
    Leaf memberships, kept by the trees of a forest with component aggregation instead of leaf curves. The estimation
    sample of the tree (with bootstrap multiplicities; the holdout sample of an honest tree) is stored in depth-first
    leaf order, so the estimation sample of every node, internal or terminal, is the contiguous range
    [memberBegin(node), memberEnd(node)) of getMembers(). zeroEntryNode(node) is the node itself if its estimation
    sample contains an entry at time zero, and otherwise its nearest ancestor with such an entry (noNode() if none).
  */
  static constexpr uint32_t noNode() {
    return numeric_limits<uint32_t>::max();
  }
  bool storesMembers() const {
    return store_members;
  }
  const vector<uint32_t>& getMembers() const {
    return members;
  }
  size_t memberBegin(size_t node) const {
    return member_begin[node];
  }
  size_t memberEnd(size_t node) const {
    return member_end[node];
  }
  uint32_t zeroEntryNode(size_t node) const {
    return zero_entry_nodes[node];
  }
  // forest predictions route every row, so a forest tree need not keep one leaf ID per training observation
  void releasePredictionNodeIDs() {
    vector<size_t>().swap(prediction_node_IDs);
  }

protected:
  // leaf memberships (see above); leaf_member_lists holds the estimation sample of each leaf while growing
  bool store_members = false;
  vector<vector<uint32_t>> leaf_member_lists;
  vector<uint32_t> members;
  vector<uint32_t> member_begin;
  vector<uint32_t> member_end;
  vector<uint32_t> zero_entry_nodes;

  // records the estimation sample of a new leaf (with multiplicities)
  void recordLeafMembers(size_t node_index, const vector<size_t>& estimation_obs);

  /*
    lays out the recorded leaf samples in depth-first order and finds the nearest nodes with entries at time zero, after
    growing. is_zero_entry(i) tells whether training observation i enters at time zero
  */
  template <typename ZeroEntry>
  void finaliseMembers(ZeroEntry is_zero_entry) {
    member_begin.assign(num_nodes, 0);
    member_end.assign(num_nodes, 0);
    size_t total = 0;
    for (const vector<uint32_t>& leaf : leaf_member_lists) {
      total += leaf.size();
    }
    members.clear();
    members.reserve(total);

    // the daughters of an internal node are left_daughters[node] and left_daughters[node] + 1, and the left subtree
    // precedes the right one, so the range of an internal node joins those of its daughters
    vector<pair<size_t, bool>> stack;
    stack.emplace_back(0, false);
    while (!stack.empty()) {
      const pair<size_t, bool> item = stack.back();
      stack.pop_back();
      const size_t node = item.first;
      const size_t left = left_daughters[node];
      if (left == 0) {
        member_begin[node] = static_cast<uint32_t>(members.size());
        if (node < leaf_member_lists.size()) {
          members.insert(members.end(), leaf_member_lists[node].begin(), leaf_member_lists[node].end());
        }
        member_end[node] = static_cast<uint32_t>(members.size());
      } else if (!item.second) {
        stack.emplace_back(node, true);
        stack.emplace_back(left + 1, false);
        stack.emplace_back(left, false);
      } else {
        member_begin[node] = member_begin[left];
        member_end[node] = member_end[left + 1];
      }
    }
    vector<vector<uint32_t>>().swap(leaf_member_lists);

    // daughters have larger IDs than their parents, so one backward pass counts and one forward pass assigns
    vector<unsigned char> has_zero_entry(num_nodes, 0);
    for (size_t node = num_nodes; node-- > 0;) {
      const size_t left = left_daughters[node];
      if (left == 0) {
        for (size_t k = member_begin[node]; k < member_end[node]; ++k) {
          if (is_zero_entry(members[k])) {
            has_zero_entry[node] = 1;
            break;
          }
        }
      } else {
        has_zero_entry[node] = has_zero_entry[left] || has_zero_entry[left + 1];
      }
    }
    zero_entry_nodes.assign(num_nodes, noNode());
    for (size_t node = 0; node < num_nodes; ++node) {
      const uint32_t inherited = node == 0 ? noNode() : zero_entry_nodes[node];
      zero_entry_nodes[node] = has_zero_entry[node] ? static_cast<uint32_t>(node) : inherited;
      const size_t left = left_daughters[node];
      if (left != 0) {
        zero_entry_nodes[left] = zero_entry_nodes[node];
        zero_entry_nodes[left + 1] = zero_entry_nodes[node];
      }
    }
  }

  // pointer to the data
  shared_ptr<Data> data;

  // node information
  vector<size_t> left_daughters;      // vector of the ID of the left daughter for each node
  vector<size_t> feature_IDs;         // ID of the feature in each node
  vector<vector<double>> thresholds;  // the threshold for each node
  vector<size_t> depths;              // the depth of each node

  // hyperparameters
  unsigned int mtry;              // number of variables randomly selected for each split
  unsigned int min_node_size;     // minimal number of observations in each node
  unsigned int nsplits;           // number of split values to consider after feature is chosen
  string splitrule;               // splitting rule
  double splitrule_par;           // optional scalar parameter used by parameterised splitting rules
  bool honest;                    // true if the trees in the forest are honest, otherwise false
  double max_depth;               // maximum allowed depth of a tree
  
  // misc. information
  size_t num_terminal_nodes;      // number of terminal nodes in the tree
  size_t num_nodes;               // number of nodes in the tree
  size_t tree_depth;              // depth of the tree
  vector<size_t> node_sizes;      // sizes of the nodes in the tree

  // information for growing trees
  vector<vector<size_t>> node_obs;          // vector of indices of the data currently being split on
  vector<vector<size_t>> holdout_node_obs;  // vector of indices of holdout data in the nodes (only used for honest trees)
  vector<size_t> prediction_node_IDs;       // vector of indices indicating which node, each observation belongs to (for fast prediction)

  // random number generator
  mt19937 random_number_generator;

  // for sampling split points in continuous splits
  size_t sampleSplitPoints(vector<double>& split_points, const vector<size_t>& indices, size_t feature);
  bool generateCategoricalPartitions(const vector<double>& feature_values,
                                     unordered_set<uint64_t>& partition_masks,
                                     bool has_missing_values = false);

  /*
    The node-size rule. Without honesty, both daughters of a split must keep at least min_node_size observations of the
    splitting sample. An honest leaf estimates from its holdout sample, so there the bound applies to the holdout
    daughters (counted with bootstrap multiplicities), while the splitting daughters only have to be nonempty
  */
  bool admissibleSplit(size_t num_left, size_t num_right, size_t num_holdout_left, size_t num_holdout_right) const;
  // true if no split of the node can satisfy the node-size rule
  bool tooSmallToSplit(size_t node_index) const;
  // numbers of holdout observations in the node to the right of each sorted split point (empty unless honest)
  vector<size_t> holdoutRightCounts(size_t node_index, size_t feature, const vector<double>& split_points) const;
  /*
    numbers of holdout observations in the node with each of the sorted category values of the splitting sample (empty
    unless honest). Missing and unseen values, which are always sent right, are not counted
  */
  vector<size_t> holdoutCategoryCounts(size_t node_index, size_t feature, const vector<double>& feature_values) const;
  // number of holdout observations sent left by a categorical partition, from the counts above
  static size_t holdoutLeftCount(const vector<size_t>& category_counts, uint64_t mask);

  // protected functions to grow trees
  virtual bool createSplit(size_t node_index) = 0;

  // frees memory after fitting is complete
  virtual void cleanUpTree() = 0;
};

// general helper functions used for growing trees
//--------------------------------------------------------------------------------------

// find all unique values of a vector of size_t
vector<double> uniqueValues(vector<double> input);

#endif // TREE_H
