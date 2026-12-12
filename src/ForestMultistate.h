#ifndef FORESTMULTISTATE_H
#define FORESTMULTISTATE_H

#include "Forest.h"
#include "TreeMultistate.h"

class MultistateForest : public Forest {
public:
  // positions are those of the training data on the time grids, shared by all trees
  MultistateForest(shared_ptr<const MultistatePositions> positions, uint8_t num_states, bool save_predictions,
                   shared_ptr<const vector<double>> fh_weights_a = nullptr,
                   shared_ptr<const vector<double>> fh_weights_b = nullptr,
                   shared_ptr<const vector<double>> supplied_initial_distribution = nullptr,
                   bool component_aggregation = false);

  // grows a multi-state forest with multi-threading
  void grow();

  // get info
  const MultistatePositions& getPositions() const {
    return *positions;
  }
  shared_ptr<const MultistateGrid> getGrid() const {
    return positions->grid;
  }
  const vector<double>& getEventTimes() const {
    return positions->grid->event_times;
  }
  size_t getNumUniqueEventTimes() const {
    return num_unique_event_times;
  }
  const vector<double>& getCensoringTimes() const {
    return positions->grid->censoring_times;
  }
  bool predictionsSaved() const {
    return save_predictions;
  }
  void computePredictionsCensoring();
  // for computing predictions after the forest is grown
  vector<vector<double>> computePredictions(bool compute_initial, bool compute_censoring);
  vector<vector<double>> computePredictions(const Data& new_data, bool compute_initial, bool compute_censoring);
  /*
    the occupation probabilities and observation-probability curves used by the errors (OOB for the training data, which
    new_data without observations stands for), passed to consume a block of observations at a time (see
    ErrorBlockConsumer). The curves are on the full censoring grid (one row of num_censoring_times values per
    observation), except for component aggregation, which gives compressed curves (one row of num_event_times + 1 values
    per observation, see MultistateScoreAccumulator)
  */
  void computeErrorPredictions(const Data& new_data, const ErrorBlockConsumer& consume);
  /*
    component aggregation: the leaf curves needed by the tree-by-tree variable importance (and diagnostics) are computed
    from the leaf memberships on request and released afterwards, which returns the forest to its compact form (both do
    nothing for estimator aggregation)
  */
  void prepareLeafEstimators(bool with_curves = true);
  void releaseLeafEstimators();
  /*
    whether some tree has observation-probability curves (see observationCurvesAvailable in JumpForests.cpp), found
    while the importance caches its values, so that a forest without stored curves need not compute them all at once
  */
  bool vimpObservationCurvesAvailable();
  // VIMP functions
  double computeVIMPPermute(size_t feature, int feature_seed, const string& error_type,
                            const vector<double>& state_weights);
  double computeVIMPRandom(size_t feature, int feature_seed, const string& error_type,
                           const vector<double>& state_weights);
  // the VIMP contribution of every tree and whether the tree can score (also used by the tests)
  void computeVIMPTreesPermute(size_t feature, int feature_seed, const string& error_type,
                               const vector<double>& state_weights, vector<double>& tree_vimp,
                               vector<unsigned char>& tree_valid);
  void computeVIMPTreesRandom(size_t feature, int feature_seed, const string& error_type,
                              const vector<double>& state_weights, vector<double>& tree_vimp,
                              vector<unsigned char>& tree_valid);
  // tests only: the unperturbed OOB score of every tree (the VIMP baseline)
  vector<double> testVIMPBaselineScores(const string& error_type, const vector<double>& state_weights) {
    prepareVIMPComputation(0, error_type, state_weights);
    return vimp_baseline_scores;
  }
  
private:
  // workspace for the component-aggregated estimators of one observation (one per thread)
  struct ComponentWorkspace {
    vector<pair<const Tree*, size_t>> nodes;           // the (OOB) trees and the leaves of the observation
    vector<pair<const Tree*, size_t>> ancestor_nodes;  // the nearest nodes with entries at time zero (fallbacks)
    ComponentWeights weights;
    ComponentWeights ancestor_weights;
    vector<int64_t> jumps;
    vector<int64_t> at_risk;
    vector<int64_t> censored;
    vector<int64_t> entered;
    vector<int64_t> current_at_risk;
    vector<WeightedCurveRecord> curve_records;
    StepCurve curve;
  };
  void prepareComponentWorkspace(ComponentWorkspace& workspace) const;
  // the weighted Nelson--Aalen estimator of the weights (num_event_times * dim values)
  void componentNelsonAalen(const ComponentWeights& weights, ComponentWorkspace& workspace, double* result) const;
  // the weighted initial distribution, with the nearest-ancestor fallback; false (and NaN) if unavailable
  bool componentInitialDistribution(ComponentWorkspace& workspace, double* result) const;
  // the weighted observation-probability curve on the censoring grid, with the nearest-ancestor fallback (NaN if none)
  void componentObservationCurve(ComponentWorkspace& workspace) const;
  // collects the weights of the ancestors of workspace.nodes with entries at time zero; false if there are none
  bool collectAncestorWeights(ComponentWorkspace& workspace) const;
  vector<vector<double>> computeComponentPredictions(const Data* new_data, bool compute_initial, bool compute_censoring);
  void computeComponentErrorPredictions(const Data& new_data, const ErrorBlockConsumer& consume);

  void clearVIMPCache();
  double aggregateTreeVIMP(const vector<double>& tree_vimp, const vector<unsigned char>& tree_valid) const;
  void prepareVIMPCache();
  void prepareVIMPBaseline(const string& error_type, const vector<double>& state_weights);
  void prepareVIMPComputation(size_t feature, const string& error_type, const vector<double>& state_weights);
  double computeVIMPForLeafAssignments(size_t tree_id, const vector<size_t>& prediction_leaf_ids, const string& error_type, 
                                       const vector<double>& state_weights, vector<double>& score);

  // quantities of interest specific to multi-state forests
  bool save_predictions;
  shared_ptr<const MultistatePositions> positions;  // the time grids and the positions of the training data on them
  size_t num_unique_event_times;                // number of unique event times
  size_t num_states;                            // number of states, kept as size_t for safe flattened dimensions
  size_t dim;                                   // number of entries in one num_states x num_states matrix
  shared_ptr<const vector<double>> fh_weights_a; // source-state-specific Fleming--Harrington a-exponents
  shared_ptr<const vector<double>> fh_weights_b; // source-state-specific Fleming--Harrington b-exponents
  shared_ptr<const vector<double>> supplied_initial_distribution; // known initial distribution used in every leaf, if supplied
  shared_ptr<const MultistateResponseData> response_data;       // component aggregation: the compact training responses

  // lazily populated, response- and tree-level quantities shared by every
  // feature-specific VIMP computation
  bool vimp_cache_ready = false;
  vector<uint8_t> vimp_observed_states;                       // observed state IDs used for scoring (length = T * n)
  vector<unsigned char> vimp_uncensored;                      // one when the final state was observed, zero when censored
  vector<size_t> vimp_first_endpoint_event_ids;               // id for the first scoring time at or after the endpoint (length = n)
  vector<size_t> vimp_entry_event_ids;                        // id for the first scoring time at or after entry (length = n)
  vector<unsigned char> vimp_tree_scorable;                   // zero for a tree without usable leaf curves (left truncation)
  vector<unsigned char> vimp_tree_curves_available;           // MultistateTree::observationCurvesAvailable of every tree
  vector<vector<size_t>> vimp_oob_indices;                    // original observation IDs
  vector<vector<size_t>> vimp_oob_leaf_ids;                   // original terminal node IDs
  vector<vector<bool>> vimp_tree_uses_feature;                // whether a feature appears in an internal split (for skipping unnecessary paths)
  vector<vector<size_t>> vimp_leaf_cache_ids;                 // terminal node ID to compact cache entry for each tree
  vector<vector<vector<double>>> vimp_leaf_occupation_probs;  // compact reached-leaf occupation curves for each tree
  vector<vector<vector<double>>> vimp_leaf_event_h;           // compact original-leaf observation probabilities H at the score times
  vector<vector<double>> vimp_oob_endpoint_ipcw;              // leave-one-tree-out IPCW at the subject endpoint (one vector for each tree)
  LeaveOneTreeOutCurves vimp_loo;                             // H of the OOB observations summed over their OOB trees
  bool vimp_baseline_ready = false;
  string vimp_baseline_error_type;
  vector<double> vimp_baseline_state_weights;
  vector<double> vimp_baseline_scores;
};

#endif // FORESTMULTISTATE_H
