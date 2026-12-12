#ifndef FORESTSURVIVAL_H
#define FORESTSURVIVAL_H

#include "Forest.h"
#include "TreeSurvival.h"

class SurvivalForest : public Forest {
public:
  SurvivalForest(vector<double> unique_event_times, vector<size_t> response_event_time_ids,
                 vector<size_t> true_event_time_ids, vector<double> censoring_times, bool save_predictions,
                 bool component_aggregation = false);
  
  // grows a survival forest with multi-threading
  void grow();
  
  // get info
  const vector<double>& getEventTimes() const {
    return unique_event_times;
  }
  const vector<size_t>& getTrueEventTimeIDs() const {
    return true_event_time_ids;
  }
  const size_t getNumUniqueEventTimes() const {
    return num_unique_event_times;
  }
  bool predictionsSaved() {
    return save_predictions;
  }
  // for computing predictions after the forest is grown
  vector<vector<double>> computePredictions(bool compute_censoring);
  vector<vector<double>> computePredictions(const Data& new_data, bool compute_censoring,
                                            const vector<double>* evaluation_times = nullptr);
  // populates terminal nodes with censoring estimators after fitting
  void computePredictionsCensoring();
  /*
    the predictions needed by the errors (see SurvivalErrorBlockConsumer) of the training data (new_data is null: the OOB
    estimates) or of new_data, a block of observations at a time
  */
  void computeErrorPredictions(const Data* new_data, bool compute_censoring, const SurvivalErrorBlockConsumer& consume);
  /*
    component aggregation: the leaf estimators needed by the tree-by-tree variable importance are computed from the leaf
    memberships on request and released afterwards (both do nothing for estimator aggregation). Without with_curves only
    the cumulative hazards are computed: the importance computes the curves tree by tree (prepareVIMPObservationCurves)
  */
  void prepareLeafEstimators(bool with_curves = true);
  void releaseLeafEstimators();
  // VIMP functions
  double computeVIMPPermute(size_t feature, int feature_seed, string error_type);
  double computeVIMPRandom(size_t feature, int feature_seed, string error_type);
  /*
    whether the Brier and Kullback-Leibler importance can be computed (see survivalScoresAvailable in JumpForests.cpp),
    found while the importance caches the values of the leaf censoring curves it uses, so that a forest without stored
    curves need not compute them all at once
  */
  bool vimpScoresAvailable();

private:
  bool save_predictions;

  // component aggregation (see the definitions)
  struct ComponentWorkspace {
    vector<pair<const Tree*, size_t>> nodes;           // the (OOB) trees and the leaves of the observation
    vector<pair<const Tree*, size_t>> ancestor_nodes;  // the nearest nodes with entries at time zero (fallbacks)
    ComponentWeights weights;
    ComponentWeights ancestor_weights;
    vector<int64_t> deaths;
    vector<int64_t> at_risk;
    vector<int64_t> removed;
    vector<int64_t> entered;
    vector<WeightedCurveRecord> curve_records;
    StepCurve curve;
  };
  shared_ptr<vector<size_t>> removal_time_ids;                    // kept for the weighted estimators
  shared_ptr<const SurvivalEntryPositions> entry_positions;       // left truncation: shared with the trees
  shared_ptr<const SurvivalEntryPositions> component_positions;   // the grid positions used by the weighted curves
  vector<size_t> event_censoring_ids;                             // censoring-grid position of each event time (or the grid size)
  void prepareComponentWorkspace(ComponentWorkspace& workspace) const;
  void componentChf(const ComponentWeights& weights, ComponentWorkspace& workspace, double* result) const;
  bool collectAncestorWeights(ComponentWorkspace& workspace) const;
  void componentCensoringCurve(ComponentWorkspace& workspace) const;
  void prepareComponentWorkers(size_t num_obs, vector<ComponentWorkspace>& workspaces,
                               vector<vector<size_t>>& leaf_workspaces) const;
  void componentRows(const Data* new_data, size_t begin, size_t end, const double* before_times,
                     vector<ComponentWorkspace>& workspaces, vector<vector<size_t>>& leaf_workspaces,
                     double* predictions, double* oob_predictions, double* censoring, double* censoring_before) const;
  vector<vector<double>> computeComponentPredictions(const Data* new_data, bool compute_censoring,
                                                     const vector<double>* evaluation_times);
  // estimator aggregation: the averaged estimates of observations begin, ..., end - 1 (see the definition)
  void averageRows(const Data* new_data, size_t begin, size_t end, const double* before_times, double* predictions,
                   double* oob_predictions, double* censoring, double* censoring_before) const;
  void clearVIMPCache();

  // quantities of interest specific to survival forests
  const vector<double> unique_event_times;      // vector of ordered, possibly thinned response times
  const vector<size_t> response_event_time_ids; // the indices of unique_event_times corresponding to the response times
  const vector<size_t> true_event_time_ids;     // the indices of unique_event_times for uncensored times
  const vector<double> censoring_times;         // full response-time grid used for the censoring distribution
  size_t num_unique_event_times;                // number of unique event times
  // quantities reused when computing VIMP for several features
  vector<vector<size_t>> vimp_oob_indices;
  vector<vector<size_t>> vimp_leaf_ids;
  vector<vector<bool>> vimp_tree_uses_feature;
  vector<double> vimp_tree_concordance;
  vector<double> vimp_tree_brier;
  vector<double> vimp_tree_kl;
  vector<double> vimp_event_times;
  vector<size_t> vimp_censoring_time_ids;
  LeaveOneTreeOutCurves vimp_loo;               // H of the OOB observations summed over their OOB trees (probability scores)
  /*
    the values of the leaf censoring curves used by the probability scores (see prepareVIMPObservationCurves), per tree:
    the cache id of the original leaf of every OOB observation, H at the score times vimp_event_times of those leaves,
    and H(T-) of every OOB observation in its original leaf
  */
  vector<vector<size_t>> vimp_leaf_cache_rows;
  vector<vector<vector<double>>> vimp_leaf_h;
  vector<vector<double>> vimp_endpoint_h;
  vector<unsigned char> vimp_tree_curves_available; // SurvivalTree::censoringCurvesAvailable of every tree
  bool vimp_curves_ready = false;
  void prepareVIMPStructure();
  void prepareVIMPObservationCurves();
  const vector<double>& prepareVIMPBaseline(string error_type);
};

#endif // FORESTSURVIVAL_H
