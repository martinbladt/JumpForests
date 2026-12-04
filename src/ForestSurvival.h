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
    component aggregation: the leaf curves needed by the tree-by-tree variable importance are computed from the leaf
    memberships on request and released afterwards (both do nothing for estimator aggregation)
  */
  void prepareLeafEstimators();
  void releaseLeafEstimators();
  // VIMP functions
  double computeVIMPPermute(size_t feature, int feature_seed, string error_type);
  double computeVIMPRandom(size_t feature, int feature_seed, string error_type);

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
  vector<vector<double>> computeComponentPredictions(const Data* new_data, bool compute_censoring,
                                                     const vector<double>* evaluation_times);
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
  void prepareVIMPStructure();
  const vector<double>& prepareVIMPBaseline(string error_type);
};

#endif // FORESTSURVIVAL_H
