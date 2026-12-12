#ifndef TREE_SURVIVAL_H
#define TREE_SURVIVAL_H

#include "Tree.h"
#include <functional>

/*
  The positions of left-truncated survival data on the time grids, computed once and shared by the trees of a forest
  (nothing is needed without left truncation). An observation with entry time L and endpoint X is at risk on (L, X]:
  * entry_event_ids: the event-grid position at which it joins the risk set, the first grid time after L (zero for an
    entry at time zero), but at most the position of its own death (which only matters on thinned grids);
  * censoring_entry_ids, censoring_endpoint_ids: the corresponding positions of its entry (zero for an entry at time
    zero) and endpoint on the censoring grid, and censoring_states: whether its endpoint is censored (positive) or a
    death (zero), for the observation-probability curves (see observationProbabilityCurve in helper.h)
*/
struct SurvivalEntryPositions {
  SurvivalEntryPositions(const Data& data, const vector<double>& unique_event_times,
                         const vector<size_t>& response_event_time_ids, const vector<double>& censoring_times);
  vector<size_t> entry_event_ids;
  vector<size_t> censoring_entry_ids;
  vector<size_t> censoring_endpoint_ids;
  vector<uint8_t> censoring_states;
};

/*
  the censoring grid of survival data: the unique observed times, and for left-truncated data also zero and the entry
  times, at which the probability of being under observation changes
*/
vector<double> survivalCensoringTimes(const Data& data);

// the entry times of left-truncated survival data, and an empty vector without left truncation
vector<double> survivalEntryTimes(const Data& data);

/*
  The survival errors are computed a block of observations at a time: computeErrorPredictions of a tree or forest passes
  the predictions of observations begin, ..., end - 1 to a SurvivalErrorBlockConsumer, block after block in order of the
  observations, which scores them (see SurvivalScoreAccumulator). For each observation, row after row, a block holds the
  cumulative hazards at the event times (the uncensored times of the fitted grid), and if censoring curves are requested
  (otherwise censoring and censoring_before are null) its censoring curve at the same times and the left limit of the
  curve at its own time. With left truncation, the censoring curve is the estimated probability of being under
  observation. The memory of the errors therefore does not grow with the number of observations.
*/
using SurvivalErrorBlockConsumer = std::function<void(size_t begin, size_t end, const double* chf,
                                                      const double* censoring, const double* censoring_before)>;

/*
  Scores the survival predictions of observations 0, 1, ..., num_obs - 1, added in this order, for the C-index and, if
  compute_scores, the Brier and Kullback-Leibler scores at the event times. times, ind and entry_times (empty without
  left truncation) are those of the scored observations and must outlive the accumulator. An observation i with time
  X_i and status d_i gets the inverse probability of censoring weight 1 / (n G_i(X_i-)) at the event times t >= X_i if
  d_i = 1 and 1 / (n G_i(t)) at the event times t < X_i, where G_i is its censoring curve, and no weight at other times,
  before its entry time or where its curve is not positive (or unavailable). The predicted survival curve is the
  product-integral of its cumulative hazard. The scores add the observations in order, so they do not depend on the
  blocks.
*/
class SurvivalScoreAccumulator {
public:
  SurvivalScoreAccumulator(const vector<double>& event_times, const vector<double>& times, const vector<double>& ind,
                           const vector<double>& entry_times, bool compute_scores);
  // adds observation i (the next one), with num_event_times values in chf and, if scores are computed, in censoring
  void add(size_t i, const double* chf, const double* censoring, double censoring_before);
  size_t numberScored() const {
    return next_observation;
  }
  bool scoresComputed() const {
    return compute_scores;
  }
  // the sums of the cumulative hazards of the observations, which the C-index compares
  const vector<double>& outcomes() const {
    return outcome_values;
  }
  // 1 - Harrell's C-index (see computeConcordanceIndex); needs all observations
  double concordanceError() const;
  const vector<double>& brier() const {
    return brier_scores;
  }
  const vector<double>& kl() const {
    return kl_scores;
  }
private:
  const vector<double>& event_times;
  const vector<double>& times;
  const vector<double>& ind;
  const vector<double>& entry_times;
  const bool compute_scores;
  const size_t num_obs;
  size_t next_observation = 0;
  vector<double> outcome_values;
  vector<double> brier_scores;
  vector<double> kl_scores;
  vector<double> weights;                 // workspaces for one observation
  vector<double> survival;
};

class SurvivalTree : public Tree {
public:
  // entry_positions are only supplied by forests (a standalone tree computes them for left-truncated data itself)
  SurvivalTree(shared_ptr<vector<double>> unique_event_times, shared_ptr<vector<size_t>> response_event_time_ids,
               shared_ptr<vector<size_t>> true_event_time_ids, vector<size_t> subset_indices, bool save_predictions,
               vector<size_t> estimation_indices = {}, shared_ptr<vector<double>> censoring_times = nullptr,
               shared_ptr<vector<size_t>> removal_time_ids = nullptr,
               shared_ptr<const SurvivalEntryPositions> entry_positions = nullptr,
               bool store_members = false);

  const vector<double>& getEventTimes() const {
    return *unique_event_times;
  }
  const vector<size_t>& getTrueEventTimeIDs() const {
    return *true_event_time_ids;
  }
  const vector<vector<double>>& getCHF() const {
    return chf;
  }
  const vector<vector<double>>& getKMCensoring() const {
    return KM_censoring;
  }
  const vector<vector<double>>& getKMCensoringFull() const {
    return KM_censoring_full;
  }
  const vector<double>& getCHFOutcomes() const {
    return chf_outcomes;
  }
  const vector<vector<double>>& getSurvivalProbabilities() const {
    return survival_probabilities;
  }
  const vector<double>& getCensoringTimes() const {
    return *censoring_times;
  }
  /*
    whether the leaves have censoring curves. Without left truncation they always have; with left truncation, they all
    have one, or none of them has (a tree whose estimation sample has no entry at time zero)
  */
  bool censoringCurvesAvailable() const;

  vector<double> computePredictions(const Data& new_data);
  pair<vector<double>, vector<double>> computePredictionsCensoring(const Data& new_data);
  /*
    the predictions needed by the errors (see SurvivalErrorBlockConsumer) of the training data (new_data is null), from
    the leaf of every training observation saved while growing, or of new_data. The censoring curves are those of the
    leaves on the censoring grid, at the event times and just before the observed times, so they must have been
    computed (see computeCensoringKMLazy) if compute_censoring
  */
  void computeErrorPredictions(const Data* new_data, bool compute_censoring, const SurvivalErrorBlockConsumer& consume);
  void computeCensoringKMExternal(const vector<size_t>& indices, size_t node_index);
  void computeCensoringKMLazy();
  // the leaf curves of an estimator-aggregation tree from its retained estimation sample, which is kept
  void computeCensoringCurves();
  void prepareSurvivalProbabilities();
  /*
    component aggregation: a forest tree keeps its leaf memberships (see Tree) instead of leaf curves. The leaf
    cumulative hazards and censoring curves, which the tree-by-tree variable importance needs, are computed from the
    memberships on request; they equal those an estimator-aggregation tree computes while growing
  */
  void computeLeafEstimatorsLazy();
  // component aggregation: the two halves of computeLeafEstimatorsLazy, the leaf cumulative hazards and the curves
  void computeLeafHazardsLazy();
  void computeLeafCurvesLazy();
  // frees the leaf curves computed by computeLeafEstimatorsLazy (component aggregation only)
  void releaseLeafEstimators();
  /*
    the leaf censoring curves for the tree-by-tree variable importance, which needs them only while it caches the
    values it uses. A tree which does not hold them (save_predictions = FALSE or component aggregation) computes them
    from its estimation sample without releasing that sample, and returns true: the caller frees them with
    releaseObservationCurves, so that a forest holds the curves of only one tree per thread at a time. A tree holding
    them (computed while growing or by computeCensoringKMLazy) returns false and keeps them
  */
  bool ensureObservationCurves();
  void releaseObservationCurves();
private:
  // quantities of interest to survival trees
  shared_ptr<vector<double>> unique_event_times;
  size_t num_unique_event_times;                  // number of unique event times
  shared_ptr<vector<size_t>> response_event_time_ids;
  shared_ptr<vector<size_t>> true_event_time_ids;
  shared_ptr<vector<double>> censoring_times;
  size_t num_censoring_times;
  bool save_predictions;                    // should predictions (including KM estimators for censoring) be saved during fitting?
  vector<vector<double>> chf;               // the cumulative hazard at the unique_event_times
  vector<double> chf_outcomes;              // sums of the cumulative hazards used in concordance calculations
  vector<vector<double>> survival_probabilities; // survival probabilities computed lazily for VIMP
  vector<vector<double>> KM_censoring;      // the Kaplan-Meier estimate at the unique_event_times for the censoring distribution
  vector<vector<double>> KM_censoring_full; // the Kaplan-Meier estimate at the censoring_times for the censoring distribution
  vector<size_t> censoring_indices;         // estimation sample retained when censoring estimators are computed lazily
  bool censoring_km_ready = false;          // the leaf censoring curves exist (computed while growing or lazily)
  bool leaf_estimators_ready = false;       // component aggregation: the leaf cumulative hazards exist
  /*
    left truncation only: the positions of the data on the grids (shared by a forest), needed while growing and until
    the leaf curves exist, and the observation-probability curves of the nearest ancestors with entries at time zero
    for nodes whose estimation samples have none
  */
  shared_ptr<const SurvivalEntryPositions> entry_positions;
  vector<shared_ptr<const vector<double>>> inherited_observation_curves;
  bool delayed_entry = false;               // true for left-truncated data
  bool survival_data_prepared = false;

  // temporary quantities used in growing survival trees
  vector<size_t> num_deaths;                    // the number of deaths at each event time in current node
  vector<size_t> num_at_risk;                   // the number at risk at each event time in a parent (current node)
  vector<size_t> num_removed;                   // removals from the risk set in the current node
  vector<size_t> num_obs_right;                 // number of observations in the right node for each split point
  vector<size_t> num_removed_right;             // removals from the risk set in the right node
  vector<size_t> num_deaths_right;              // deaths in the right node
  vector<size_t> num_at_risk_right;             // number at risk in the right node
  vector<size_t> num_entered;                   // entries into the risk set in the current node (left truncation only)
  vector<size_t> num_entered_right;             // entries into the risk set in the right node (left truncation only)
  size_t num_entries = 0;                       // observations entering the risk set in the current node (ditto)
  vector<size_t> feature_indices;               // feature indices sampled at each node
  shared_ptr<vector<size_t>> removal_time_ids;  // the ID for the first event time where each observation is no longer at risk

  enum class SurvivalSplitRule : uint8_t {
    LogRank,
    Conserve,
    ApproxLogRank
  };
  SurvivalSplitRule splitrule_id = SurvivalSplitRule::LogRank;

  // growing survival trees
  void reserveTreeMemory(size_t num_obs);
  void prepareSurvivalData();
  void computeSurvivalQuantities(const vector<size_t>& indices, vector<size_t>& deaths, vector<size_t>& at_risk);  // computes the number at risk and the number of deaths at the unique_event_times
  void makeLeaf(size_t node_index);                               // helper function for making a node a leaf
  bool createSplit(size_t node_index) override;                   // returns true if leaf, computes best split
  void computeChf(size_t node_index);                             // computes the cumulative hazard in a terminal node
  void leafChf(vector<double>& chf, double& chf_outcome) const;   // the cumulative hazard of the current death and at-risk counts
  void computeCensoringKM(size_t node_index);                     // computes the KM estimator for the censoring distribution in a terminal node
  // the leaf censoring curve of the estimation sample indices: the Kaplan-Meier estimator of the censoring distribution,
  // or with left truncation the observation-probability curve (with the nearest-ancestor fallback)
  vector<double> censoringCurve(const vector<size_t>& indices, size_t node_index) const;
  bool hasZeroEntry(const vector<size_t>& indices) const;        // whether some of the observations enter at time zero
  void computeSurvivalQuantitiesDaughter(size_t node_index, size_t feature, const vector<double>& split_points, size_t nsplits_final);
  // daughter_entries is the number of daughter observations entering the risk set (only used by conserve with left truncation)
  double computeSplitValue(const vector<size_t>& deaths_daughter, const vector<size_t>& at_risk_daughter, size_t split_id = 0,
                           size_t daughter_entries = 0);
  void bestSplitContinuous(size_t node_index, size_t feature, double& best_split_val, size_t& best_feature, vector<double>& best_threshold);
  void bestSplitCategorical(size_t node_index, size_t feature, double& best_split_val, size_t& best_feature, 
                           vector<double>& best_threshold); // computes the best split for a chosen categorical feature

  // splitting rules
  double logRank(const vector<size_t>& num_deaths, const vector<size_t>& num_at_risk, 
                 const vector<size_t>& num_deaths_daughter, const vector<size_t>& num_at_risk_daughter, size_t split_id = 0);
  double conserve(const vector<size_t>& num_deaths, const vector<size_t>& num_at_risk, 
                  const vector<size_t>& num_deaths_daughter, const vector<size_t>& num_at_risk_daughter, size_t split_id = 0,
                  size_t daughter_entries = 0);
  double approxLogRank(const vector<size_t>& num_deaths, const vector<size_t>& num_at_risk, 
                       const vector<size_t>& num_deaths_daughter, const vector<size_t>& num_at_risk_daughter, size_t split_id = 0);

  // frees memory from temporary quantities used in growing the tree
  void cleanUpTree() override {
    vector<vector<size_t>>().swap(node_obs);
    vector<vector<size_t>>().swap(holdout_node_obs);
    vector<size_t>().swap(num_deaths);
    vector<size_t>().swap(num_at_risk);
    vector<size_t>().swap(num_removed);
    vector<size_t>().swap(num_obs_right);
    vector<size_t>().swap(num_removed_right);
    vector<size_t>().swap(num_deaths_right);
    vector<size_t>().swap(num_at_risk_right);
    vector<size_t>().swap(num_entered);
    vector<size_t>().swap(num_entered_right);
    vector<size_t>().swap(feature_indices);
    if (store_members) {
      // lay out the leaf memberships; the grids and positions (shared with the forest) are kept for the leaf curves
      const Data* training_data = data.get();
      finaliseMembers([training_data](uint32_t observation) {
        return training_data->getSurvivalEntryTime(observation) == 0;
      });
    } else {
      removal_time_ids.reset();
    }
    // the positions and fallback curves are kept until the leaf curves exist (see computeCensoringKMLazy)
    if (save_predictions) {
      censoring_km_ready = true;
      entry_positions.reset();
      vector<shared_ptr<const vector<double>>>().swap(inherited_observation_curves);
    }
    left_daughters.shrink_to_fit();
    feature_IDs.shrink_to_fit();
    thresholds.shrink_to_fit();
    depths.shrink_to_fit();
    node_sizes.shrink_to_fit();
    chf.shrink_to_fit();
    chf_outcomes.shrink_to_fit();
    KM_censoring.shrink_to_fit();
    KM_censoring_full.shrink_to_fit();
  }
};

vector<size_t> computeRemovalTimeIDs(const Data& data, const vector<double>& unique_event_times,
                                     const vector<size_t>& response_event_time_ids);
vector<size_t> computeResponseEventTimeIDs(const vector<double>& unique_event_times, const vector<double>& times);
vector<size_t> computeTrueEventTimeIDs(const vector<double>& unique_event_times, const vector<size_t>& response_event_time_ids, const vector<double>& ind);
double probabilityForLogScore(double probability);
pair<double, double> computeIntegratedScore(const vector<double>& score, const vector<double>& unique_event_times, bool multi_state = false);
vector<double> KaplanMeier(const vector<double>& na, size_t num_estimators = 1);
NumericMatrix KaplanMeier(const NumericMatrix& na);
/*
  Harrell's C-index. For left-truncated data (entry_times non-empty), a pair is only comparable if the observation with
  the longer time was under observation at the shorter event time, i.e. entered before it
*/
double computeConcordanceIndex(const vector<double>& outcomes, const vector<double>& times, const vector<double>& ind,
                               const vector<double>& entry_times = {});
vector<double> computeCensoringKMFromEndpoints(const double* times, const double* ind, const vector<double>& censoring_times, const vector<size_t>& indices);
vector<double> selectCensoringAtTimes(const vector<double>& KM_cens, const vector<double>& censoring_times, const vector<double>& output_times, size_t num_obs);

#endif // TREE_SURVIVAL_H
