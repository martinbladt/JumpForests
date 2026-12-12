#ifndef TREE_MULTISTATE_H
#define TREE_MULTISTATE_H

#include "Tree.h"
#include <functional>

/*
  The errors of multi-state predictions are computed a block of observations at a time: computeErrorPredictions of a tree
  or forest passes the occupation probabilities and observation-probability curves of observations begin, ..., end - 1
  to an ErrorBlockConsumer, block after block in order of the observations, which scores them (see
  MultistateScoreAccumulator). The block holds num_event_times * num_states occupation probabilities and one curve per
  observation, row after row, so the memory of the errors does not grow with the number of observations.
*/
using ErrorBlockConsumer = std::function<void(size_t begin, size_t end, const double* occupation, const double* curves)>;
// the number of observations in a block: errorBlockRows (helper.h)

/*
  The time grids of a multi-state model, derived once from the training data. A fitted tree or forest keeps them, and the
  trees of a forest share one immutable instance:
  * event_times: zero and the unique transition times, thinned to num_event_times times if this is positive;
  * censoring_times: the grid of the observation-probability curves, which contains the event times and every endpoint and
    entry time of the training data. The curves only change at these times, so they are exactly represented on this grid;
  * event_censoring_time_ids: for each event time, the last censoring-grid position at or before it (or the size of the
    censoring grid if there is none).
*/
struct MultistateGrid {
  MultistateGrid(const Data& data, size_t num_event_times);
  vector<double> event_times;
  vector<double> censoring_times;
  vector<size_t> event_censoring_time_ids;
};

/*
  The positions of the response paths of a data set (the training data or new data) on the grids of a fitted model:
  * response_event_time_ids: the event-grid position of every entry of the padded response paths (see
    computeResponseEventTimeIDsMultistate);
  * censoring_endpoint_ids: for each observation, the first censoring-grid position at or after its endpoint;
  * censoring_entry_ids: for each observation, the censoring-grid position at which it joins the risk set of the
    observation-probability curve, which is zero for an entry at time zero and otherwise the first grid time after its
    entry time (a left-truncated observation is at risk of being censored on (L, R]).
  The training positions are computed once and shared by a forest and all its trees.
*/
struct MultistatePositions {
  MultistatePositions(const Data& data, shared_ptr<const MultistateGrid> grid);
  // the censoring-grid position of H(T-) for an observation with endpoint T: the last grid time before T, or the first
  // grid time if T equals it (an absorption at time zero, H(0-) := H(0)); the size of the censoring grid if there is none
  size_t endpointLeftLimitID(size_t observation, double endpoint) const;

  shared_ptr<const MultistateGrid> grid;
  vector<size_t> response_event_time_ids;
  vector<size_t> censoring_endpoint_ids;
  vector<size_t> censoring_entry_ids;
};

/*
  the compact response representation below depends only on the data and the training positions. It is only needed while
  growing: a single tree owns one instance, while every tree in a forest can safely share the same immutable instance
  during parallel growing.
*/
struct MultistateValidJumpInfo {
  size_t from_state;
  size_t to_state;
  size_t matrix_index;
};

struct MultistateResponseData {
  vector<uint8_t> initial_state_ids;                    // zero-indexed state at entry for every observation
  vector<size_t> transition_offsets;                    // offsets into transition_ids, with one final end position
  vector<size_t> transition_ids;                        // flattened event-time and transition-matrix indices
  vector<size_t> censoring_risk_ids;                    // flattened event-time and state index, or the risk-array size
  /*
    flattened entry-time and state index, or the risk-array size if the trajectory enters after the final event time.
    An index below num_states means entry at time zero, which places the observation in the time-zero row of the at-risk
    array. That row therefore holds exactly the observations used by the initial-distribution estimator.
  */
  vector<size_t> entry_risk_ids;
  bool has_delayed_entry = false;                       // true if some trajectory enters after time zero
  vector<double> zero_entry_distribution;               // state distribution among all entries at time zero (empty if none)
  vector<MultistateValidJumpInfo> valid_jumps;          // valid transitions with zero-indexed and flattened indices
  vector<size_t> feature_indices;                       // the feature IDs sampled repeatedly while growing
};

// where the initial distribution of a node comes from (saved for every node; internal nodes use InternalNode)
enum class InitialDistributionSource : uint8_t {
  InternalNode = 0,     // the node is not a leaf
  Estimated = 1,        // estimated from the leaf's own observations entering at time zero
  Ancestor = 2,         // the leaf has no entries at time zero and uses the nearest ancestor with such entries
  Supplied = 3,         // a known initial distribution supplied by the user
  Unavailable = 4       // neither the leaf nor any ancestor has entries at time zero
};

shared_ptr<const MultistateResponseData> prepareMultistateResponseData(
  const Data& data, const MultistatePositions& positions, size_t num_states);

class MultistateTree : public Tree {
public:
  // positions are those of the training data (shared by a forest), and response_data is only supplied by forests
  MultistateTree(shared_ptr<const MultistatePositions> positions, vector<size_t> subset_indices, uint8_t num_states,
            bool save_predictions, vector<size_t> estimation_indices = {},
            shared_ptr<const MultistateResponseData> response_data = nullptr,
            shared_ptr<const vector<double>> fh_weights_a = nullptr,
            shared_ptr<const vector<double>> fh_weights_b = nullptr,
            shared_ptr<const vector<double>> supplied_initial_distribution = nullptr,
            bool store_members = false);

  shared_ptr<const MultistateGrid> getGrid() const {
    return grid;
  }
  const vector<double>& getEventTimes() const {
    return grid->event_times;
  }
  const size_t getNumberOfUniqueEventTimes() const {
    return num_unique_event_times;
  }
  const vector<vector<double>>& getNA() const {
    return na;
  }
  const vector<vector<double>>& getKMCensoring() const {
    return KM_censoring;
  }
  const vector<vector<double>>& getKMCensoringFull() const {
    return KM_censoring_full;
  }
  const vector<double>& getCensoringTimes() const {
    return grid->censoring_times;
  }
  const vector<vector<double>>& getInitDist() const {
    return init_dist;
  }
  // one entry per node, see InitialDistributionSource
  const vector<uint8_t>& getInitSources() const {
    return init_sources;
  }

  /*
    the occupation probabilities and observation-probability curves (on the full censoring grid) used by the errors,
    passed to consume a block of observations at a time (see ErrorBlockConsumer)
  */
  void computeErrorPredictions(const Data& new_data, const ErrorBlockConsumer& consume);

  // when the censoring Kaplan-Meier estimators have to be populated after fitting
  void resizeKM() {
    KM_censoring_full.assign(num_nodes, vector<double>());
    if (!forest_tree) {
      KM_censoring.assign(num_nodes, vector<double>());
    }
  }
  void computeCensoringKMExternal(const vector<size_t>& indices, size_t node_index);
  void computeCensoringKMLazy();
  // the leaf curves of an estimator-aggregation tree from its retained estimation sample, which is kept
  void computeCensoringCurves();
  // the observation-probability curve of an estimation sample on the censoring grid (see the definition)
  vector<double> observationProbabilityCurve(const vector<size_t>& indices, bool& has_zero_entries) const;
  /*
    component aggregation: a forest tree keeps its leaf memberships (see Tree) instead of leaf curves. The leaf
    Nelson--Aalen estimators and observation-probability curves, which the tree-by-tree variable importance needs, are
    computed from the memberships on request; they equal those an estimator-aggregation tree computes while growing
  */
  void computeLeafEstimatorsLazy();
  // component aggregation: the two halves of computeLeafEstimatorsLazy, the leaf Nelson--Aalen estimators and the curves
  void computeLeafHazardsLazy();
  void computeLeafCurvesLazy();
  // frees the leaf curves computed by computeLeafEstimatorsLazy (component aggregation only)
  void releaseLeafEstimators();
  /*
    the leaf observation-probability curves for the tree-by-tree variable importance, which needs them only while it
    caches the values it uses. A tree which does not hold them (save_predictions = FALSE or component aggregation)
    computes them from its estimation sample without releasing that sample, and returns true: the caller frees them
    with releaseObservationCurves, so that a forest holds the curves of only one tree per thread at a time. A tree
    holding them (computed while growing or by computeCensoringKMLazy) returns false and keeps them
  */
  bool ensureObservationCurves();
  void releaseObservationCurves();
  // whether the observation-probability curves can be estimated: some estimation observation enters at time zero
  bool observationCurvesAvailable() const;
private:
  shared_ptr<const MultistateGrid> grid;                // the event-time and censoring grids, kept by the fitted tree
  size_t num_unique_event_times;                        // number of unique event times
  /*
    the positions of the training data on the grids (shared by a forest), needed until the leaf curves exist: released
    after growing, or after the lazy computation of the curves if they are not computed while growing
  */
  shared_ptr<const MultistatePositions> positions;
  size_t num_censoring_times;                           // number of unique censoring times
  size_t num_states;                                    // number of states (saved as size_t to avoid overflow in flattened indices)
  size_t dim;                                           // number of entries in a single num_states x num_states matrix
  bool save_predictions;                                // should predictions (including KM estimators for censoring) be saved during fitting?
  vector<vector<double>> na;                            // the Nelson--Aalen estimator in each terminal node with jumps at the unique_event_times,
                                                        // each vector being a flattened array of length num_states^2
  /*
    The two curves below hold the estimated probability of being under observation, H(t) = P(L <= t < R), in each leaf:
    the Kaplan-Meier estimate of the censoring survival function when no trajectory enters after time zero, and the
    product-limit construction H(t) = Y(t+) / (n S(t)) for left-truncated data (see observationProbabilityCurve)
  */
  vector<vector<double>> KM_censoring;                  // the curve at the unique_event_times
  vector<vector<double>> KM_censoring_full;             // the curve at the censoring_times
  vector<vector<double>> init_dist;                     // estimated initial distribution in each node (NaN if unavailable)
  vector<uint8_t> init_sources;                         // source of the initial distribution in each node
  shared_ptr<const vector<double>> supplied_initial_distribution;   // known initial distribution used in every leaf, if supplied
  vector<uint32_t> censoring_indices;                   // compact estimation sample retained for lazy forest censoring
  bool forest_tree;                                     // forest predictions route rows and do not retain one leaf ID per row
  bool censoring_km_ready = false;                      // prevents an empty retained sample from looking like completed work
  bool leaf_estimators_ready = false;                   // component aggregation: the leaf Nelson--Aalen estimators exist

  // source-state-specific exponents for the Fleming--Harrington splitting rule
  shared_ptr<const vector<double>> fh_weights_a;
  shared_ptr<const vector<double>> fh_weights_b;

  /*
    a response path is represented by its initial state, a range in transition_ids and at most one censoring entry.
    Forest-owned trees share these immutable values instead of constructing one complete copy for every tree.
  */
  shared_ptr<const MultistateResponseData> response_data;
  vector<vector<size_t>> jump_event_time_ids;               // parent-node times with a nonzero count for each valid transition
  bool multistate_data_prepared = false;

  // temporary quantities used in growing multi-state trees
  vector<size_t> num_jumps;                       // number of jumps at each unique event time (flattened matrices)
  vector<size_t> num_at_risk;                     // number of individuals residing in each state at each unique event time
  vector<size_t> num_censored;                    // exact censoring counts at each unique event time and state
  vector<size_t> num_entered;                     // delayed entries at each unique event time and state (left truncation only)
  vector<size_t> num_jumps_daughter;              // reusable jump counts for one possible daughter node
  vector<size_t> num_at_risk_daughter;            // reusable at-risk counts for one possible daughter node
  vector<size_t> num_entered_daughter;            // reusable delayed-entry counts for one possible daughter node
  vector<size_t> parent_entries_by_state;         // all entries (at zero or later) by state in the parent node, used by "conserve"
  vector<size_t> current_num_at_risk;             // rolling state counts used when materialising an at-risk array
  vector<double> parent_occupation_probs;         // pooled parent-node occupation probabilities used by weighted rules

  /*
    the initial distribution of the nearest ancestor with entries at time zero, one per node and aligned with node_obs.
    The estimation version uses the observations that estimate the leaves (the holdout sample for honest trees), the
    splitting version the observations used to place the splits (used by the occupation-probability weighted rules).
  */
  vector<vector<double>> inherited_estimation_init;
  vector<vector<double>> inherited_split_init;

  /*
    left-truncated data only: the observation-probability curve of the nearest ancestor whose estimation sample has
    entries at time zero, for each node whose own estimation sample has none (nullptr otherwise, or without such an
    ancestor). Aligned with node_obs while growing; kept for the leaves until the lazy censoring computation if the
    curves are not computed during growing
  */
  vector<shared_ptr<const vector<double>>> inherited_observation_curves;
  bool hasZeroEntry(const vector<size_t>& indices) const;        // does the sample contain an entry at time zero?

  enum class MultistateSplitRule : uint8_t {
    LogRank,
    Gehan,
    TaroneWare,
    Conserve,
    ApproxLogRank,
    PetoPrentice,
    FlemingHarrington
  };
  MultistateSplitRule splitrule_id = MultistateSplitRule::LogRank;

  // growing multi-state trees
  void reserveTreeMemory(size_t num_obs);                         // reserves the vectors which receive one entry per tree node
  void prepareMultistateData();                                   // constructs the compact response representation above
  void addObservationToQuantities(size_t observation, vector<size_t>& jumps, vector<size_t>& at_risk,
                                  vector<size_t>& censored, vector<size_t>& entered);   // adds one response path to a set of sufficient statistics
  void materialiseAtRisk(const vector<size_t>& jumps, const vector<size_t>& censored, const vector<size_t>& entered,
                         vector<size_t>& at_risk);
  void resetDaughterQuantities();                                 // zeroes the reusable daughter workspaces before a new candidate split
  void prepareJumpEventTimeIDs();                                 // skips empty event times while scoring candidate splits
  void prepareSplitOccupationProbabilities(const vector<double>& initial_distribution);   // computes the pooled parent-node occupation probabilities
  vector<double> zeroEntryDistribution(const vector<size_t>& indices) const;  // state distribution among entries at time zero (empty if none)
  vector<double> nodeSplitInitialDistribution(size_t node_index) const;      // own or inherited initial distribution of the splitting sample
  void computeMultistateQuantities(const vector<size_t>& indices, vector<size_t>& jumps, vector<size_t>& at_risk);                // computes the number at risk and the number of jumps at the unique_event_times
  void makeLeaf(size_t node_index);                               // helper function for making a node a leaf
  bool createSplit(size_t node_index) override;                   // returns true if leaf, computes best split
  void computeInitialDist(size_t node_index);                     // computes the initial distribution in a terminal node
  vector<double> leafNA() const;                                  // the Nelson--Aalen estimator of the current at-risk and jump counts
  void computeLeafInitialCounts(const vector<size_t>& indices);   // component aggregation: only the time-zero at-risk row of a leaf
  void computeNA(size_t node_index);                              // computes the Nelson--Aalen estimator in a terminal node
  void computeCensoringKM(size_t node_index);                     // computes the KM estimator for the censoring distribution in a terminal node
  void bestSplitContinuous(size_t node_index, size_t feature, double& best_split_val, size_t& best_feature, vector<double>& best_threshold);  // computes the best split for a chosen continuous feature
  void bestSplitCategorical(size_t node_index, size_t feature, double& best_split_val, size_t& best_feature, vector<double>& best_threshold); // computes the best split for a chosen categorical feature
  double computeSplitValue(const vector<size_t>& num_jumps_daughter, const vector<size_t>& num_at_risk_daughter);
  
  // splitting rules (see notes for more ideas)
  double logRank(const vector<size_t>& num_jumps_daughter, const vector<size_t>& num_at_risk_daughter);
  double Gehan(const vector<size_t>& num_jumps_daughter, const vector<size_t>& num_at_risk_daughter);
  double TaroneWare(const vector<size_t>& num_jumps_daughter, const vector<size_t>& num_at_risk_daughter);
  double conserve(const vector<size_t>& num_jumps_daughter, const vector<size_t>& num_at_risk_daughter);
  double approxLogRank(const vector<size_t>& num_jumps_daughter, const vector<size_t>& num_at_risk_daughter);
  double petoPrentice(const vector<size_t>& num_jumps_daughter, const vector<size_t>& num_at_risk_daughter);
  double flemingHarrington(const vector<size_t>& num_jumps_daughter, const vector<size_t>& num_at_risk_daughter);

  // frees memory from temporary quantities used in growing the tree
  void cleanUpTree() override {
    vector<vector<size_t>>().swap(node_obs);
    vector<vector<size_t>>().swap(holdout_node_obs);
    vector<size_t>().swap(num_jumps);
    vector<size_t>().swap(num_at_risk);
    vector<size_t>().swap(num_censored);
    vector<size_t>().swap(num_entered);
    vector<size_t>().swap(num_jumps_daughter);
    vector<size_t>().swap(num_at_risk_daughter);
    vector<size_t>().swap(num_entered_daughter);
    vector<size_t>().swap(parent_entries_by_state);
    vector<size_t>().swap(current_num_at_risk);
    vector<double>().swap(parent_occupation_probs);
    vector<vector<double>>().swap(inherited_estimation_init);
    vector<vector<double>>().swap(inherited_split_init);
    if (save_predictions) {
      vector<shared_ptr<const vector<double>>>().swap(inherited_observation_curves);
    }
    vector<vector<size_t>>().swap(jump_event_time_ids);
    if (store_members) {
      /*
        lay out the leaf memberships. The response representation and the training positions (both shared with the
        forest) are kept, since the leaf estimators may be computed from the memberships later
      */
      const vector<size_t>& entry_risk_ids = response_data->entry_risk_ids;
      const size_t num_states_local = num_states;
      finaliseMembers([&entry_risk_ids, num_states_local](uint32_t observation) {
        return entry_risk_ids[observation] < num_states_local;
      });
    } else {
      response_data.reset();
    }
    if (save_predictions) {
      censoring_km_ready = true;
      positions.reset();
    }

    // the vectors below remain part of the fitted tree, but their spare capacity is no longer needed after growing
    left_daughters.shrink_to_fit();
    feature_IDs.shrink_to_fit();
    thresholds.shrink_to_fit();
    depths.shrink_to_fit();
    node_sizes.shrink_to_fit();
    prediction_node_IDs.shrink_to_fit();
    na.shrink_to_fit();
    init_dist.shrink_to_fit();
    init_sources.shrink_to_fit();
    KM_censoring.shrink_to_fit();
    KM_censoring_full.shrink_to_fit();
  }
};

vector<double> uniqueEventTimesMultistate(const vector<double>& times, const vector<uint8_t>& states, size_t max_response_length);
vector<double> uniqueCensoringTimesMultistate(const vector<double>& unique_event_times, const vector<double>& times,
                                              const vector<size_t>& last_observed_times, size_t max_response_length = 0);
vector<size_t> computeResponseEventTimeIDsMultistate(const vector<double>& unique_event_times, const vector<double>& times,
                                                     const vector<uint8_t>& states, uint8_t max_response_length);
size_t observedEntryEventTimeID(const vector<double>& event_times, double entry_time);
// the observed state of each path at each event time, from the raw response times (num_states where unobserved)
vector<uint8_t> observedStateIDsMultistate(const Data& data, const vector<double>& event_times);
// the same for observation i only, written to the num_event_times values of result
void observedStateIDsMultistate(const Data& data, const vector<double>& event_times, size_t i, uint8_t* result);

// the observation-probability curve of a sample (indices may repeat) on the censoring grid
vector<double> observationProbabilityCurve(const Data& data, const MultistatePositions& positions,
                                           const vector<size_t>& indices, bool& has_zero_entries);

/*
  The Brier, Kullback-Leibler and spherical scores of multi-state predictions at each event time and state (flattened as
  time * num_states + state), each the sum over the scored observations of their inverse probability of observation
  weighted losses. Observations are added one at a time and in order (add), so the sums do not depend on the blocks in
  which the predictions arrive. data holds the scored observations and positions their positions on the grids of the
  fitted model. An observation is added with its occupation probabilities on the event grid and its observation-
  probability curve: on the full censoring grid, or with compressed curves (component aggregation) its values H(t) at
  the event times (1 where no censoring-grid time precedes the event time) followed by its left limit H(T-) at its
  endpoint T (1 where there is none), num_event_times + 1 values instead of a complete curve on the censoring grid
*/
class MultistateScoreAccumulator {
public:
  MultistateScoreAccumulator(const Data& data, const MultistatePositions& positions, const vector<double>& brier_weights,
                             const vector<double>& kl_weights, const vector<double>& spherical_weights, bool compressed);
  size_t occupationSize() const {
    return num_event_times * num_states;
  }
  size_t curveSize() const {
    return compressed ? num_event_times + 1 : positions.grid->censoring_times.size();
  }
  // adds observation i, which must follow the observation added before it
  void add(size_t i, const double* occupation, const double* curve);
  const vector<double>& brier() const {
    return brier_scores;
  }
  const vector<double>& kl() const {
    return kl_scores;
  }
  const vector<double>& spherical() const {
    return spherical_scores;
  }

private:
  const Data& data;
  const MultistatePositions& positions;
  const vector<double>& brier_weights;
  const vector<double>& kl_weights;
  const vector<double>& spherical_weights;
  const bool compressed;
  const size_t num_obs;
  const size_t num_event_times;
  const size_t num_states;
  size_t next_observation = 0;
  vector<double> weights;            // the inverse probability of observation weights of the current observation
  vector<uint8_t> observed_states;   // its observed states at the event times (num_states where unobserved)
  vector<double> brier_scores;
  vector<double> kl_scores;
  vector<double> spherical_scores;
};

// miscellaneous functions related to multi-states
vector<double> occupationProbabilitiesCpp(const vector<double>& na, const vector<double>& init, size_t num_states, size_t num_estimators);

#endif // TREE_MULTISTATE_H
