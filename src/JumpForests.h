#ifndef JUMP_FORESTS_H
#define JUMP_FORESTS_H

#include "Data.h"
#include "ForestRegression.h"
#include "ForestClassification.h"
#include "ForestSurvival.h"
#include "ForestMultistate.h"

using namespace std;
using namespace Rcpp;

// growing a tree
List JFCppTree(unsigned int tree_type, DataFrame df, unsigned int mtry, unsigned int min_node_size, double max_depth, unsigned int nsplits, CharacterVector splitrule,
               bool honest, NumericVector response_indices, NumericVector feature_indices, LogicalVector categorical, NumericVector unique, 
               unsigned int seed, size_t num_event_times,
               NumericVector splitrule_par, bool save_predictions);
List JFCppTreeMultistate(List jump_data, uint8_t max_response_length, uint8_t num_states, DataFrame df_features, unsigned int mtry, unsigned int min_node_size, double max_depth,
               unsigned int nsplits, CharacterVector splitrule, bool honest, NumericVector feature_indices, LogicalVector categorical, NumericVector unique, 
               unsigned int seed, NumericVector state_weights = {}, size_t num_event_times = 0, NumericVector fh_weights_a = {}, NumericVector fh_weights_b = {},
               NumericVector initial_distribution = {}, bool save_predictions = true);

// prediction with trees
void JFCppTreePredict(List& JFTree);
List treeTrainingPredictions(const List& JFTree, bool compute_initial, bool compute_censoring);
NumericMatrix JFCppTreePredict(const List& JFTree, DataFrame df, NumericVector feature_indices, LogicalVector categorical, NumericVector unique);
List JFCppTreePredictCensoring(const List& JFTree, DataFrame df, NumericVector feature_indices, LogicalVector categorical, NumericVector unique);
List JFCppTreePredictMultistate(const List& JFTree, DataFrame df, NumericVector feature_indices,
                                LogicalVector categorical, NumericVector unique, bool compute_initial, bool compute_censoring);

// error computation with trees
void JFCppTreeErrorRegression(List& JFTree, const vector<double>& response);
void JFCppTreeErrorClassification(List& JFTree, const vector<double>& response);
void JFCppTreeErrorSurvival(List& JFTree, const vector<double>& times, const vector<double>& ind, const vector<double>& unique_event_times,
                            const vector<size_t>& unique_event_time_ids, const vector<double>& entry_times = {},
                            bool scores_available = true);
void JFCppTreeErrorMultistate(List& JFTree, const vector<double>& times, const vector<size_t>& last_observed_time_ids, const vector<double>& ind, 
                              const vector<double>& unique_event_times, const vector<size_t>& response_event_time_ids,
                              const vector<double>& brier_state_weights, const vector<double>& kl_state_weights, const vector<double>& spherical_state_weights);
List JFCppTreeError(const List& JFTree, DataFrame df, NumericVector feature_indices,
                                 LogicalVector categorical, NumericVector unique, NumericVector response_indices);
List JFCppTreeErrorMultistate(const List& JFTree, uint8_t max_response_length, uint8_t num_states, List jump_data, DataFrame df_features,
                      NumericVector feature_indices, LogicalVector categorical, NumericVector unique, NumericVector state_weights = {});
// growing a forest
List JFCppForest(unsigned int tree_type, DataFrame df, unsigned int mtry, unsigned int min_node_size, double max_depth, unsigned int nsplits, CharacterVector splitrule,
    unsigned int ntrees, bool honest, bool swr, double sample_rate, bool double_bootstrap, NumericVector response_indices, NumericVector feature_indices, 
    LogicalVector categorical, NumericVector unique, unsigned int seed, unsigned int nworkers,
    bool save_predictions, size_t num_event_times,
    NumericVector splitrule_par, bool component_aggregation);
List JFCppForestMultistate(List jump_data, uint8_t max_response_length, uint8_t num_states, DataFrame df_features, unsigned int mtry, unsigned int min_node_size, double max_depth,
  unsigned int nsplits, CharacterVector splitrule, unsigned int ntrees, bool honest, bool swr, double sample_rate, bool double_bootstrap, NumericVector feature_indices, 
  LogicalVector categorical, NumericVector unique, unsigned int seed, unsigned int nworkers, bool save_predictions, NumericVector state_weights = {},
  size_t num_event_times = 0, NumericVector fh_weights_a = {}, NumericVector fh_weights_b = {}, NumericVector initial_distribution = {},
  bool component_aggregation = false);

// predicting with forests
void JFCppForestPredict(List& JFForest, bool compute_censoring = true, bool compute_initial = true);
List JFCppForestPredictTraining(List& JFForest, bool compute_initial, bool compute_censoring);
//NumericVector JFCppForestPredictSingle(const List& JFForest, const NumericVector& x);
NumericMatrix JFCppForestPredict(const List& JFForest, DataFrame df, NumericVector feature_indices,
                                 LogicalVector categorical, NumericVector unique);
List JFCppForestPredictCensoring(const List& JFForest, DataFrame df, NumericVector feature_indices,
                                 LogicalVector categorical, NumericVector unique);
List JFCppForestPredictMultistate(const List& JFForest, DataFrame df, NumericVector feature_indices, LogicalVector categorical,
                          NumericVector unique, bool compute_initial, bool compute_censoring);

// error computation with forests
void JFCppForestErrorRegression(List& JFForest, const vector<double>& response);
List JFCppForestErrorRegression(const vector<double>& predictions, const vector<double>& response);
void JFCppForestErrorClassification(List& JFForest, const vector<double>& response);
void JFCppForestErrorSurvival(List& JFForest, const vector<double>& times, const vector<double>& ind, const vector<double>& unique_event_times,
                              const vector<size_t>& response_event_time_ids, const vector<double>& entry_times = {},
                              bool scores_available = true);
List JFCppForestErrorSurvivalExternal(List& JFForest);
void JFCppForestErrorMultistate(List& JFForest, const vector<double>& times, const vector<size_t>& last_observed_time_ids,
                               const vector<double>& ind, const vector<double>& unique_event_times,
                               const vector<size_t>& response_event_time_ids, const vector<double>& brier_state_weights,
                               const vector<double>& kl_state_weights, const vector<double>& spherical_state_weights);
List JFCppForestErrorMultistateExternal(List& JFForest, NumericVector state_weights = {});
List JFCppForestErrorMultistate(const List& JFForest, uint8_t max_response_length, uint8_t num_states,
                                List jump_data, DataFrame df_features, NumericVector feature_indices,
                                LogicalVector categorical, NumericVector unique, NumericVector state_weights = {});
List JFCppForestError(const List& JFForest, DataFrame df, NumericVector feature_indices,
                                 LogicalVector categorical, NumericVector unique, NumericVector response_indices);

// VIMP for forests
double JFCppForestVIMPFeature(const List& JFForest, CharacterVector feature_name, int feature_seed, CharacterVector method, CharacterVector loss);
List JFCppForestVIMP(const List& JFForest, int seed, CharacterVector method, CharacterVector loss);

// misc. functions
List getTreeTable(SEXP tree_sexp);

#endif // JUMP_FORESTS_H
