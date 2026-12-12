#ifndef HELPER_H
#define HELPER_H

#include <vector>
#include <iostream>
#include <random>
#include <algorithm>
#include <iterator>
#include <string>
#include <stdexcept>
#include <queue>
#include <limits>
#include <cmath>
#include <cstdint>
#include <Rcpp.h>

using namespace std;
using namespace Rcpp;

// the following structs are for thinning out unique event times
struct Node {
    double time;
    int prev = -1;
    int next = -1;
    bool active = true;
    size_t version = 0; // Incremented every time the node's neighbors or value change
};

struct Gap {
    double delta;
    int left_idx;
    int right_idx;
    size_t left_ver;
    size_t right_ver;

    // Min-priority queue: smallest gap at the top
    bool operator>(const Gap& other) const {
        return delta > other.delta;
    }
};

// helper functions for growing trees
vector<double> uniqueValues(vector<double> input);
vector<double> thinUniqueEventTimes(const vector<double>& unique_event_times, size_t target_size);
vector<size_t> sampleIndices(const vector<size_t>& global_indices, size_t k, bool with_replacement, mt19937& rng);

// vector operations
double vector_sum(const vector<double>& vec);

// flattened matrix operations for flattened vectors
vector<size_t> transpose(const vector<size_t>& matrix, size_t begin, size_t end);

// helper functions for forests
vector<bool> computeOOBIndices(const vector<size_t>& indices, size_t n);
vector<bool> computeOOBIndicesDouble(const vector<size_t>& grow, const vector<size_t>& holdout, size_t n);
pair<vector<size_t>, vector<size_t>> partitionHonesty(const vector<size_t>& indices, mt19937& rng);
// helper functions for Rcpp
vector<double> selectColumns(const vector<double>& matrix, const vector<size_t>& cols, size_t row_length);

/*
  the estimated probability of being under observation, H(t) = P(L <= t < R), of a sample (indices may repeat) on a
  censoring grid of num_censoring_times times, from the grid positions of the observations' entries and endpoints and
  whether their endpoints are censored (positive censoring_states); see the definition for details
*/
vector<double> observationProbabilityCurve(size_t num_censoring_times, const vector<size_t>& indices,
                                           const vector<size_t>& entry_ids, const vector<size_t>& endpoint_ids,
                                           const vector<uint8_t>& censoring_states, bool& has_zero_entries);

/*
  A right-continuous step function on the positions 0, 1, ... of a grid: initial before positions[0] and values[k] from
  positions[k] until the next position. Used for curves that change at few of the grid positions
*/
struct StepCurve {
  double initial = 1.0;
  vector<size_t> positions;
  vector<double> values;
  void reset(double initial_value) {
    initial = initial_value;
    positions.clear();
    values.clear();
  }
  double at(size_t position) const {
    const size_t k = static_cast<size_t>(upper_bound(positions.begin(), positions.end(), position) - positions.begin());
    return k == 0 ? initial : values[k - 1];
  }
};

// the weighted counts of one grid position (workspace of weightedObservationProbabilityCurve)
struct WeightedCurveRecord {
  size_t position;
  int64_t entries;
  int64_t events;
  int64_t censorings;
};

/*
  observationProbabilityCurve for a weighted sample: observation i of observations counts units[i] > 0 times, and total
  is the sum of the units (the weighted sample size). The counts are integers, so the curve is computed with the same
  floating-point operations as observationProbabilityCurve; with unit weights the two are identical. The curve changes
  only at the grid positions of the endpoints and entries and just before the entries, and is computed at these
  positions only, as a step curve
*/
void weightedObservationProbabilityCurve(size_t num_censoring_times, const vector<uint32_t>& observations,
                                         const vector<int64_t>& units, int64_t total, const vector<size_t>& entry_ids,
                                         const vector<size_t>& endpoint_ids, const vector<uint8_t>& censoring_states,
                                         bool& has_zero_entries, StepCurve& curve, vector<WeightedCurveRecord>& records);

/*
  The errors of survival and multi-state predictions are computed a block of observations at a time (see
  SurvivalScoreAccumulator and MultistateScoreAccumulator). errorBlockRows is the number of observations in a block, for
  rows of row_size values: about 2^22 values (32 MB) per block, but at least 4 observations per worker and at most
  num_obs. setErrorBlockRows fixes the number (zero restores the default) and returns the previous setting; it serves the
  tests of the blockwise errors
*/
size_t errorBlockRows(size_t num_obs, size_t row_size, size_t num_workers);
size_t setErrorBlockRows(size_t rows);

/*
  Leave-one-tree-out observation probabilities for the Brier, Kullback-Leibler and spherical VIMP of survival and
  multi-state forests. An out-of-bag observation is scored in a tree with the prediction of the leaf it is sent to,
  which changes when a feature is permuted, while its weight 1 / H(t) must stay the same. The leaf of the scored tree
  estimates H from the same sample as its own prediction, so weighting by that leaf favours the unpermuted prediction
  and biases the importance of a feature that is independent of everything (up for left-truncated data, down for
  right-censored data). The weight of observation i in tree b therefore uses the average of the leaf curves of the
  other trees in which i is out of bag, which does not depend on the leaves of tree b.

  For each observation the structure keeps the sum and the number of the available (non-NaN) leaf values of its
  out-of-bag trees at the score-time positions [begin, end) at which it is under observation, and at its endpoint.
  leaveOut() removes the value of the scored tree. Without another out-of-bag tree with a value it returns the scored
  tree's own value, so a forest of one tree scores as before. If every curve equals 1 (no censoring and no
  truncation), the result is exactly 1.
*/
class LeaveOneTreeOutCurves {
public:
    // observation i is scored with H(t) at the positions begin[i] <= t < end[i] (an empty range if end[i] <= begin[i])
    void reset(const vector<size_t>& begin, const vector<size_t>& end) {
        const size_t num_obs = begin.size();
        begin_ = begin;
        offset_.assign(num_obs + 1, 0);
        for (size_t i = 0; i < num_obs; ++i) {
            offset_[i + 1] = offset_[i] + (end[i] > begin[i] ? end[i] - begin[i] : 0);
        }
        sum_.assign(offset_[num_obs], 0.0);
        count_.assign(offset_[num_obs], 0);
        endpoint_sum_.assign(num_obs, 0.0);
        endpoint_count_.assign(num_obs, 0);
    }
    void clear() {
        vector<size_t>().swap(begin_);
        vector<size_t>().swap(offset_);
        vector<double>().swap(sum_);
        vector<uint32_t>().swap(count_);
        vector<double>().swap(endpoint_sum_);
        vector<uint32_t>().swap(endpoint_count_);
    }
    bool empty() const {
        return offset_.empty();
    }
    // the value h of one out-of-bag tree at position t of observation obs; different trees may add concurrently only
    // for different observations
    void add(size_t obs, size_t t, double h) {
        if (std::isnan(h)) {
            return;
        }
        const size_t k = offset_[obs] + t - begin_[obs];
        sum_[k] += h;
        ++count_[k];
    }
    void addEndpoint(size_t obs, double h) {
        if (std::isnan(h)) {
            return;
        }
        endpoint_sum_[obs] += h;
        ++endpoint_count_[obs];
    }
    // the average over the other out-of-bag trees, given the scored tree's own value (NaN if it has none)
    double leaveOut(size_t obs, size_t t, double own) const {
        const size_t k = offset_[obs] + t - begin_[obs];
        return leaveOutValue(sum_[k], count_[k], own);
    }
    double leaveOutEndpoint(size_t obs, double own) const {
        return leaveOutValue(endpoint_sum_[obs], endpoint_count_[obs], own);
    }

private:
    static double leaveOutValue(double sum, uint32_t count, double own) {
        if (std::isnan(own)) {
            return count > 0 ? sum / count : own;
        }
        if (count <= 1) {
            return own;
        }
        return (sum - own) / (count - 1);
    }
    vector<size_t> begin_;
    vector<size_t> offset_;
    vector<double> sum_;
    vector<uint32_t> count_;
    vector<double> endpoint_sum_;
    vector<uint32_t> endpoint_count_;
};

#endif // HELPER_H
