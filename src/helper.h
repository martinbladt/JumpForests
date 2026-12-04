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

#endif // HELPER_H
