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

// flattened matrix operations
vector<int> columnSums(const vector<int>& matrix, size_t d);
void cumulativeMatrixSumsNoDelay(vector<size_t>& acc_matrix, const vector<size_t>& matrix, size_t d);

// flattened matrix operations for flattened vectors
vector<size_t> transpose(const vector<size_t>& matrix, size_t begin, size_t end);
vector<int> subtractMatrices(const vector<size_t>& matrix1, size_t begin, size_t end, const vector<size_t>& matrix2);

// printing functions
void printVector(const vector<double>& vec);
void printVector(const vector<size_t>& vec, size_t stride_length = 0);
void printVector(const vector<uint8_t>& vec);
void printVector(const vector<bool>& vec);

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

#endif // HELPER_H
