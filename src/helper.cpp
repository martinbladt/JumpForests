/*

general helper functions

*/

#include "helper.h"

// returns a vector of the sorted unique values from the vector of doubles 'input'
vector<double> uniqueValues(vector<double> input) {
    sort(input.begin(), input.end());
    auto last = unique(input.begin(), input.end());
    input.erase(last, input.end());   // save memory
    return(input);
}

// used to thin out the UniqueEventTimes for survival and multi-states by a proportion to be removed (implemented by Gemini)
vector<double> thinUniqueEventTimes(const vector<double>& unique_event_times, size_t target_size = 0) {
    size_t n = unique_event_times.size();
    if (target_size >= n) return unique_event_times;

    vector<Node> nodes(n);
    priority_queue<Gap, std::vector<Gap>, std::greater<Gap>> pq;

    // initialise nodes and initial gaps
    for (size_t i = 0; i < n; ++i) {
        nodes[i].time = unique_event_times[i];
        nodes[i].prev = (i == 0) ? -1 : (int)i - 1;
        nodes[i].next = (i == n - 1) ? -1 : (int)i + 1;
        nodes[i].version = 0;
        
        if (i > 0) {
            pq.push({unique_event_times[i] - unique_event_times[i-1], (int)i-1, (int)i, 0, 0});
        }
    }

    size_t current_count = n;

    // merge until target size is reached
    while (current_count > target_size && !pq.empty()) {
        Gap top = pq.top();
        pq.pop();

        Node& left = nodes[top.left_idx];
        Node& right = nodes[top.right_idx];

        // if the nodes were updated/removed since this gap was queued, skip
        if (!left.active || !right.active || left.version != top.left_ver || right.version != top.right_ver) {
            continue;
        }

        // update left node to the average (old)
        left.time = (left.time + right.time) / 2.0;
        // update left node to the largest time (for testing so far)
        left.version++;

        // remove right node from the chain
        right.active = false;
        int r_next_idx = right.next;
        left.next = r_next_idx;
        
        if (r_next_idx != -1) {
            nodes[r_next_idx].prev = top.left_idx;
            nodes[r_next_idx].version++;
        }

        // update the left node's previous neighbor to increment version 
        // (because its gap with 'left' has changed)
        if (left.prev != -1) {
            nodes[left.prev].version++;
            pq.push({left.time - nodes[left.prev].time, 
                     left.prev, top.left_idx, 
                     nodes[left.prev].version, left.version});
        }

        // push the new gap formed to the right
        if (left.next != -1) {
            pq.push({nodes[left.next].time - left.time, 
                     top.left_idx, left.next, 
                     left.version, nodes[left.next].version});
        }

        current_count--;
    }

    // collect remaining points
    std::vector<double> result;
    result.reserve(current_count);
    for (const auto& node : nodes) {
        if (node.active) {
            result.push_back(node.time);
        }
    }

    // temporary to ensure 0 is always included
    result[0] = 0;
    
    result.shrink_to_fit();
    return result;
}

// samples k indices from global_indices with or without replacement
vector<size_t> sampleIndices(const vector<size_t>& global_indices, size_t k, bool with_replacement, mt19937& rng) {    
    size_t n = global_indices.size();
    if (k > n && with_replacement == false) {
        return(global_indices);
    }

    vector<size_t> result;
    result.reserve(k);
    if (with_replacement) {
        uniform_int_distribution<> dist(0, n - 1);
        for (size_t i = 0; i < k; ++i) {
            size_t index = dist(rng);
            result.push_back(global_indices[index]);
        }
    }
    else {
        sample(global_indices.begin(), global_indices.end(), back_inserter(result), k, rng);
    }

    return(result);
}

// returns the sum of elements in a vector
double vector_sum(const vector<double>& vec) {
    double sum = 0;
    for (double d : vec) {
        sum += d;
    }
    return sum;
}

// computes the transpose of a flattened matrix in a flattened vector of matrices
vector<size_t> transpose(const vector<size_t>& matrix, size_t begin, size_t end) {
    size_t dim = end - begin + 1;
    size_t d = static_cast<size_t>(sqrt(dim));
    vector<size_t> result(dim);
    for (size_t i = 0; i < d; ++i) {
        for (size_t j = 0; j < d; ++j) {
            result[j * d + i] = matrix[begin + i * d + j];
        }
    }
    return result;
}

// indices: which observations are used to fit, n: the total number of observations
vector<bool> computeOOBIndices(const vector<size_t>& indices, size_t n) {
    vector<bool> oob(n, true);
    for (size_t i : indices) {
        oob[i] = false;
    }
    return oob;
}

// computes OOB indices when data has been partitioned as for honest trees
vector<bool> computeOOBIndicesDouble(const vector<size_t>& grow, const vector<size_t>& holdout, size_t n) {
    vector<bool> oob(n, true);
    for (size_t i : grow) {
        oob[i] = false;
    }
    for (size_t i : holdout) {
        oob[i] = false;
    }
    return oob;
}

// used for honest trees when partitioning into a grow subset and a holdout subset
pair<vector<size_t>, vector<size_t>> partitionHonesty(const vector<size_t>& indices, mt19937& rng) {
    size_t n = indices.size();

    // shuffle indices
    vector<size_t> shuffled = indices;
    shuffle(shuffled.begin(), shuffled.end(), rng);


    vector<size_t> grow(shuffled.begin(), shuffled.begin() + n/2);
    vector<size_t> holdout(shuffled.begin() + n/2, shuffled.end());

    return {grow, holdout};
}

// for selecting specific columns from a matrix in flattened vector form (with row_length entries per row)
vector<double> selectColumns(const vector<double>& matrix, const vector<size_t>& cols, size_t row_length) {
    size_t n_rows = matrix.size() / row_length;
    size_t n_cols = cols.size();

    vector<double> res(n_rows * n_cols);
    for (size_t i = 0; i < n_rows; ++i) {
        for (size_t j = 0; j < n_cols; ++j) {
            res[i * n_cols + j] = matrix[i * row_length + cols[j]];
        }
    }
    return res;
}

/*
  Computes the estimated probability of being under observation, H(t) = P(L <= t < R), for an estimation sample of size n
  on a censoring grid c_0 < c_1 < ... (which contains every entry and endpoint time, and zero if some entry time is
  positive). The endpoint of an observation is its absorption (death in survival) or censoring time; censoring_states
  is zero for an observed absorption and positive for censoring. An observation is at risk at grid time c_m when its
  entry index (0 for L = 0, otherwise the first grid time after L) is at most m and its endpoint index (the grid
  position of the endpoint) is at least m. With Y_m at risk, d_m absorptions, r_m censorings at c_m and a_{m+1} entries
  joining the risk set at c_{m+1}, the number under observation and unabsorbed just after c_m is
  Y(c_m+) = Y_{m+1} = Y_m - d_m - r_m + a_{m+1}, and the product-limit estimator of the absorption time is
  S(c_m) = prod_{k <= m} (1 - d_k / Y_k). The curve H(c_m) = Y(c_m+) / (n S(c_m)) is computed recursively as

      H(c_{-1}) = Y_0 / n,    H(c_m) = H(c_{m-1}) * (1 - (r_m - a_{m+1}) / (Y_m - d_m)),

  restarting from the ratio itself after a period in which nobody is at risk. Without delayed entries a_{m+1} = 0 and
  Y_0 = n, and the recursion is the Kaplan-Meier estimator of the censoring survival function (absorptions placed
  before censorings at tied times), computed with exactly the same floating-point operations. With left truncation:
  * H is extrapolated by its last value when nobody remains under observation and nobody enters later, as the
    Kaplan-Meier estimator is;
  * H is undefined (NaN) from the first time at which observations enter after everyone at risk has been absorbed
    (S = 0), a failure of positivity;
  * a sample without entries at time zero cannot anchor S at time zero. has_zero_entries reports this case, in which
    the caller uses the curve of the nearest ancestor instead.
  The multi-state and survival trees share this function, which takes the observations' grid positions directly.
*/
vector<double> observationProbabilityCurve(size_t num_censoring_times, const vector<size_t>& indices,
                                           const vector<size_t>& entry_ids, const vector<size_t>& endpoint_ids,
                                           const vector<uint8_t>& censoring_states, bool& has_zero_entries) {
    vector<size_t> num_events(num_censoring_times, 0);
    vector<size_t> num_censored_endpoints(num_censoring_times, 0);
    vector<size_t> num_delayed_entries;       // only allocated for left-truncated data
    size_t num_initially_at_risk = 0;         // observations at risk from time zero

    for (size_t i : indices) {
        const size_t endpoint_id = endpoint_ids[i];

        /*
          a left-truncated observation is at risk of being censored on (L, R], so it joins the risk set at the first
          censoring-grid time after its entry time. An observation entering in an absorbing state is never at risk
        */
        const size_t entry_id = entry_ids[i];
        if (entry_id > endpoint_id || entry_id >= num_censoring_times) {
            continue;
        }
        if (entry_id == 0) {
            ++num_initially_at_risk;
        } else {
            if (num_delayed_entries.empty()) {
                num_delayed_entries.assign(num_censoring_times, 0);
            }
            ++num_delayed_entries[entry_id];
        }

        // no censoring or event
        if (endpoint_id >= num_censoring_times) {
            continue;
        }
        // no censoring but an event has occured
        if (censoring_states[i] == 0) {
            ++num_events[endpoint_id];
        } else {
            // otherwise censoring
            ++num_censored_endpoints[endpoint_id];
        }
    }

    has_zero_entries = num_initially_at_risk > 0;

    // endpoints at a time remain at risk at that time and are removed before the next censoring time
    vector<double> curve(num_censoring_times, 1);
    const double sample_size = static_cast<double>(indices.size());
    size_t current_num_at_risk = num_initially_at_risk;
    double previous = indices.empty() ? 1.0 : static_cast<double>(num_initially_at_risk) / sample_size;
    double absorption_survival = 1.0;         // S(c_m), only needed to restart the recursion
    for (size_t t = 0; t < num_censoring_times; ++t) {
        if (!num_delayed_entries.empty()) {
            current_num_at_risk += num_delayed_entries[t];
        }
        const size_t next_entries = !num_delayed_entries.empty() && t + 1 < num_censoring_times ?
            num_delayed_entries[t + 1] : 0;
        if (current_num_at_risk > 0) {
            absorption_survival *= 1.0 - static_cast<double>(num_events[t]) / static_cast<double>(current_num_at_risk);
        }
        double denominator = static_cast<double>(current_num_at_risk) - num_events[t];
        double value;
        if (std::isnan(previous)) {
            value = previous;
        } else if (denominator > 0) {
            if (next_entries == 0) {
                value = previous * (1.0 - num_censored_endpoints[t] / denominator);
            } else {
                value = previous * (1.0 - (static_cast<double>(num_censored_endpoints[t]) -
                                           static_cast<double>(next_entries)) / denominator);
            }
        } else if (next_entries == 0) {
            value = previous;
        } else if (absorption_survival > 0) {
            // nobody remains at risk after c_t (or everyone at risk is absorbed), but observations entering at c_t
            // join the risk set at c_{t+1}: restart from the ratio Y(c_t+) / (n S(c_t))
            value = static_cast<double>(next_entries) / (sample_size * absorption_survival);
        } else {
            value = numeric_limits<double>::quiet_NaN();
        }
        curve[t] = value;
        previous = value;
        current_num_at_risk -= num_events[t] + num_censored_endpoints[t];
    }
    return curve;
}

void weightedObservationProbabilityCurve(size_t num_censoring_times, const vector<uint32_t>& observations,
                                         const vector<int64_t>& units, int64_t total, const vector<size_t>& entry_ids,
                                         const vector<size_t>& endpoint_ids, const vector<uint8_t>& censoring_states,
                                         bool& has_zero_entries, StepCurve& curve, vector<WeightedCurveRecord>& records) {
    records.clear();
    int64_t num_initially_at_risk = 0;
    for (uint32_t i : observations) {
        const int64_t weight = units[i];
        const size_t endpoint_id = endpoint_ids[i];
        const size_t entry_id = entry_ids[i];
        // as in observationProbabilityCurve: an observation entering in an absorbing state is never at risk
        if (entry_id > endpoint_id || entry_id >= num_censoring_times) {
            continue;
        }
        if (entry_id == 0) {
            num_initially_at_risk += weight;
        } else {
            // entries join the risk set at entry_id, and the curve already accounts for them one grid time earlier
            records.push_back({entry_id, weight, 0, 0});
            records.push_back({entry_id - 1, 0, 0, 0});
        }
        if (endpoint_id >= num_censoring_times) {
            continue;
        }
        if (censoring_states[i] == 0) {
            records.push_back({endpoint_id, 0, weight, 0});
        } else {
            records.push_back({endpoint_id, 0, 0, weight});
        }
    }
    has_zero_entries = num_initially_at_risk > 0;

    // one record per position, in increasing order (integer sums do not depend on the order of the observations)
    sort(records.begin(), records.end(), [](const WeightedCurveRecord& a, const WeightedCurveRecord& b) {
        return a.position < b.position;
    });
    size_t num_records = 0;
    for (size_t k = 0; k < records.size(); ++k) {
        if (num_records > 0 && records[num_records - 1].position == records[k].position) {
            WeightedCurveRecord& merged = records[num_records - 1];
            merged.entries += records[k].entries;
            merged.events += records[k].events;
            merged.censorings += records[k].censorings;
        } else {
            records[num_records++] = records[k];
        }
    }
    records.resize(num_records);

    /*
      the recursion of observationProbabilityCurve at the recorded positions. At any other position nobody enters,
      leaves or is about to enter, and the recursion multiplies by exactly one, so skipping it changes nothing
    */
    const double sample_size = static_cast<double>(total);
    int64_t current_num_at_risk = num_initially_at_risk;
    double previous = observations.empty() ? 1.0 : static_cast<double>(num_initially_at_risk) / sample_size;
    double absorption_survival = 1.0;
    curve.reset(previous);
    curve.positions.reserve(num_records);
    curve.values.reserve(num_records);
    for (size_t k = 0; k < num_records; ++k) {
        const WeightedCurveRecord& record = records[k];
        current_num_at_risk += record.entries;
        const int64_t next_entries = k + 1 < num_records && records[k + 1].position == record.position + 1 ?
            records[k + 1].entries : 0;
        const int64_t num_events = record.events;
        const int64_t num_censored_endpoints = record.censorings;
        if (current_num_at_risk > 0) {
            absorption_survival *= 1.0 - static_cast<double>(num_events) / static_cast<double>(current_num_at_risk);
        }
        double denominator = static_cast<double>(current_num_at_risk) - static_cast<double>(num_events);
        double value;
        if (std::isnan(previous)) {
            value = previous;
        } else if (denominator > 0) {
            if (next_entries == 0) {
                value = previous * (1.0 - static_cast<double>(num_censored_endpoints) / denominator);
            } else {
                value = previous * (1.0 - (static_cast<double>(num_censored_endpoints) -
                                           static_cast<double>(next_entries)) / denominator);
            }
        } else if (next_entries == 0) {
            value = previous;
        } else if (absorption_survival > 0) {
            value = static_cast<double>(next_entries) / (sample_size * absorption_survival);
        } else {
            value = numeric_limits<double>::quiet_NaN();
        }
        curve.positions.push_back(record.position);
        curve.values.push_back(value);
        previous = value;
        current_num_at_risk -= num_events + num_censored_endpoints;
    }
}

namespace {
size_t error_block_rows_setting = 0;
}

size_t errorBlockRows(size_t num_obs, size_t row_size, size_t num_workers) {
    if (num_obs == 0) {
        return 1;
    }
    if (error_block_rows_setting > 0) {
        return min(num_obs, error_block_rows_setting);
    }
    constexpr size_t block_values = static_cast<size_t>(1) << 22;
    const size_t rows = max(block_values / max(row_size, static_cast<size_t>(1)),
                            4 * max(num_workers, static_cast<size_t>(1)));
    return max(static_cast<size_t>(1), min(num_obs, rows));
}

size_t setErrorBlockRows(size_t rows) {
    const size_t previous = error_block_rows_setting;
    error_block_rows_setting = rows;
    return previous;
}
