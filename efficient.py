#!/usr/bin/env python3
import sys
import time
import psutil

# Mismatch penalty matrix
MISMATCH_COSTS = {
    ('A', 'A'): 0,   ('A', 'C'): 110, ('A', 'G'): 48,  ('A', 'T'): 94,
    ('C', 'A'): 110, ('C', 'C'): 0,   ('C', 'G'): 118, ('C', 'T'): 48,
    ('G', 'A'): 48,  ('G', 'C'): 118, ('G', 'G'): 0,   ('G', 'T'): 110,
    ('T', 'A'): 94,  ('T', 'C'): 48,  ('T', 'G'): 110, ('T', 'T'): 0,
}

GAP_PENALTY = 30

def read_input_file(filename):
    """Read input file and generate the two strings using the insertion method."""
    with open(filename, 'r') as f:
        lines = [line.strip() for line in f.readlines()]

    idx = 0

    # Read first string
    base_string1 = lines[idx]
    idx += 1

    # Read insertion indices for first string until we hit a non-numeric or reach a new base string
    string1 = base_string1
    while idx < len(lines):
        try:
            insertion_point = int(lines[idx])
            # Insert a copy of the current string at the insertion point + 1
            string1 = string1[:insertion_point + 1] + string1 + string1[insertion_point + 1:]
            idx += 1
        except ValueError:
            # This is a base string for the second sequence
            break

    # Read second string
    base_string2 = lines[idx]
    idx += 1

    # Read insertion indices for second string
    string2 = base_string2
    while idx < len(lines):
        try:
            insertion_point = int(lines[idx])
            # Insert a copy of the current string at the insertion point + 1
            string2 = string2[:insertion_point + 1] + string2 + string2[insertion_point + 1:]
            idx += 1
        except ValueError:
            break

    return string1, string2

def get_mismatch_cost(char1, char2):
    """Get mismatch cost for two characters."""
    return MISMATCH_COSTS.get((char1, char2), float('inf'))

def compute_forward_dp(s1, s2):
    """
    Compute forward DP for s1 and s2.
    Returns the last row of the DP table (space-optimized).
    """
    m = len(s1)
    n = len(s2)

    # Use rolling arrays to save space
    prev = [i * GAP_PENALTY for i in range(n + 1)]
    curr = [0] * (n + 1)

    for i in range(1, m + 1):
        curr[0] = i * GAP_PENALTY
        for j in range(1, n + 1):
            mismatch_cost = get_mismatch_cost(s1[i - 1], s2[j - 1])
            curr[j] = min(
                prev[j - 1] + mismatch_cost,  # Match/mismatch
                prev[j] + GAP_PENALTY,         # Gap in s1
                curr[j - 1] + GAP_PENALTY      # Gap in s2
            )
        prev, curr = curr, prev

    return prev

def compute_backward_dp(s1, s2):
    """
    Compute backward DP for reversed s1 and s2.
    Returns the last row of the DP table (space-optimized).
    """
    m = len(s1)
    n = len(s2)

    # Reverse strings for backward computation
    s1 = s1[::-1]
    s2 = s2[::-1]

    # Use rolling arrays to save space
    prev = [i * GAP_PENALTY for i in range(n + 1)]
    curr = [0] * (n + 1)

    for i in range(1, m + 1):
        curr[0] = i * GAP_PENALTY
        for j in range(1, n + 1):
            mismatch_cost = get_mismatch_cost(s1[i - 1], s2[j - 1])
            curr[j] = min(
                prev[j - 1] + mismatch_cost,  # Match/mismatch
                prev[j] + GAP_PENALTY,         # Gap in s1
                curr[j - 1] + GAP_PENALTY      # Gap in s2
            )
        prev, curr = curr, prev

    return prev

def find_split_point(s1, s2):
    """
    Find the split point in s2 that gives the optimal alignment
    for dividing s1 in the middle.
    """
    m = len(s1)
    n = len(s2)
    mid = m // 2

    # Compute forward DP from start to mid
    forward = compute_forward_dp(s1[:mid], s2)

    # Compute backward DP from mid to end
    backward = compute_backward_dp(s1[mid:], s2)

    # Find the split point in s2 that minimizes cost
    min_cost = float('inf')
    split_point = 0
    for j in range(n + 1):
        cost = forward[j] + backward[n - j]
        if cost < min_cost:
            min_cost = cost
            split_point = j

    return split_point

def efficient_alignment(s1, s2):
    """
    Memory-efficient alignment using divide-and-conquer + DP.
    Time: O(mn), Space: O(m+n)

    This combines divide-and-conquer to find the optimal split points
    with basic DP for the actual alignment computation.
    """
    m = len(s1)
    n = len(s2)

    # Base case: use basic DP for small inputs
    if m <= 100 or n <= 100:
        return basic_alignment_dp(s1, s2)

    # Divide
    mid = m // 2

    # Find optimal split point
    split_point = find_split_point(s1, s2)

    # Recursively solve for the two subproblems
    _, align1_left, align2_left = efficient_alignment(s1[:mid], s2[:split_point])
    _, align1_right, align2_right = efficient_alignment(s1[mid:], s2[split_point:])

    # Combine results and compute total cost
    combined_align1 = align1_left + align1_right
    combined_align2 = align2_left + align2_right

    cost = compute_alignment_cost(combined_align1, combined_align2)

    return (cost, combined_align1, combined_align2)

def compute_alignment_cost(align1, align2):
    """Compute the cost of an alignment given the aligned strings."""
    cost = 0
    for c1, c2 in zip(align1, align2):
        if c1 == '_':
            cost += GAP_PENALTY
        elif c2 == '_':
            cost += GAP_PENALTY
        else:
            cost += get_mismatch_cost(c1, c2)
    return cost

def basic_alignment_dp(string1, string2):
    """
    Basic DP solution for sequence alignment.
    Used as base case in divide-and-conquer.
    Returns (cost, aligned_string1, aligned_string2)
    """
    m = len(string1)
    n = len(string2)

    # DP table
    dp = [[float('inf')] * (n + 1) for _ in range(m + 1)]

    # Base cases
    for i in range(m + 1):
        dp[i][0] = i * GAP_PENALTY
    for j in range(n + 1):
        dp[0][j] = j * GAP_PENALTY

    # Fill DP table
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = get_mismatch_cost(string1[i - 1], string2[j - 1])
            dp[i][j] = min(
                dp[i - 1][j - 1] + cost,       # Match/mismatch
                dp[i - 1][j] + GAP_PENALTY,    # Gap in string2
                dp[i][j - 1] + GAP_PENALTY     # Gap in string1
            )

    # Backtrack
    aligned1 = []
    aligned2 = []
    i, j = m, n

    while i > 0 or j > 0:
        if i == 0:
            aligned1.append('_')
            aligned2.append(string2[j - 1])
            j -= 1
        elif j == 0:
            aligned1.append(string1[i - 1])
            aligned2.append('_')
            i -= 1
        else:
            current_cost = dp[i][j]
            mismatch_cost = get_mismatch_cost(string1[i - 1], string2[j - 1])

            if dp[i - 1][j - 1] + mismatch_cost == current_cost:
                aligned1.append(string1[i - 1])
                aligned2.append(string2[j - 1])
                i -= 1
                j -= 1
            elif dp[i - 1][j] + GAP_PENALTY == current_cost:
                aligned1.append(string1[i - 1])
                aligned2.append('_')
                i -= 1
            else:
                aligned1.append('_')
                aligned2.append(string2[j - 1])
                j -= 1

    aligned1.reverse()
    aligned2.reverse()

    return (dp[m][n], ''.join(aligned1), ''.join(aligned2))

def get_cost_only(s1, s2):
    """Get only the cost without the alignment strings."""
    m = len(s1)
    n = len(s2)

    prev = [i * GAP_PENALTY for i in range(n + 1)]
    curr = [0] * (n + 1)

    for i in range(1, m + 1):
        curr[0] = i * GAP_PENALTY
        for j in range(1, n + 1):
            mismatch_cost = get_mismatch_cost(s1[i - 1], s2[j - 1])
            curr[j] = min(
                prev[j - 1] + mismatch_cost,
                prev[j] + GAP_PENALTY,
                curr[j - 1] + GAP_PENALTY
            )
        prev, curr = curr, prev

    return prev[n]

def get_memory_in_kb():
    """Get current process memory usage in KB."""
    process = psutil.Process()
    memory_info = process.memory_info()
    return memory_info.rss / 1024

def main():
    if len(sys.argv) != 3:
        print("Usage: python3 efficient.py <input_file> <output_file>")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2]

    # Measure time and memory
    start_time = time.time()
    start_memory = get_memory_in_kb()

    # Read input and generate strings
    string1, string2 = read_input_file(input_file)

    # Run efficient alignment
    cost, aligned1, aligned2 = efficient_alignment(string1, string2)

    # Measure end time and memory
    end_time = time.time()
    end_memory = get_memory_in_kb()

    total_time = (end_time - start_time) * 1000  # Convert to milliseconds
    total_memory = end_memory - start_memory  # Memory used in KB

    # Write output
    with open(output_file, 'w') as f:
        f.write(f"{int(cost)}\n")
        f.write(f"{aligned1}\n")
        f.write(f"{aligned2}\n")
        f.write(f"{total_time}\n")
        f.write(f"{total_memory}\n")

if __name__ == "__main__":
    main()
