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

def basic_alignment(string1, string2):
    """
    Basic DP solution for sequence alignment.
    Time: O(mn), Space: O(mn)
    """
    m = len(string1)
    n = len(string2)

    # DP table: dp[i][j] = minimum cost to align string1[0:i] with string2[0:j]
    dp = [[float('inf')] * (n + 1) for _ in range(m + 1)]

    # Base cases
    for i in range(m + 1):
        dp[i][0] = i * GAP_PENALTY
    for j in range(n + 1):
        dp[0][j] = j * GAP_PENALTY

    # Fill DP table
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            # Option 1: Match/mismatch
            cost = get_mismatch_cost(string1[i - 1], string2[j - 1])
            dp[i][j] = min(dp[i][j], dp[i - 1][j - 1] + cost)

            # Option 2: Gap in string2
            dp[i][j] = min(dp[i][j], dp[i - 1][j] + GAP_PENALTY)

            # Option 3: Gap in string1
            dp[i][j] = min(dp[i][j], dp[i][j - 1] + GAP_PENALTY)

    # Backtrack to find the alignment
    aligned1 = []
    aligned2 = []
    i, j = m, n

    while i > 0 or j > 0:
        if i == 0:
            # Only string2 left, add gaps for string1
            aligned1.append('_')
            aligned2.append(string2[j - 1])
            j -= 1
        elif j == 0:
            # Only string1 left, add gaps for string2
            aligned1.append(string1[i - 1])
            aligned2.append('_')
            i -= 1
        else:
            # Check which direction we came from
            current_cost = dp[i][j]
            mismatch_cost = get_mismatch_cost(string1[i - 1], string2[j - 1])

            # Check if we came from diagonal (match/mismatch)
            if dp[i - 1][j - 1] + mismatch_cost == current_cost:
                aligned1.append(string1[i - 1])
                aligned2.append(string2[j - 1])
                i -= 1
                j -= 1
            # Check if we came from top (gap in string1)
            elif dp[i - 1][j] + GAP_PENALTY == current_cost:
                aligned1.append(string1[i - 1])
                aligned2.append('_')
                i -= 1
            # We came from left (gap in string2)
            else:
                aligned1.append('_')
                aligned2.append(string2[j - 1])
                j -= 1

    # Reverse to get correct order
    aligned1.reverse()
    aligned2.reverse()

    return dp[m][n], ''.join(aligned1), ''.join(aligned2)

def get_memory_in_kb():
    """Get current process memory usage in KB."""
    process = psutil.Process()
    memory_info = process.memory_info()
    return memory_info.rss / 1024

def main():
    if len(sys.argv) != 3:
        print("Usage: python3 basic.py <input_file> <output_file>")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2]

    # Measure time and memory
    start_time = time.time()
    start_memory = get_memory_in_kb()

    # Read input and generate strings
    string1, string2 = read_input_file(input_file)

    # Run alignment
    cost, aligned1, aligned2 = basic_alignment(string1, string2)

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
