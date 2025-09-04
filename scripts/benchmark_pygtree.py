#!/usr/bin/env python3
"""
Benchmark script for pygtrie library
Tests memory usage and speed for inserting a SINGLE key that is a vector of 1 million integers

Requirements:
    pip install pygtrie
"""

import time
import random
import tracemalloc
import gc
from typing import List
import pygtrie


def format_bytes(bytes_value: float) -> str:
    """Format bytes into human-readable format"""
    for unit in ["B", "KB", "MB", "GB"]:
        if bytes_value < 1024.0:
            return f"{bytes_value:.2f} {unit}"
        bytes_value /= 1024.0
    return f"{bytes_value:.2f} TB"


def generate_key_vector(n: int = 1_000_000, max_val: int = 200_000) -> List[int]:
    """Generate a vector of n random integers in range [0, max_val]"""
    print(f"Generating vector of {n:,} random integers in range [0, {max_val:,}]...")
    vector = [random.randint(0, max_val) for _ in range(n)]
    print(f"Generated vector with {n:,} integers")
    print(f"First 10 elements: {vector[:10]}")
    print(f"Last 10 elements: {vector[-10:]}")
    return vector


def benchmark_insertion(key_vector: List[int]) -> None:
    """
    Benchmark the insertion of a single key (vector of integers) into a pygtrie Trie
    """
    print("\n" + "=" * 50)
    print("BENCHMARK: Single Key Insertion (1M integers)")
    print("=" * 50)

    # Force garbage collection before starting
    gc.collect()

    # Convert to tuple (pygtrie supports sequences as keys)
    print("\nConverting vector to tuple key...")
    key_tuple = tuple(key_vector)
    print(f"Key length: {len(key_tuple):,} integers")

    # Start memory tracking
    tracemalloc.start()
    snapshot_before = tracemalloc.take_snapshot()

    # Create trie and insert the single key
    print("\nInserting single key into trie...")
    trie = pygtrie.Trie()

    start_time = time.perf_counter()
    trie[key_tuple] = "value"
    end_time = time.perf_counter()

    # Calculate memory usage
    snapshot_after = tracemalloc.take_snapshot()
    stats = snapshot_after.compare_to(snapshot_before, "lineno")
    memory_used = sum(stat.size_diff for stat in stats if stat.size_diff > 0)
    tracemalloc.stop()

    time_taken = end_time - start_time

    # Display results
    print("\n" + "=" * 50)
    print("RESULTS")
    print("=" * 50)
    print(f"Time taken: {time_taken:.4f} seconds")
    print(f"Memory used: {format_bytes(memory_used)}")
    print(f"Memory per integer in key: {memory_used / len(key_vector):.2f} bytes")
    print(f"Trie now contains {len(trie)} key(s)")


def main():
    print("PyGTrie Single Key Benchmark")
    print("Testing insertion of a single key with 1 million integers")
    print("=" * 50)

    # Set random seed for reproducibility
    random.seed(42)

    # Generate test data
    key_vector = generate_key_vector(n=1000, max_val=200_000)
    benchmark_insertion(key_vector)
    key_vector = generate_key_vector(n=10_000, max_val=200_000)
    benchmark_insertion(key_vector)
    key_vector = generate_key_vector(n=100_000, max_val=200_000)
    benchmark_insertion(key_vector)
    # Run benchmark


if __name__ == "__main__":
    main()
