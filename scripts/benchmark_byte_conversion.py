import time
import random
import sys
from inspect_perfect_cache_usage.hook import _get_trie_key
import tqdm

# Test data - lists of integers of varying sizes
test_cases = [
    ([random.randint(0, 200019) for _ in range(10000)], "Small (10k ints)"),
    ([random.randint(0, 200019) for _ in range(100000)], "Medium (100k ints)"),
    ([random.randint(0, 200019) for _ in range(1000000)], "Large (1M ints)"),
]

# Benchmark each test case
for int_list, description in test_cases:
    print(f"\nBenchmarking {description}...")

    # Warm-up run
    _get_trie_key(int_list)

    # Actual benchmark
    start = time.time()
    iterations = (
        10000 if len(int_list) <= 100 else (1000 if len(int_list) <= 1000 else 100)
    )

    for _ in tqdm.tqdm(list(range(iterations))):
        result = _get_trie_key(int_list)

    total_time = time.time() - start
    avg_time = total_time / iterations

    print(f"Average time per call: {avg_time * 1000:.4f} ms")
    print(f"Rate: {iterations / total_time:,.0f} calls/second")
    print(f"Result length: {len(result)} chars")
    print(f"Sample result: {result[:20]}{'...' if len(result) > 20 else ''}")

# Memory usage test with a large dataset
print("\n" + "=" * 50)
print("Memory usage test with 1M conversions...")

large_data = [[random.randint(0, 200019) for _ in range(50)] for _ in range(20000)]

start = time.time()
results = [_get_trie_key(int_list) for int_list in large_data]
conversion_time = time.time() - start

print(f"Converted {len(large_data)} lists in {conversion_time:.4f} seconds")
print(f"Rate: {len(large_data) / conversion_time:,.0f} lists/second")

# Memory analysis
total_chars = sum(len(result) for result in results)
sample_size = sys.getsizeof("".join(results[:100]))
print(f"Total characters generated: {total_chars:,}")
print(f"Sample memory usage (100 strings): {sample_size / (1024):.1f} KB")
