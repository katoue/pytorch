"""
Performance benchmark for SymInt copy optimization.

Tests the optimized copy constructor and assignment operator to verify
performance improvements from avoiding temporary allocation.
"""

import torch
import time
from typing import Callable, List
import statistics


def benchmark_symint_copies(num_iterations: int = 100000) -> dict:
    """Benchmark SymInt copy operations."""
    results = {}

    # Test 1: Copy constructor with symbolic SymInt
    print("=" * 60)
    print("Test 1: SymInt Copy Constructor (Symbolic)")
    print("=" * 60)

    sym_int = torch.SymInt(torch.SymNode(0))  # Create symbolic SymInt
    times = []

    for _ in range(10):  # Warm up
        _ = torch.SymInt(sym_int)

    for _ in range(num_iterations):
        start = time.perf_counter()
        _ = torch.SymInt(sym_int)
        times.append(time.perf_counter() - start)

    avg_time = statistics.mean(times) * 1e6  # Convert to microseconds
    std_dev = statistics.stdev(times) * 1e6
    results['copy_constructor_symbolic'] = {
        'avg_ns': avg_time * 1000,
        'std_dev_ns': std_dev * 1000,
        'iterations': num_iterations
    }
    print(f"  Average: {avg_time:.3f} µs")
    print(f"  Std Dev: {std_dev:.3f} µs")
    print(f"  Iterations: {num_iterations}")

    # Test 2: Copy assignment with symbolic SymInt
    print("\n" + "=" * 60)
    print("Test 2: SymInt Copy Assignment (Symbolic)")
    print("=" * 60)

    times = []
    for _ in range(10):  # Warm up
        a = torch.SymInt(sym_int)
        b = torch.SymInt(0)
        b = a

    for _ in range(num_iterations):
        a = torch.SymInt(sym_int)
        b = torch.SymInt(0)
        start = time.perf_counter()
        b = a
        times.append(time.perf_counter() - start)

    avg_time = statistics.mean(times) * 1e6
    std_dev = statistics.stdev(times) * 1e6
    results['copy_assignment_symbolic'] = {
        'avg_ns': avg_time * 1000,
        'std_dev_ns': std_dev * 1000,
        'iterations': num_iterations
    }
    print(f"  Average: {avg_time:.3f} µs")
    print(f"  Std Dev: {std_dev:.3f} µs")
    print(f"  Iterations: {num_iterations}")

    # Test 3: Copy constructor with inline SymInt (non-symbolic)
    print("\n" + "=" * 60)
    print("Test 3: SymInt Copy Constructor (Inline/Non-symbolic)")
    print("=" * 60)

    inline_int = torch.SymInt(42)
    times = []

    for _ in range(10):  # Warm up
        _ = torch.SymInt(inline_int)

    for _ in range(num_iterations):
        start = time.perf_counter()
        _ = torch.SymInt(inline_int)
        times.append(time.perf_counter() - start)

    avg_time = statistics.mean(times) * 1e6
    std_dev = statistics.stdev(times) * 1e6
    results['copy_constructor_inline'] = {
        'avg_ns': avg_time * 1000,
        'std_dev_ns': std_dev * 1000,
        'iterations': num_iterations
    }
    print(f"  Average: {avg_time:.3f} µs")
    print(f"  Std Dev: {std_dev:.3f} µs")
    print(f"  Iterations: {num_iterations}")

    return results


def benchmark_shape_computation(num_iterations: int = 10000) -> dict:
    """Benchmark symbolic shape computation (realistic workload)."""
    results = {}

    print("\n" + "=" * 60)
    print("Test 4: Shape Computation with Symbolic Dims")
    print("=" * 60)

    # Create symbolic dimensions
    sym_dim = torch.SymInt(torch.SymNode(0))
    times = []

    for _ in range(10):  # Warm up
        shapes = [sym_dim for _ in range(10)]
        result = shapes[0]
        for s in shapes[1:]:
            result = result * s

    for _ in range(num_iterations):
        start = time.perf_counter()

        # Simulate shape computation with multiple copies
        shapes = [sym_dim for _ in range(10)]
        result = shapes[0]
        for s in shapes[1:]:
            result = result * s

        times.append(time.perf_counter() - start)

    avg_time = statistics.mean(times) * 1e6
    std_dev = statistics.stdev(times) * 1e6
    results['shape_computation'] = {
        'avg_ns': avg_time * 1000,
        'std_dev_ns': std_dev * 1000,
        'iterations': num_iterations
    }
    print(f"  Average: {avg_time:.3f} µs")
    print(f"  Std Dev: {std_dev:.3f} µs")
    print(f"  Iterations: {num_iterations}")

    return results


def main():
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║  SymInt Copy Optimization Performance Benchmark        ║")
    print("╚" + "=" * 58 + "╝")
    print()

    symint_results = benchmark_symint_copies(num_iterations=100000)
    shape_results = benchmark_shape_computation(num_iterations=10000)

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("\nSymInt Operations:")
    for test_name, metrics in symint_results.items():
        print(f"  {test_name}:")
        print(f"    Avg:    {metrics['avg_ns']:.1f} ns")
        print(f"    StdDev: {metrics['std_dev_ns']:.1f} ns")

    print("\nShape Computation:")
    for test_name, metrics in shape_results.items():
        print(f"  {test_name}:")
        print(f"    Avg:    {metrics['avg_ns']:.1f} ns")
        print(f"    StdDev: {metrics['std_dev_ns']:.1f} ns")

    print("\n" + "=" * 60)
    print("Note: These benchmarks measure the optimized implementation.")
    print("To see the improvement, compare against the original code.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
