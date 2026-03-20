#!/usr/bin/env python3
"""
MIGraphX Driver Profiling - Direct GPU profiling using migraphx-driver
Shows operator-level GPU vs CPU execution breakdown

This bypasses ONNXRuntime and uses MIGraphX directly for accurate GPU profiling.
"""

import subprocess
import re
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import argparse


def run_migraphx_benchmark(
    model_path: str,
    iterations: int = 100,
    precision_flags: List[str] = None
) -> Dict:
    """Run migraphx-driver perf and capture output"""

    cmd = ["/opt/rocm/bin/migraphx-driver", "perf", "--onnx", model_path, "-n", str(iterations)]

    if precision_flags:
        cmd.extend(precision_flags)

    print(f"Running: {' '.join(cmd)}")
    print("Compiling model... (this may take a minute)")

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=600
    )

    if result.returncode != 0:
        print(f"Error running migraphx-driver: {result.stderr}")
        sys.exit(1)

    return result.stdout


def parse_migraphx_output(output: str) -> Dict:
    """Parse migraphx-driver output to extract performance metrics"""

    results = {
        "compilation": {},
        "operators": [],
        "summary": {},
        "performance": {},
        "device_breakdown": {}
    }

    # Extract operator-level timings
    operator_pattern = r'^(@\d+|main:#output_\d+) = (.+?): ([\d.]+)ms, (\d+)%'
    for line in output.split('\n'):
        match = re.match(operator_pattern, line)
        if match:
            var_name = match.group(1)
            operation = match.group(2)
            time_ms = float(match.group(3))
            percent = int(match.group(4))

            # Parse operation type
            op_type = operation.split('[')[0] if '[' in operation else operation.split('(')[0]

            # Determine device (GPU operations have specific prefixes)
            device = "GPU" if any(prefix in op_type for prefix in [
                "gpu::", "hip::"
            ]) else "CPU"

            results["operators"].append({
                "variable": var_name,
                "operation": op_type,
                "full_operation": operation,
                "time_ms": time_ms,
                "percent": percent,
                "device": device
            })

    # Extract summary statistics
    summary_pattern = r'^([^:]+): ([\d.]+)ms / (\d+) = ([\d.]+)ms, (\d+)%'
    in_summary = False
    for line in output.split('\n'):
        if line.startswith('Summary:'):
            in_summary = True
            continue

        if in_summary:
            match = re.match(summary_pattern, line)
            if match:
                op_type = match.group(1)
                total_time = float(match.group(2))
                count = int(match.group(3))
                avg_time = float(match.group(4))
                percent = int(match.group(5))

                results["summary"][op_type] = {
                    "total_time_ms": total_time,
                    "count": count,
                    "avg_time_ms": avg_time,
                    "percent": percent
                }

    # Extract performance metrics
    perf_lines = output.split('\n')
    for i, line in enumerate(perf_lines):
        if line.startswith('Rate:'):
            rate_match = re.search(r'([\d.]+) inferences/sec', line)
            if rate_match:
                results["performance"]["throughput"] = float(rate_match.group(1))

        if line.startswith('Total time:'):
            time_match = re.search(
                r'([\d.]+)ms \(Min: ([\d.]+)ms, Max: ([\d.]+)ms, Mean: ([\d.]+)ms, Median: ([\d.]+)ms\)',
                line
            )
            if time_match:
                results["performance"]["total_time_ms"] = float(time_match.group(1))
                results["performance"]["min_time_ms"] = float(time_match.group(2))
                results["performance"]["max_time_ms"] = float(time_match.group(3))
                results["performance"]["mean_time_ms"] = float(time_match.group(4))
                results["performance"]["median_time_ms"] = float(time_match.group(5))

        if line.startswith('Percentiles'):
            pct_match = re.search(r'\(([\d.]+)ms, ([\d.]+)ms, ([\d.]+)ms\)', line)
            if pct_match:
                results["performance"]["p90_ms"] = float(pct_match.group(1))
                results["performance"]["p95_ms"] = float(pct_match.group(2))
                results["performance"]["p99_ms"] = float(pct_match.group(3))

    # Calculate GPU vs CPU breakdown
    gpu_ops = [op for op in results["operators"] if op["device"] == "GPU"]
    cpu_ops = [op for op in results["operators"] if op["device"] == "CPU"]

    gpu_time = sum(op["time_ms"] for op in gpu_ops)
    cpu_time = sum(op["time_ms"] for op in cpu_ops)
    total_time = gpu_time + cpu_time

    results["device_breakdown"] = {
        "gpu_time_ms": gpu_time,
        "cpu_time_ms": cpu_time,
        "total_time_ms": total_time,
        "gpu_percentage": (gpu_time / total_time * 100) if total_time > 0 else 0,
        "cpu_percentage": (cpu_time / total_time * 100) if total_time > 0 else 0,
        "gpu_op_count": len(gpu_ops),
        "cpu_op_count": len(cpu_ops),
        "total_op_count": len(results["operators"])
    }

    return results


def print_profiling_report(results: Dict, model_path: str):
    """Print formatted profiling report"""

    print("\n" + "="*80)
    print("MIGRAPHX DEVICE PROFILING REPORT")
    print("="*80)
    print(f"Model: {model_path}")
    print()

    # Performance metrics
    if results["performance"]:
        perf = results["performance"]
        print("--- PERFORMANCE METRICS ---")
        print(f"Throughput:     {perf.get('throughput', 0):.2f} inferences/sec")
        print(f"Mean Latency:   {perf.get('mean_time_ms', 0):.2f} ms")
        print(f"Median Latency: {perf.get('median_time_ms', 0):.2f} ms")
        print(f"Min Latency:    {perf.get('min_time_ms', 0):.2f} ms")
        print(f"Max Latency:    {perf.get('max_time_ms', 0):.2f} ms")
        print(f"P90 Latency:    {perf.get('p90_ms', 0):.2f} ms")
        print(f"P95 Latency:    {perf.get('p95_ms', 0):.2f} ms")
        print(f"P99 Latency:    {perf.get('p99_ms', 0):.2f} ms")
        print()

    # Device breakdown
    dev = results["device_breakdown"]
    print("--- DEVICE EXECUTION BREAKDOWN ---")
    print(f"GPU Time:       {dev['gpu_time_ms']:.2f} ms ({dev['gpu_percentage']:.1f}%)")
    print(f"CPU Time:       {dev['cpu_time_ms']:.2f} ms ({dev['cpu_percentage']:.1f}%)")
    print(f"Total Time:     {dev['total_time_ms']:.2f} ms")
    print()
    print(f"GPU Operations: {dev['gpu_op_count']} ({dev['gpu_op_count']/dev['total_op_count']*100:.1f}%)")
    print(f"CPU Operations: {dev['cpu_op_count']} ({dev['cpu_op_count']/dev['total_op_count']*100:.1f}%)")
    print(f"Total Operations: {dev['total_op_count']}")
    print()

    # Top operations by time
    print("--- TOP 20 OPERATIONS BY TIME ---")
    sorted_ops = sorted(results["operators"], key=lambda x: x["time_ms"], reverse=True)[:20]
    print(f"{'Operation':<50} {'Device':<8} {'Time (ms)':<12} {'%':<6}")
    print("-" * 80)
    for op in sorted_ops:
        op_name = op["operation"][:48]
        print(f"{op_name:<50} {op['device']:<8} {op['time_ms']:<12.4f} {op['percent']:<6}")
    print()

    # Summary by operation type
    if results["summary"]:
        print("--- OPERATION TYPE SUMMARY ---")
        sorted_summary = sorted(
            results["summary"].items(),
            key=lambda x: x[1]["total_time_ms"],
            reverse=True
        )[:15]

        print(f"{'Operation Type':<60} {'Count':<8} {'Total (ms)':<12} {'%':<6}")
        print("-" * 90)
        for op_type, stats in sorted_summary:
            op_type_short = op_type[:58]
            print(f"{op_type_short:<60} {stats['count']:<8} {stats['total_time_ms']:<12.3f} {stats['percent']:<6}")

    print("\n" + "="*80)


def main():
    parser = argparse.ArgumentParser(
        description="Profile MobileSAM using MIGraphX driver - shows GPU vs CPU execution"
    )
    parser.add_argument("--model", type=str, required=True, help="Path to ONNX model")
    parser.add_argument("-n", "--iterations", type=int, default=100, help="Number of iterations")
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 mode")
    parser.add_argument("--bf16", action="store_true", help="Enable BF16 mode")
    parser.add_argument("--int8", action="store_true", help="Enable INT8 mode")
    parser.add_argument("-o", "--output", type=str, help="Output JSON file")

    args = parser.parse_args()

    # Build precision flags
    precision_flags = []
    if args.fp16:
        precision_flags.append("--fp16")
    elif args.bf16:
        # Note: MIGraphX may not support --bf16 flag, check documentation
        print("Warning: BF16 support may be limited in migraphx-driver")
    elif args.int8:
        precision_flags.append("--int8")

    # Run benchmark
    output = run_migraphx_benchmark(args.model, args.iterations, precision_flags)

    # Parse results
    results = parse_migraphx_output(output)
    results["model_path"] = args.model
    results["iterations"] = args.iterations
    results["precision_flags"] = precision_flags

    # Print report
    print_profiling_report(results, args.model)

    # Save to file if requested
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {args.output}")

    # Return exit code based on GPU usage
    gpu_pct = results["device_breakdown"]["gpu_percentage"]
    if gpu_pct < 50:
        print(f"\nWARNING: Only {gpu_pct:.1f}% of operations running on GPU!")
        return 1
    else:
        print(f"\n✓ GPU is being utilized effectively ({gpu_pct:.1f}% of execution time)")
        return 0


if __name__ == "__main__":
    sys.exit(main())
