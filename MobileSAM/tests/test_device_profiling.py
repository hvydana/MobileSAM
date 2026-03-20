"""
Device Profiling Test for MobileSAM
Benchmarks and profiles how much of the network runs on iGPU vs CPU

This test provides detailed profiling information including:
- Operator-level device placement (GPU vs CPU)
- Per-operator execution times
- Total GPU vs CPU execution time and percentage
- Layer-wise breakdown showing which operations run where
"""

import os
import sys
import time
import json
import numpy as np
import onnxruntime as ort
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
import re


class DeviceProfiler:
    """Profile device usage (GPU vs CPU) for ONNX model inference"""

    def __init__(self, model_path: str, provider_options: dict = None):
        """
        Initialize profiler with ONNX model

        Args:
            model_path: Path to ONNX model
            provider_options: Options for MIGraphX execution provider
        """
        self.model_path = model_path
        self.provider_options = provider_options or {}
        self.session = None
        self.profile_file = None

    def setup_session(self, enable_profiling: bool = True):
        """Setup ONNX Runtime session with profiling enabled"""

        # Check available providers
        available_providers = ort.get_available_providers()
        print(f"Available execution providers: {available_providers}")

        # Session options with profiling
        so = ort.SessionOptions()
        so.log_severity_level = 0
        so.log_verbosity_level = 1

        if enable_profiling:
            # Enable profiling
            so.enable_profiling = True
            profile_dir = Path("./profiling_results")
            profile_dir.mkdir(exist_ok=True)
            self.profile_file = str(profile_dir / "ort_profile.json")
            so.profile_file_prefix = str(profile_dir / "ort_profile")

        # Configure execution provider based on availability
        if "MIGraphXExecutionProvider" in available_providers:
            provider = [("MIGraphXExecutionProvider", self.provider_options)]
            os.environ["ORT_MIGRAPHX_DUMP_MODEL_OPS"] = "1"
            os.environ["MIGRAPHX_TRACE_MLIR"] = "1"
            print("Using MIGraphXExecutionProvider for AMD GPU acceleration")
        elif "ROCMExecutionProvider" in available_providers:
            provider = [("ROCMExecutionProvider", self.provider_options)]
            print("Using ROCMExecutionProvider for AMD GPU acceleration")
        elif "CUDAExecutionProvider" in available_providers:
            provider = [("CUDAExecutionProvider", self.provider_options)]
            print("Using CUDAExecutionProvider for NVIDIA GPU acceleration")
        else:
            provider = ["CPUExecutionProvider"]
            print("WARNING: No GPU execution provider available. Running on CPU only!")
            print("To enable GPU acceleration:")
            print("  - For AMD GPUs: Install ROCm and MIGraphX")
            print("  - For NVIDIA GPUs: Install CUDA and cuDNN")

        # Create session
        self.session = ort.InferenceSession(
            self.model_path,
            sess_options=so,
            providers=provider
        )

        actual_providers = self.session.get_providers()
        print(f"Session created with providers: {actual_providers}")

        if actual_providers[0] == "CPUExecutionProvider" and len(available_providers) > 1:
            print("WARNING: GPU provider was requested but session is using CPU!")
            print("This may indicate a configuration issue.")

    def generate_dummy_inputs(self, batch_size: int = 1) -> Dict[str, np.ndarray]:
        """Generate dummy inputs based on model input shapes"""
        dummy_inputs = {}

        for inp in self.session.get_inputs():
            # Handle dynamic shapes
            shape = [
                dim if isinstance(dim, int) and dim > 0 else batch_size
                for dim in inp.shape
            ]

            # Determine dtype
            dtype_map = {
                "tensor(float32)": np.float32,
                "tensor(float16)": np.float16,
                "tensor(int64)": np.int64,
                "tensor(int32)": np.int32,
                "tensor(bool)": np.bool_,
            }
            dtype = dtype_map.get(inp.type, np.float32)

            # Generate random input
            if dtype in [np.float32, np.float16]:
                dummy_inputs[inp.name] = np.random.randn(*shape).astype(dtype)
            elif dtype in [np.int64, np.int32]:
                dummy_inputs[inp.name] = np.random.randint(0, 10, size=shape).astype(dtype)
            else:
                dummy_inputs[inp.name] = np.random.randint(0, 2, size=shape).astype(dtype)

        return dummy_inputs

    def warmup(self, dummy_inputs: Dict[str, np.ndarray], iterations: int = 5):
        """Warmup the model with dummy inputs"""
        print(f"Warming up model ({iterations} iterations)...")
        for _ in range(iterations):
            self.session.run(None, dummy_inputs)
        print("Warmup complete")

    def benchmark(self, dummy_inputs: Dict[str, np.ndarray], iterations: int = 100) -> Dict:
        """Run benchmark and collect timing statistics"""
        print(f"\nRunning benchmark ({iterations} iterations)...")

        timings = []
        for i in range(iterations):
            start = time.perf_counter()
            self.session.run(None, dummy_inputs)
            end = time.perf_counter()
            timings.append((end - start) * 1000)  # Convert to ms

        timings = np.array(timings)

        stats = {
            "iterations": iterations,
            "mean_latency_ms": float(np.mean(timings)),
            "std_latency_ms": float(np.std(timings)),
            "min_latency_ms": float(np.min(timings)),
            "max_latency_ms": float(np.max(timings)),
            "median_latency_ms": float(np.median(timings)),
            "p95_latency_ms": float(np.percentile(timings, 95)),
            "p99_latency_ms": float(np.percentile(timings, 99)),
            "throughput_infs_per_sec": float(1000.0 / np.mean(timings)),
        }

        return stats

    def end_profiling(self):
        """End profiling and flush data to disk"""
        if self.session is not None:
            # Delete the session to flush profiling data
            del self.session
            self.session = None
            # Give it a moment to write the file
            time.sleep(0.5)

    def parse_onnx_profile(self) -> Dict:
        """Parse ONNX Runtime profiling JSON output"""

        # Find the most recent profile file
        profile_dir = Path("./profiling_results")
        if not profile_dir.exists():
            print("Warning: Profiling results directory not found")
            return {}

        profile_files = list(profile_dir.glob("ort_profile*.json"))

        if not profile_files:
            print("Warning: No profile file found")
            return {}

        # Get the most recent profile file
        profile_file = max(profile_files, key=lambda p: p.stat().st_mtime)
        print(f"Parsing profile file: {profile_file}")

        # Check if file is not empty
        if profile_file.stat().st_size == 0:
            print("Warning: Profile file is empty (profiling data not yet written)")
            return {}

        try:
            with open(profile_file, 'r') as f:
                profile_data = json.load(f)
        except json.JSONDecodeError as e:
            print(f"Warning: Failed to parse profile file: {e}")
            return {}

        # Extract operator-level information
        operator_stats = defaultdict(lambda: {"count": 0, "total_time_us": 0, "device": "unknown"})
        gpu_time_us = 0
        cpu_time_us = 0

        for event in profile_data:
            if event.get("cat") == "Node":
                op_name = event.get("name", "unknown")
                duration_us = event.get("dur", 0)
                args = event.get("args", {})
                provider = args.get("provider", "unknown")

                # Categorize by device
                if "MIGraphX" in provider or "ROCM" in provider or "CUDA" in provider:
                    device = "GPU"
                    gpu_time_us += duration_us
                else:
                    device = "CPU"
                    cpu_time_us += duration_us

                # Extract operator type (e.g., "Conv", "Add", etc.)
                op_type = op_name.split("_")[0] if "_" in op_name else op_name

                operator_stats[op_type]["count"] += 1
                operator_stats[op_type]["total_time_us"] += duration_us
                operator_stats[op_type]["device"] = device

        total_time_us = gpu_time_us + cpu_time_us

        device_breakdown = {
            "gpu_time_ms": gpu_time_us / 1000.0,
            "cpu_time_ms": cpu_time_us / 1000.0,
            "total_time_ms": total_time_us / 1000.0,
            "gpu_percentage": (gpu_time_us / total_time_us * 100) if total_time_us > 0 else 0,
            "cpu_percentage": (cpu_time_us / total_time_us * 100) if total_time_us > 0 else 0,
        }

        # Sort operators by total time
        sorted_ops = sorted(
            operator_stats.items(),
            key=lambda x: x[1]["total_time_us"],
            reverse=True
        )

        operator_breakdown = []
        for op_type, stats in sorted_ops:
            operator_breakdown.append({
                "operator": op_type,
                "device": stats["device"],
                "count": stats["count"],
                "total_time_ms": stats["total_time_us"] / 1000.0,
                "avg_time_ms": stats["total_time_us"] / 1000.0 / stats["count"],
                "percentage": (stats["total_time_us"] / total_time_us * 100) if total_time_us > 0 else 0,
            })

        return {
            "device_breakdown": device_breakdown,
            "operator_breakdown": operator_breakdown,
            "profile_file": str(profile_file),
        }

    def parse_migraphx_ops_log(self) -> Dict:
        """Parse MIGraphX operator dump log to see which ops run on GPU vs CPU"""

        # The ORT_MIGRAPHX_DUMP_MODEL_OPS creates a log showing which ops are compiled by MIGraphX
        # This appears in stdout/stderr, so we'll capture it during session creation

        migraphx_ops = {
            "total_ops": 0,
            "migraphx_ops": 0,
            "cpu_ops": 0,
            "unsupported_ops": []
        }

        # Note: In a real scenario, you'd parse the actual log output
        # For now, we'll use the session's provider information

        # Get session metadata
        metadata = self.session.get_modelmeta()

        return migraphx_ops

    def print_report(self, benchmark_stats: Dict, profile_stats: Dict):
        """Print a formatted profiling report"""

        # Determine execution provider from session
        actual_provider = "CPU"
        if self.session:
            providers = self.session.get_providers()
            if providers:
                actual_provider = providers[0]

        print("\n" + "="*80)
        print(f"DEVICE PROFILING REPORT - MobileSAM")
        print(f"Execution Provider: {actual_provider}")
        print("="*80)

        print("\n--- BENCHMARK STATISTICS ---")
        print(f"Iterations:          {benchmark_stats['iterations']}")
        print(f"Mean Latency:        {benchmark_stats['mean_latency_ms']:.2f} ms")
        print(f"Std Deviation:       {benchmark_stats['std_latency_ms']:.2f} ms")
        print(f"Min Latency:         {benchmark_stats['min_latency_ms']:.2f} ms")
        print(f"Max Latency:         {benchmark_stats['max_latency_ms']:.2f} ms")
        print(f"Median Latency:      {benchmark_stats['median_latency_ms']:.2f} ms")
        print(f"P95 Latency:         {benchmark_stats['p95_latency_ms']:.2f} ms")
        print(f"P99 Latency:         {benchmark_stats['p99_latency_ms']:.2f} ms")
        print(f"Throughput:          {benchmark_stats['throughput_infs_per_sec']:.2f} inferences/sec")

        if not profile_stats:
            print("\n--- PROFILING DATA ---")
            print("No operator-level profiling data available.")
            print("(Profile file may not have been written yet)")
            print("\n" + "="*80)
            return

        device_breakdown = profile_stats.get("device_breakdown", {})

        print("\n--- DEVICE BREAKDOWN ---")
        print(f"GPU Time:            {device_breakdown.get('gpu_time_ms', 0):.2f} ms ({device_breakdown.get('gpu_percentage', 0):.1f}%)")
        print(f"CPU Time:            {device_breakdown.get('cpu_time_ms', 0):.2f} ms ({device_breakdown.get('cpu_percentage', 0):.1f}%)")
        print(f"Total Profiled Time: {device_breakdown.get('total_time_ms', 0):.2f} ms")

        print("\n--- TOP 20 OPERATORS BY EXECUTION TIME ---")
        print(f"{'Operator':<30} {'Device':<8} {'Count':<8} {'Total (ms)':<12} {'Avg (ms)':<12} {'%':<8}")
        print("-" * 90)

        operator_breakdown = profile_stats.get("operator_breakdown", [])
        for op in operator_breakdown[:20]:
            print(f"{op['operator']:<30} {op['device']:<8} {op['count']:<8} "
                  f"{op['total_time_ms']:<12.3f} {op['avg_time_ms']:<12.3f} {op['percentage']:<8.2f}")

        print("\n--- SUMMARY ---")

        # Count GPU vs CPU operators
        gpu_ops = [op for op in operator_breakdown if op['device'] == 'GPU']
        cpu_ops = [op for op in operator_breakdown if op['device'] == 'CPU']

        print(f"Total Operator Types:  {len(operator_breakdown)}")
        print(f"GPU Operator Types:    {len(gpu_ops)}")
        print(f"CPU Operator Types:    {len(cpu_ops)}")

        total_gpu_ops = sum(op['count'] for op in gpu_ops)
        total_cpu_ops = sum(op['count'] for op in cpu_ops)

        print(f"\nTotal GPU Operations:  {total_gpu_ops}")
        print(f"Total CPU Operations:  {total_cpu_ops}")

        if gpu_ops:
            print(f"\nTop 5 GPU Operations:")
            for op in gpu_ops[:5]:
                print(f"  - {op['operator']}: {op['count']} ops, {op['total_time_ms']:.2f} ms")

        if cpu_ops:
            print(f"\nTop 5 CPU Operations:")
            for op in cpu_ops[:5]:
                print(f"  - {op['operator']}: {op['count']} ops, {op['total_time_ms']:.2f} ms")

        print("\n" + "="*80)

    def save_results(self, benchmark_stats: Dict, profile_stats: Dict, output_file: str, execution_provider: str = "Unknown"):
        """Save profiling results to JSON file"""

        results = {
            "model_path": self.model_path,
            "execution_provider": execution_provider,
            "provider_options": self.provider_options,
            "benchmark_statistics": benchmark_stats,
            "profiling_statistics": profile_stats,
        }

        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"\nResults saved to: {output_file}")


def run_device_profiling_test(
    model_path: str,
    iterations: int = 100,
    warmup_iterations: int = 5,
    provider_options: dict = None,
    output_file: str = "device_profiling_results.json"
):
    """
    Run complete device profiling test

    Args:
        model_path: Path to ONNX model
        iterations: Number of benchmark iterations
        warmup_iterations: Number of warmup iterations
        provider_options: MIGraphX provider options (e.g., fp16, int8 quantization)
        output_file: Path to save results JSON
    """

    print(f"\n{'='*80}")
    print(f"Starting Device Profiling Test")
    print(f"{'='*80}")
    print(f"Model: {model_path}")
    print(f"Provider Options: {provider_options}")
    print(f"Warmup Iterations: {warmup_iterations}")
    print(f"Benchmark Iterations: {iterations}")
    print(f"{'='*80}\n")

    # Initialize profiler
    profiler = DeviceProfiler(model_path, provider_options)

    # Setup session with profiling
    profiler.setup_session(enable_profiling=True)

    # Get execution provider info
    execution_provider = profiler.session.get_providers()[0] if profiler.session else "Unknown"

    # Generate dummy inputs
    dummy_inputs = profiler.generate_dummy_inputs()

    print("\nInput Shapes:")
    for name, arr in dummy_inputs.items():
        print(f"  {name}: {arr.shape} ({arr.dtype})")

    # Warmup
    profiler.warmup(dummy_inputs, iterations=warmup_iterations)

    # Benchmark
    benchmark_stats = profiler.benchmark(dummy_inputs, iterations=iterations)

    # End profiling and flush data to disk
    print("\nEnding profiling session...")
    profiler.end_profiling()

    # Parse profiling data
    print("Parsing profiling data...")
    profile_stats = profiler.parse_onnx_profile()

    # Print report
    profiler.print_report(benchmark_stats, profile_stats)

    # Save results
    profiler.save_results(benchmark_stats, profile_stats, output_file, execution_provider)

    return benchmark_stats, profile_stats


def test_all_precision_modes(model_path: str, iterations: int = 100):
    """Test all precision modes and compare device usage"""

    precision_configs = [
        {"name": "fp32", "options": {}},
        {"name": "fp16", "options": {"migraphx_fp16_enable": 1}},
        {"name": "bf16", "options": {"migraphx_bf16_enable": 1}},
        {"name": "int8", "options": {
            "migraphx_int8_enable": 1,
            "migraphx_int8_use_native_calibration_table": 1
        }},
    ]

    all_results = {}

    for config in precision_configs:
        print(f"\n\n{'#'*80}")
        print(f"# Testing {config['name'].upper()} Precision")
        print(f"{'#'*80}")

        output_file = f"device_profiling_{config['name']}.json"

        benchmark_stats, profile_stats = run_device_profiling_test(
            model_path=model_path,
            iterations=iterations,
            provider_options=config['options'],
            output_file=output_file
        )

        all_results[config['name']] = {
            "benchmark": benchmark_stats,
            "profiling": profile_stats
        }

    # Print comparison
    print("\n\n" + "="*80)
    print("PRECISION MODE COMPARISON")
    print("="*80)

    print(f"\n{'Mode':<10} {'Latency (ms)':<15} {'Throughput':<15} {'GPU %':<10} {'CPU %':<10}")
    print("-" * 70)

    for mode, results in all_results.items():
        latency = results['benchmark']['mean_latency_ms']
        throughput = results['benchmark']['throughput_infs_per_sec']
        gpu_pct = results['profiling'].get('device_breakdown', {}).get('gpu_percentage', 0)
        cpu_pct = results['profiling'].get('device_breakdown', {}).get('cpu_percentage', 0)

        print(f"{mode:<10} {latency:<15.2f} {throughput:<15.2f} {gpu_pct:<10.1f} {cpu_pct:<10.1f}")

    # Save comparison
    with open("device_profiling_comparison.json", 'w') as f:
        json.dump(all_results, f, indent=2)

    print("\nComparison saved to: device_profiling_comparison.json")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Profile MobileSAM device usage (GPU vs CPU)")
    parser.add_argument("--model", type=str, required=True, help="Path to ONNX model")
    parser.add_argument("-n", "--iterations", type=int, default=100, help="Benchmark iterations")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations")
    parser.add_argument("--all-precision", action="store_true", help="Test all precision modes")
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 quantization")
    parser.add_argument("--bf16", action="store_true", help="Enable BF16 quantization")
    parser.add_argument("--int8", action="store_true", help="Enable INT8 quantization")
    parser.add_argument("-o", "--output", type=str, default="device_profiling_results.json",
                        help="Output file path")

    args = parser.parse_args()

    # Check if model exists
    if not os.path.exists(args.model):
        print(f"Error: Model file not found at {args.model}")
        sys.exit(1)

    # Run tests
    if args.all_precision:
        test_all_precision_modes(args.model, args.iterations)
    else:
        # Build provider options
        provider_options = {}
        if args.fp16:
            provider_options["migraphx_fp16_enable"] = 1
        elif args.bf16:
            provider_options["migraphx_bf16_enable"] = 1
        elif args.int8:
            provider_options["migraphx_int8_enable"] = 1
            provider_options["migraphx_int8_use_native_calibration_table"] = 1

        run_device_profiling_test(
            model_path=args.model,
            iterations=args.iterations,
            warmup_iterations=args.warmup,
            provider_options=provider_options,
            output_file=args.output
        )
