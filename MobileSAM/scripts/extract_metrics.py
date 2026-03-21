#!/usr/bin/env python3
"""
MobileSAM Metrics Extraction Script

Extracts performance metrics from various benchmark outputs to populate the
metrics table for tracking and comparison.

Sources:
  - benchmark_results.json (ONNXRuntime benchmarks)
  - migraphx_profile_*.json (MIGraphX profiling with GPU breakdown)
  - evaluation_results/ (mIoU accuracy metrics)
  - System info from rocminfo

Output: metrics_summary.json
"""

import json
import os
import sys
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional
import argparse


class MetricsExtractor:
    def __init__(self, base_dir: str = "."):
        self.base_dir = Path(base_dir)
        self.metrics = {
            "model": "MobileSAM",
            "architecture": "ViT",
            "status": "UNKNOWN",
            "benchmarks": {},
            "profiling": {},
            "evaluation": {},
            "system": {}
        }

    def extract_system_info(self):
        """Extract GPU and system information from rocminfo"""
        print("📊 Extracting system information...")
        try:
            # Get GPU info
            result = subprocess.run(
                ["rocminfo"],
                capture_output=True,
                text=True,
                timeout=5
            )
            lines = result.stdout.split('\n')

            # Find GPU marketing name
            gpu_name = None
            gpu_arch = None
            for i, line in enumerate(lines):
                if "Agent 2" in line or "Agent 1" in line:
                    # Look ahead for marketing name
                    for j in range(i, min(i+10, len(lines))):
                        if "Marketing Name:" in lines[j]:
                            gpu_name = lines[j].split(":", 1)[1].strip()
                        if "Name:" in lines[j] and "gfx" in lines[j]:
                            gpu_arch = lines[j].split(":", 1)[1].strip()
                    if gpu_name:
                        break

            # Get ROCm version
            rocm_version = None
            if os.path.exists("/opt/rocm/.info/version"):
                with open("/opt/rocm/.info/version", "r") as f:
                    rocm_version = f.read().strip()

            self.metrics["system"] = {
                "gpu": gpu_name or "Unknown GPU",
                "gpu_arch": gpu_arch or "Unknown",
                "rocm_version": rocm_version or "Unknown"
            }
            print(f"  GPU: {self.metrics['system']['gpu']}")
            print(f"  ROCm: {self.metrics['system']['rocm_version']}")

        except Exception as e:
            print(f"  ⚠️  Could not extract system info: {e}")

    def extract_onnxruntime_benchmarks(self):
        """Extract metrics from benchmark_results.json (ONNXRuntime)"""
        print("📊 Extracting ONNXRuntime benchmark results...")
        benchmark_file = self.base_dir / "benchmark_results.json"

        if not benchmark_file.exists():
            print(f"  ⚠️  {benchmark_file} not found")
            return

        try:
            with open(benchmark_file, "r") as f:
                data = json.load(f)

            for model_key, metrics in data.items():
                # Extract precision from model name
                precision = "fp32"
                if "_fp16" in model_key:
                    precision = "fp16"
                elif "_bf16" in model_key:
                    precision = "bf16"
                elif "_int8" in model_key:
                    precision = "int8"

                self.metrics["benchmarks"][f"onnxruntime_{precision}"] = {
                    "throughput_infs": metrics["throughput"],
                    "latency_ms": metrics["avg_latency"],
                    "total_time_s": metrics["total_time"],
                    "iterations": metrics["inference"],
                    "provider": metrics.get("provider", [])
                }
                print(f"  {precision.upper()}: {metrics['throughput']:.2f} inf/s, {metrics['avg_latency']:.2f} ms")

        except Exception as e:
            print(f"  ⚠️  Error reading benchmark_results.json: {e}")

    def _migraphx_profile_path(self, precision: str) -> Optional[Path]:
        """Prefer project root, then docs/ (Makefile writes profiles under docs/)."""
        name = f"migraphx_profile_{precision}.json"
        for rel in (name, Path("docs") / name):
            p = self.base_dir / rel
            if p.exists():
                return p
        return None

    def extract_migraphx_profiling(self):
        """Extract metrics from migraphx_profile_*.json (Direct MIGraphX)"""
        print("📊 Extracting MIGraphX profiling results...")

        for precision in ["fp32", "fp16", "bf16", "int8"]:
            profile_file = self._migraphx_profile_path(precision)

            if profile_file is None:
                continue

            try:
                print(f"  Using {profile_file}")
                with open(profile_file, "r") as f:
                    data = json.load(f)

                perf = data.get("performance", {})
                device = data.get("device_breakdown", {})

                self.metrics["profiling"][f"migraphx_{precision}"] = {
                    "throughput_infs": perf.get("throughput", 0),
                    "latency_ms": perf.get("mean_time_ms", 0),
                    "gpu_time_ms": device.get("gpu_time_ms", 0),
                    "cpu_time_ms": device.get("cpu_time_ms", 0),
                    "gpu_percentage": device.get("gpu_percentage", 0),
                    "cpu_percentage": device.get("cpu_percentage", 0)
                }
                print(f"  {precision.upper()}: {perf.get('throughput', 0):.2f} inf/s, "
                      f"{perf.get('mean_time_ms', 0):.2f} ms, "
                      f"GPU: {device.get('gpu_percentage', 0):.1f}%")

            except Exception as e:
                print(f"  ⚠️  Error reading migraphx_profile_{precision}.json: {e}")

    def extract_evaluation_results(self):
        """Extract mIoU metrics from evaluation results"""
        print("📊 Extracting evaluation results...")

        # Check for evaluation output directories
        eval_base = self.base_dir / "evaluation_results"

        for eval_type in ["dynamic", "static"]:
            eval_dir = eval_base / eval_type

            if not eval_dir.exists():
                continue

            # In a real scenario, we'd parse the actual evaluation output
            # For now, we'll note that evaluation results need manual inspection
            # or a separate evaluation summary JSON
            print(f"  {eval_type}: Found evaluation directory (manual inspection needed)")

    def compute_primary_kpi(self) -> Dict[str, Any]:
        """
        Compute Primary KPI (FPS) from best available benchmark

        Priority:
        1. MIGraphX FP32 direct (most reliable)
        2. ONNXRuntime FP32
        3. Fallback to 0
        """
        print("📊 Computing Primary KPI...")

        # Try MIGraphX FP32 first
        if "migraphx_fp32" in self.metrics["profiling"]:
            throughput = self.metrics["profiling"]["migraphx_fp32"]["throughput_infs"]
            latency = self.metrics["profiling"]["migraphx_fp32"]["latency_ms"]
            gpu_pct = self.metrics["profiling"]["migraphx_fp32"]["gpu_percentage"]
            source = "MIGraphX Direct FP32"

        # Fallback to ONNXRuntime FP32
        elif "onnxruntime_fp32" in self.metrics["benchmarks"]:
            throughput = self.metrics["benchmarks"]["onnxruntime_fp32"]["throughput_infs"]
            latency = self.metrics["benchmarks"]["onnxruntime_fp32"]["latency_ms"]
            gpu_pct = None
            source = "ONNXRuntime FP32"

        else:
            throughput = 0
            latency = 0
            gpu_pct = None
            source = "No benchmarks found"

        fps = throughput  # For single-frame inference, throughput = FPS

        print(f"  Primary KPI: {fps:.1f} fps from {source}")
        if gpu_pct is not None:
            print(f"  GPU Utilization: {gpu_pct:.1f}%")

        return {
            "fps": fps,
            "latency_ms": latency,
            "gpu_utilization_pct": gpu_pct,
            "source": source
        }

    def compute_status(self, fps: float, target: float = 240.0) -> str:
        """Determine overall status based on FPS vs target"""
        if fps == 0:
            return "NO_DATA"
        elif fps >= target:
            return "PASS"
        elif fps >= target * 0.8:  # Within 20% of target
            return "WARN"
        else:
            return "FAIL"

    def generate_summary(self, target_fps: float = 240.0, output_file: str = "metrics_summary.json"):
        """Generate complete metrics summary"""
        print("\n📊 Generating metrics summary...")

        # Extract all sources
        self.extract_system_info()
        self.extract_onnxruntime_benchmarks()
        self.extract_migraphx_profiling()
        self.extract_evaluation_results()

        # Compute Primary KPI
        kpi = self.compute_primary_kpi()
        self.metrics["primary_kpi"] = kpi

        # Compute status
        self.metrics["status"] = self.compute_status(kpi["fps"], target_fps)
        self.metrics["target_fps"] = target_fps

        # Add metadata
        from datetime import datetime
        self.metrics["generated_at"] = datetime.now().isoformat()

        # Write output
        output_path = self.base_dir / output_file
        with open(output_path, "w") as f:
            json.dump(self.metrics, f, indent=2)

        print(f"\n✅ Metrics summary written to: {output_path}")
        return self.metrics

    def print_summary_table(self):
        """Print metrics in table format matching METRICS_TABLE.md"""
        print("\n" + "="*80)
        print("BENCHMARK RESULTS SUMMARY")
        print("="*80)

        kpi = self.metrics.get("primary_kpi", {})
        fps = kpi.get("fps", 0)
        latency = kpi.get("latency_ms", 0)
        target = self.metrics.get("target_fps", 240.0)
        status = self.metrics["status"]

        # Status symbols
        status_symbol = {
            "PASS": "✅",
            "WARN": "⚠️",
            "FAIL": "❌",
            "NO_DATA": "⏳"
        }

        print(f"\nModel:        {self.metrics['model']}")
        print(f"Architecture: {self.metrics['architecture']}")
        print(f"Status:       {status_symbol.get(status, '?')} {status}")
        print(f"Primary KPI:  {fps:.1f} fps")
        print(f"Target:       {target:.1f} fps")
        print(f"Achievement:  {(fps/target*100):.1f}% of target")
        print(f"Latency p50:  {latency:.2f} ms")

        if kpi.get("gpu_utilization_pct"):
            print(f"GPU Usage:    {kpi['gpu_utilization_pct']:.1f}%")

        # ONNXRuntime benchmarks
        if self.metrics["benchmarks"]:
            print("\n" + "-"*80)
            print("ONNXRuntime Benchmarks:")
            print("-"*80)
            for key, data in self.metrics["benchmarks"].items():
                precision = key.replace("onnxruntime_", "").upper()
                print(f"  {precision:6s}: {data['throughput_infs']:7.2f} inf/s, {data['latency_ms']:6.2f} ms")

        # MIGraphX profiling
        if self.metrics["profiling"]:
            print("\n" + "-"*80)
            print("MIGraphX Direct Benchmarks:")
            print("-"*80)
            for key, data in self.metrics["profiling"].items():
                precision = key.replace("migraphx_", "").upper()
                print(f"  {precision:6s}: {data['throughput_infs']:7.2f} inf/s, "
                      f"{data['latency_ms']:6.2f} ms, GPU: {data['gpu_percentage']:5.1f}%")

        # System info
        if self.metrics["system"]:
            print("\n" + "-"*80)
            print("System Information:")
            print("-"*80)
            sys_info = self.metrics["system"]
            print(f"  GPU:  {sys_info.get('gpu', 'Unknown')}")
            print(f"  ROCm: {sys_info.get('rocm_version', 'Unknown')}")

        print("\n" + "="*80)


def main():
    parser = argparse.ArgumentParser(
        description="Extract MobileSAM performance metrics from benchmarks"
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=".",
        help="Base directory containing benchmark results (default: current directory)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="metrics_summary.json",
        help="Output JSON file (default: metrics_summary.json)"
    )
    parser.add_argument(
        "--target-fps",
        type=float,
        default=240.0,
        help="Target FPS for status computation (default: 240.0)"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress table output"
    )

    args = parser.parse_args()

    # Create extractor and generate summary
    extractor = MetricsExtractor(args.base_dir)
    metrics = extractor.generate_summary(
        target_fps=args.target_fps,
        output_file=args.output
    )

    # Print summary table
    if not args.quiet:
        extractor.print_summary_table()

    # Exit with status code based on benchmark status
    status = metrics["status"]
    if status == "PASS":
        sys.exit(0)
    elif status == "WARN":
        sys.exit(1)
    else:
        sys.exit(2)


if __name__ == "__main__":
    main()
