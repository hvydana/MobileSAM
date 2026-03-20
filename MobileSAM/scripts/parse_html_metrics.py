#!/usr/bin/env python3
"""
Parse HTML regression report and generate model metrics reference table

Extracts performance metrics from the HTML report and creates grouped
reference tables for model comparison.
"""

import re
import json
import argparse
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Any
from html.parser import HTMLParser


class PyTorchTableParser(HTMLParser):
    """Parser for PyTorch Models table in HTML regression report"""

    def __init__(self):
        super().__init__()
        self.in_pytorch_section = False
        self.in_table = False
        self.in_row = False
        self.in_cell = False
        self.current_row = []
        self.current_cell = ""
        self.headers = []
        self.rows = []
        self.cell_index = 0

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)

        # Check if we're in PyTorch Models section
        if tag == "h2":
            self.check_section = True
        elif tag == "table" and self.in_pytorch_section:
            self.in_table = True
        elif tag == "thead" and self.in_table:
            self.in_header = True
        elif tag == "tbody" and self.in_table:
            self.in_header = False
        elif tag == "tr" and self.in_table:
            self.in_row = True
            self.current_row = []
            self.cell_index = 0
        elif tag in ["th", "td"] and self.in_row:
            self.in_cell = True
            self.current_cell = ""

    def handle_endtag(self, tag):
        if tag == "h2":
            self.check_section = False
        elif tag == "table":
            self.in_table = False
            self.in_pytorch_section = False
        elif tag == "tr" and self.in_row:
            self.in_row = False
            if hasattr(self, 'in_header') and self.in_header:
                self.headers = self.current_row
            elif self.current_row and len(self.current_row) > 0:
                self.rows.append(self.current_row)
        elif tag in ["th", "td"] and self.in_cell:
            self.in_cell = False
            self.current_row.append(self.current_cell.strip())
            self.cell_index += 1

    def handle_data(self, data):
        if hasattr(self, 'check_section') and self.check_section:
            if "PyTorch Models" in data:
                self.in_pytorch_section = True
        elif self.in_cell:
            self.current_cell += data


def parse_html_report(html_file: str) -> List[Dict[str, Any]]:
    """Parse HTML file and extract PyTorch model metrics"""

    with open(html_file, 'r', encoding='utf-8') as f:
        html_content = f.read()

    parser = PyTorchTableParser()
    parser.feed(html_content)

    models = []
    for row in parser.rows:
        if len(row) < 9:
            continue

        # Extract values
        model_name = row[0]
        arch = row[1]
        status = row[2]
        primary_kpi = row[3]
        target = row[4]
        secondary = row[5]
        peak_mem = row[6]
        dtype = row[7]
        note = row[8] if len(row) > 8 else ""

        # Parse FPS from primary KPI
        fps_match = re.search(r'([\d.]+)\s*fps', primary_kpi)
        fps = float(fps_match.group(1)) if fps_match else 0

        # Parse target FPS
        target_match = re.search(r'([\d.]+)\s*fps', target)
        target_fps = float(target_match.group(1)) if target_match else 0

        # Parse latency
        latency_match = re.search(r'p50=([\d.]+)ms', secondary)
        latency = float(latency_match.group(1)) if latency_match else 0

        # Parse memory
        mem_match = re.search(r'([\d,]+)\s*MB', peak_mem)
        memory_mb = int(mem_match.group(1).replace(',', '')) if mem_match else 0

        models.append({
            "name": model_name,
            "architecture": arch,
            "status": status,
            "fps": fps,
            "target_fps": target_fps,
            "latency_ms": latency,
            "memory_mb": memory_mb,
            "dtype": dtype,
            "note": note,
            "primary_kpi": primary_kpi,
            "secondary": secondary
        })

    return models


def group_models(models: List[Dict]) -> Dict[str, List[Dict]]:
    """Group models by architecture type"""

    groups = defaultdict(list)

    for model in models:
        arch = model["architecture"]

        # Simplify architecture names
        if "CNN" in arch:
            if "3D" in arch:
                group = "3D CNN"
            else:
                group = "CNN"
        elif "ViT" in arch or "Transformer" in arch:
            group = "Transformer/ViT"
        elif "VLM" in arch or "MLLM" in arch:
            group = "Vision-Language"
        elif "VLA" in arch:
            group = "Vision-Language-Action"
        elif "RNN" in arch:
            group = "RNN"
        elif "GPT" in arch or "HiFiGAN" in arch:
            group = "Speech/Audio"
        else:
            group = "Other"

        groups[group].append(model)

    return groups


def generate_reference_table(models: List[Dict], output_file: str = "MODEL_REFERENCE.md"):
    """Generate comprehensive reference table in markdown"""

    # Group models
    model_groups = group_models(models)

    # Sort models within each group by FPS descending
    for group in model_groups.values():
        group.sort(key=lambda x: x["fps"], reverse=True)

    # Start markdown content
    content = f"""# Model Performance Reference Table

Auto-generated from regression report for AMD RYZEN AI MAX+ 395 w/ Radeon 8060S

**Total Models**: {len(models)}
**System**: AMD RYZEN AI MAX+ 395 w/ Radeon 8060S
**ROCm**: 7.12.60700
**Date**: 2026-03-13

---

## Quick Reference: All Models

| Model | Arch | FPS | Target | Latency (ms) | Memory (MB) | Dtype | Status |
|-------|------|-----|--------|--------------|-------------|-------|--------|
"""

    # Add all models sorted by FPS
    for model in sorted(models, key=lambda x: x["fps"], reverse=True):
        status_symbol = "✅" if "PASS" in model["status"] else "❌"
        content += f"| {model['name']} | {model['architecture']} | {model['fps']:.1f} | {model['target_fps']:.1f} | {model['latency_ms']:.2f} | {model['memory_mb']} | {model['dtype']} | {status_symbol} |\n"

    content += "\n---\n\n"

    # Performance tiers
    content += """## Performance Tiers

### Ultra-Fast (>500 fps)
Suitable for: Real-time critical systems, high-throughput pipelines

"""
    ultra_fast = [m for m in models if m["fps"] > 500]
    if ultra_fast:
        content += "| Model | FPS | Latency | Use Case |\n"
        content += "|-------|-----|---------|----------|\n"
        for m in sorted(ultra_fast, key=lambda x: x["fps"], reverse=True):
            use_case = m["note"][:50] + "..." if len(m["note"]) > 50 else m["note"]
            content += f"| {m['name']} | {m['fps']:.1f} | {m['latency_ms']:.2f}ms | {use_case or '-'} |\n"
    else:
        content += "_No models in this tier_\n"

    content += "\n### Fast (200-500 fps)\nSuitable for: Real-time applications, video processing\n\n"
    fast = [m for m in models if 200 <= m["fps"] <= 500]
    if fast:
        content += "| Model | FPS | Latency | Use Case |\n"
        content += "|-------|-----|---------|----------|\n"
        for m in sorted(fast, key=lambda x: x["fps"], reverse=True):
            use_case = m["note"][:50] + "..." if len(m["note"]) > 50 else m["note"]
            content += f"| {m['name']} | {m['fps']:.1f} | {m['latency_ms']:.2f}ms | {use_case or '-'} |\n"
    else:
        content += "_No models in this tier_\n"

    content += "\n### Medium (50-200 fps)\nSuitable for: Interactive applications, moderate throughput\n\n"
    medium = [m for m in models if 50 <= m["fps"] < 200]
    if medium:
        content += "| Model | FPS | Latency | Use Case |\n"
        content += "|-------|-----|---------|----------|\n"
        for m in sorted(medium, key=lambda x: x["fps"], reverse=True):
            use_case = m["note"][:50] + "..." if len(m["note"]) > 50 else m["note"]
            content += f"| {m['name']} | {m['fps']:.1f} | {m['latency_ms']:.2f}ms | {use_case or '-'} |\n"
    else:
        content += "_No models in this tier_\n"

    content += "\n### Slow (<50 fps)\nSuitable for: Batch processing, non-real-time applications\n\n"
    slow = [m for m in models if 0 < m["fps"] < 50]
    if slow:
        content += "| Model | FPS | Latency | Use Case |\n"
        content += "|-------|-----|---------|----------|\n"
        for m in sorted(slow, key=lambda x: x["fps"], reverse=True):
            use_case = m["note"][:50] + "..." if len(m["note"]) > 50 else m["note"]
            content += f"| {m['name']} | {m['fps']:.1f} | {m['latency_ms']:.2f}ms | {use_case or '-'} |\n"
    else:
        content += "_No models in this tier_\n"

    content += "\n---\n\n## Models by Architecture\n\n"

    # Add grouped tables
    for group_name in sorted(model_groups.keys()):
        group_list = model_groups[group_name]
        content += f"### {group_name} ({len(group_list)} models)\n\n"
        content += "| Model | FPS | Target | Latency (ms) | Memory (MB) | Dtype | Notes |\n"
        content += "|-------|-----|--------|--------------|-------------|-------|-------|\n"

        for m in group_list:
            note_short = m["note"][:60] + "..." if len(m["note"]) > 60 else m["note"]
            content += f"| {m['name']} | {m['fps']:.1f} | {m['target_fps']:.1f} | {m['latency_ms']:.2f} | {m['memory_mb']} | {m['dtype']} | {note_short or '-'} |\n"

        content += "\n"

    # Add statistics
    content += "---\n\n## Statistics\n\n"
    content += f"**Total Models**: {len(models)}\n\n"

    # FPS statistics
    fps_values = [m["fps"] for m in models if m["fps"] > 0]
    if fps_values:
        content += f"**FPS Range**: {min(fps_values):.1f} - {max(fps_values):.1f}\n"
        content += f"**Average FPS**: {sum(fps_values)/len(fps_values):.1f}\n"
        content += f"**Median FPS**: {sorted(fps_values)[len(fps_values)//2]:.1f}\n\n"

    # Memory statistics
    mem_values = [m["memory_mb"] for m in models if m["memory_mb"] > 0]
    if mem_values:
        content += f"**Memory Range**: {min(mem_values)} - {max(mem_values):,} MB\n"
        content += f"**Average Memory**: {int(sum(mem_values)/len(mem_values)):,} MB\n\n"

    # Dtype distribution
    dtype_counts = defaultdict(int)
    for m in models:
        dtype_counts[m["dtype"]] += 1

    content += "**Data Type Distribution**:\n"
    for dtype, count in sorted(dtype_counts.items(), key=lambda x: x[1], reverse=True):
        pct = (count / len(models)) * 100
        content += f"- {dtype}: {count} models ({pct:.1f}%)\n"

    content += "\n---\n\n## MobileSAM Context\n\n"

    # Find MobileSAM
    mobilesam = next((m for m in models if "MobileSAM" in m["name"]), None)
    if mobilesam:
        content += f"**MobileSAM Performance**: {mobilesam['fps']:.1f} fps\n\n"
        content += "**Similar Performance Models** (±20% fps):\n\n"

        lower_bound = mobilesam["fps"] * 0.8
        upper_bound = mobilesam["fps"] * 1.2
        similar = [m for m in models if lower_bound <= m["fps"] <= upper_bound and m["name"] != "MobileSAM"]

        if similar:
            content += "| Model | FPS | Diff | Arch | Memory |\n"
            content += "|-------|-----|------|------|--------|\n"
            for m in sorted(similar, key=lambda x: abs(x["fps"] - mobilesam["fps"])):
                diff = ((m["fps"] - mobilesam["fps"]) / mobilesam["fps"]) * 100
                content += f"| {m['name']} | {m['fps']:.1f} | {diff:+.1f}% | {m['architecture']} | {m['memory_mb']} MB |\n"
        else:
            content += "_No models with similar performance_\n"

        content += f"\n**Faster Models** (>{mobilesam['fps']:.1f} fps):\n\n"
        faster = [m for m in models if m["fps"] > mobilesam["fps"]][:10]
        if faster:
            content += "| Model | FPS | Speedup | Arch |\n"
            content += "|-------|-----|---------|------|\n"
            for m in sorted(faster, key=lambda x: x["fps"], reverse=True):
                speedup = m["fps"] / mobilesam["fps"]
                content += f"| {m['name']} | {m['fps']:.1f} | {speedup:.2f}x | {m['architecture']} |\n"

    content += "\n---\n\n*Auto-generated from combined_all_backends 9.html*\n"

    # Write to file
    with open(output_file, 'w') as f:
        f.write(content)

    print(f"✅ Generated reference table: {output_file}")
    return content


def main():
    parser = argparse.ArgumentParser(
        description="Parse HTML regression report and generate model reference table"
    )
    parser.add_argument(
        "--html",
        type=str,
        default="../combined_all_backends 9.html",
        help="Input HTML file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="../MODEL_REFERENCE.md",
        help="Output markdown file"
    )
    parser.add_argument(
        "--json",
        type=str,
        help="Also output JSON file"
    )

    args = parser.parse_args()

    print(f"📊 Parsing HTML report: {args.html}")
    models = parse_html_report(args.html)
    print(f"✅ Found {len(models)} PyTorch models")

    # Generate markdown
    generate_reference_table(models, args.output)

    # Optionally generate JSON
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(models, f, indent=2)
        print(f"✅ Generated JSON: {args.json}")

    # Print summary
    print("\n" + "="*70)
    print("MODEL GROUPS SUMMARY")
    print("="*70)
    grouped = group_models(models)
    for group_name in sorted(grouped.keys()):
        print(f"{group_name:25s}: {len(grouped[group_name]):2d} models")
    print("="*70)


if __name__ == "__main__":
    main()
