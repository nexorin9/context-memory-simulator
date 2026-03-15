"""
Visualizer Utility

在终端显示实验结果图表。
"""

import math
from typing import Any, Dict, List, Optional

try:
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

try:
    import pandas as pd

    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False


def print_decay_curve(
    decay_fn,
    max_positions: int = 2048,
    num_points: int = 50,
) -> None:
    """
    在终端绘制衰减曲线。

    Args:
        decay_fn: 衰减函数
        max_positions: 最大位置数
        num_points: 采样点数
    """
    print(f"Decay Curve (max_positions={max_positions})")
    print("-" * 60)

    # 计算数据点
    positions = []
    weights = []
    for i in range(0, max_positions, max(1, max_positions // num_points)):
        w = decay_fn(i)
        positions.append(i)
        weights.append(w)

    # 打印表头
    print(f"{'Position':>10} | {'Weight':>10} | {'Graph':<30}")
    print("-" * 56)

    # 打印数据
    for pos, weight in zip(positions, weights):
        bar_length = int(weight * 25)
        bar = "#" * bar_length + "-" * (25 - bar_length)
        print(f"{pos:>10} | {weight:>10.4f} | {bar}")

    print()


def print_results_table(results: List[Dict[str, Any]]) -> None:
    """
    以 ASCII 表格展示结果。

    Args:
        results: 实验结果列表
    """
    if not results:
        print("No results to display.")
        return

    # 提取常用字段
    fields = ["decay_fn", "context_length", "generation_time", "attention_entropy_decayed"]

    # 打印表头
    header = f"{'Decay':<12} | {'Context':>8} | {'Time':>8} | {'Entropy':>10}"
    print(header)
    print("-" * len(header))

    # 打印数据
    for result in results:
        decay_fn = result.get("decay_fn", "unknown")
        context = result.get("context_length", 0)
        gen_time = result.get("generation_time", 0)
        entropy = result.get("attention_entropy_decayed", 0)
        print(f"{decay_fn:<12} | {context:>8} | {gen_time:>8.2f}s | {entropy:>10.4f}")


def print_comparison_chart(
    results: List[Dict[str, Any]],
    metric: str = "context_length",
) -> None:
    """
    以 ASCII 柱状图展示对比。

    Args:
        results: 实验结果列表
        metric: 要比较的指标
    """
    print(f"Comparison Chart ({metric})")
    print("-" * 50)

    # 按衰减函数分组
    decay_values = {}
    for result in results:
        decay_fn = result.get("decay_fn", "unknown")
        value = result.get(metric, 0)
        if decay_fn not in decay_values:
            decay_values[decay_fn] = []
        decay_values[decay_fn].append(value)

    # 计算平均值
    decay_averages = {}
    for decay_fn, values in decay_values.items():
        decay_averages[decay_fn] = sum(values) / len(values) if values else 0

    # 找到最大值
    max_value = max(decay_averages.values()) if decay_averages else 1

    # 打印柱状图
    for decay_fn, avg in sorted(decay_averages.items()):
        bar_length = int((avg / max_value) * 30) if max_value > 0 else 0
        bar = "#" * bar_length
        print(f"{decay_fn:<12} | {bar:<30} ({avg:.2f})")


def print_metric_comparison(
    results: List[Dict[str, Any]],
    metrics: Optional[List[str]] = None,
) -> None:
    """
    比较多个指标。

    Args:
        results: 实验结果列表
        metrics: 指标列表
    """
    if not results:
        print("No results to display.")
        return

    if metrics is None:
        metrics = ["context_length", "generation_time", "attention_entropy_decayed"]

    # 按衰减函数分组
    decay_results = {}
    for result in results:
        decay_fn = result.get("decay_fn", "unknown")
        if decay_fn not in decay_results:
            decay_results[decay_fn] = []
        decay_results[decay_fn].append(result)

    # 打印表格
    if RICH_AVAILABLE and PANDAS_AVAILABLE:
        print_rich_table(results, metrics)
    else:
        print_ascii_table(results, metrics)


def print_ascii_table(
    results: List[Dict[str, Any]],
    metrics: List[str],
) -> None:
    """ASCII 表格展示。"""
    # 表头
    header_parts = ["Decay"]
    for m in metrics:
        header_parts.append(m)
    header = " | ".join(f"{p:>12}" for p in header_parts)
    print(header)
    print("-" * len(header))

    # 按衰减函数分组并计算平均值
    decay_data = {}
    for result in results:
        decay_fn = result.get("decay_fn", "unknown")
        if decay_fn not in decay_data:
            decay_data[decay_fn] = {m: [] for m in metrics}
        for m in metrics:
            decay_data[decay_fn][m].append(result.get(m, 0))

    # 打印数据
    for decay_fn, data in sorted(decay_data.items()):
        row_parts = [f"{decay_fn:<12}"]
        for m in metrics:
            values = data.get(m, [0])
            avg = sum(values) / len(values) if values else 0
            row_parts.append(f"{avg:>12.4f}")
        print(" | ".join(row_parts))


def print_rich_table(
    results: List[Dict[str, Any]],
    metrics: List[str],
) -> None:
    """使用 rich 库美化表格。"""
    if not RICH_AVAILABLE:
        print("Rich library not available, using ASCII table instead.")
        print_ascii_table(results, metrics)
        return

    console = Console()
    table = Table(title="Experiment Results")

    # 添加列
    table.add_column("Decay Function", style="cyan")
    for m in metrics:
        table.add_column(m, style="magenta")

    # 按衰减函数分组
    decay_data = {}
    for result in results:
        decay_fn = result.get("decay_fn", "unknown")
        if decay_fn not in decay_data:
            decay_data[decay_fn] = {m: [] for m in metrics}
        for m in metrics:
            decay_data[decay_fn][m].append(result.get(m, 0))

    # 添加行
    for decay_fn, data in sorted(decay_data.items()):
        row = [decay_fn]
        for m in metrics:
            values = data.get(m, [0])
            avg = sum(values) / len(values) if values else 0
            row.append(f"{avg:.4f}")
        table.add_row(*row)

    console.print(table)


def format_metric(value: float, metric: str) -> str:
    """格式化指标值。"""
    if metric in ["generation_time"]:
        return f"{value:.2f}s"
    elif metric in ["attention_entropy_decayed", "attention_entropy_std"]:
        return f"{value:.4f}"
    else:
        return f"{value:.0f}"


if __name__ == "__main__":
    # 简单测试
    print("Testing Visualizer...")

    # 测试衰减曲线
    from context_memory_simulator.core.decay_functions import linear_decay_fn

    decay_fn = linear_decay_fn(max_position=100)
    print_decay_curve(decay_fn, max_positions=100, num_points=10)

    # 测试结果表格
    test_results = [
        {"decay_fn": "linear", "context_length": 50, "generation_time": 1.2, "attention_entropy_decayed": 0.85},
        {"decay_fn": "exponential", "context_length": 45, "generation_time": 1.5, "attention_entropy_decayed": 0.72},
        {"decay_fn": "sigmoid", "context_length": 60, "generation_time": 1.1, "attention_entropy_decayed": 0.91},
    ]
    print_results_table(test_results)
    print()

    # 测试柱状图
    print_comparison_chart(test_results, metric="generation_time")
    print()

    print("All visualizer tests passed!")
