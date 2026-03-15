"""
Run Comparison

跑对比实验、显示结果。
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run_comparison():
    """运行对比实验。"""
    print("=" * 60)
    print("Context Memory Simulator - Run Comparison")
    print("=" * 60)

    from context_memory_simulator.experiments.experiment_runner import ExperimentRunner

    # 创建实验运行器
    runner = ExperimentRunner()

    # 运行对比实验
    print("\nRunning comparison experiment...")
    results = runner.run_comparison(
        decay_functions=["linear", "exponential", "sigmoid", "inverse"],
        prompts=[
            "测试长上下文记忆衰减效应。",
            "请分析以下文本：这是一段用于测试的长文本。",
            "什么是注意力机制？",
        ]
    )

    # 打印结果
    from context_memory_simulator.utils.visualizer import (
        print_results_table,
        print_comparison_chart,
    )

    print("\n" + "=" * 60)
    print("Results:")
    print("=" * 60)

    # 表格展示
    print("\nResults Table:")
    print_results_table(results)

    # 柱状图
    print("\nComparison Chart (context_length):")
    print_comparison_chart(results, metric="context_length")

    print("\nComparison Chart (generation_time):")
    print_comparison_chart(results, metric="generation_time")

    # 保存结果
    print("\n" + "=" * 60)
    print("Saving results...")
    csv_path = runner.save_results()
    summary_path = runner.generate_summary()

    print(f"Results saved to:")
    print(f"  CSV: {csv_path}")
    print(f"  Summary: {summary_path}")

    print("\n" + "=" * 60)
    print("Comparison completed!")
    print("=" * 60)


def run_cli_comparison():
    """使用 CLI 运行对比。"""
    print("=" * 60)
    print("Context Memory Simulator - CLI Comparison")
    print("=" * 60)

    from context_memory_simulator.experiments.cli import cmd_compare

    # 构建参数
    class Args:
        decay = "linear,exponential,sigmoid"
        prompt = "测试长上下文中的记忆衰减效应"
        model = "phi"
        max_tokens = 30

    args = Args()

    print(f"\nRunning compare command:")
    print(f"  Decay: {args.decay}")
    print(f"  Prompt: {args.prompt}")
    print(f"  Model: {args.model}")
    print("-" * 60)

    results = cmd_compare(args)

    print("\n" + "=" * 60)
    print("CLI Comparison completed!")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run comparison experiments")
    parser.add_argument("--cli", action="store_true", help="Use CLI mode")
    args = parser.parse_args()

    if args.cli:
        run_cli_comparison()
    else:
        run_comparison()
