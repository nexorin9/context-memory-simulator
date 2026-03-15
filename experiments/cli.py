"""
CLI Experiment Script

命令行接口，支持快速实验和对比。
"""

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Dict, List, Optional

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load_model(model_name: str):
    """加载模型（使用较小的模型进行快速实验）。"""
    from context_memory_simulator.models.hf_integration import HFModelWrapper

    # 优先使用 microsoft/Phi-2 进行快速实验
    if model_name in ["mistral", "phi"]:
        actual_name = "microsoft/Phi-2" if model_name == "phi" else "mistralai/Mistral-7B-v0.1"
    else:
        actual_name = model_name

    return HFModelWrapper(actual_name)


def cmd_compare(args):
    """compare 命令：对比不同衰减函数的实验结果。"""
    print(f" Comparing decay functions: {args.decay}")
    print(f"Prompt: {args.prompt}")
    print("-" * 50)

    # 加载模型
    model = load_model(args.model)

    from context_memory_simulator.core.simulator import ContextMemorySimulator

    results = {"prompt": args.prompt, "timestamp": datetime.now().isoformat(), "results": {}}

    for decay_fn in args.decay.split(","):
        decay_fn = decay_fn.strip()
        try:
            simulator = ContextMemorySimulator(decay_fn=decay_fn)
            result = simulator.generate_with_memory(args.prompt, max_tokens=args.max_tokens)
            results["results"][decay_fn] = {
                "response": result["response"],
                "context_length": result["context_length"],
                "stats": result["stats"],
            }
            print(f"\n[{decay_fn}] Context: {result['context_length']}")
            print(f"Response: {result['response'][:100]}...")
        except Exception as e:
            results["results"][decay_fn] = {"error": str(e)}
            print(f"[{decay_fn}] Error: {e}")

    # 保存结果
    os.makedirs("data/raw", exist_ok=True)
    output_file = f"data/raw/compare_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {output_file}")

    return results


def cmd_analyze(args):
    """analyze 命令：分析 attention patterns。"""
    print(f"Analyzing attention patterns for: {args.prompt}")
    print(f"Model: {args.model}")
    print("-" * 50)

    from context_memory_simulator.core.simulator import ContextMemorySimulator

    simulator = ContextMemorySimulator(decay_fn=args.decay)
    analysis = simulator.analyze_attention_patterns(args.prompt)

    print("\nAttention Pattern Analysis:")
    print(f"  Context Length: {analysis['context_length']}")
    print(f"  Mean Attention (std): {analysis['mean_attention_std']:.4f}")
    print(f"  Mean Attention (decayed): {analysis['mean_attention_decayed']:.4f}")
    print(f"  Entropy (std): {analysis['attention_entropy_std']:.4f}")
    print(f"  Entropy (decayed): {analysis['attention_entropy_decayed']:.4f}")
    print(f"  Attention Span (std): {analysis['attention_span_std']:.4f}")
    print(f"  Attention Span (decayed): {analysis['attention_span_decayed']:.4f}")

    # 保存分析结果
    os.makedirs("data/raw", exist_ok=True)
    output_file = f"data/raw/analyze_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)
    print(f"\nAnalysis saved to {output_file}")

    return analysis


def cmd_decay_curve(args):
    """decay-curve 命令：绘制衰减曲线。"""
    print(f"Decay Curve for: {args.decay}")
    print(f"Max Positions: {args.max_positions}")
    print("-" * 50)

    from context_memory_simulator.core.decay_functions import get_decay_function, visualize_decay_curve

    decay_fn = get_decay_function(args.decay, {"max_position": args.max_positions})
    curve = visualize_decay_curve(decay_fn, max_positions=args.max_positions, num_points=20)

    print("\nDecay Curve Data:")
    print(f"{'Position':>10} | {'Weight':>10}")
    print("-" * 23)
    for pos, weight in curve:
        print(f"{pos:>10} | {weight:>10.4f}")

    # 保存曲线数据
    os.makedirs("data/raw", exist_ok=True)
    output_file = f"data/raw/decay_curve_{args.decay}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({"decay_fn": args.decay, "data": curve}, f, indent=2, ensure_ascii=False)
    print(f"\nCurve data saved to {output_file}")

    return curve


def main():
    """CLI 主入口。"""
    parser = argparse.ArgumentParser(
        description="Context Memory Simulator - CLI 实验工具"
    )
    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # compare 命令
    compare_parser = subparsers.add_parser("compare", help="对比不同衰减函数")
    compare_parser.add_argument("--decay", "-d", required=True, help="衰减函数列表，逗号分隔")
    compare_parser.add_argument("--prompt", "-p", required=True, help="测试提示")
    compare_parser.add_argument("--model", "-m", default="phi", help="模型名称 (phi 或 mistral)")
    compare_parser.add_argument("--max-tokens", "-t", type=int, default=50, help="最大生成长度")

    # analyze 命令
    analyze_parser = subparsers.add_parser("analyze", help="分析 attention patterns")
    analyze_parser.add_argument("--prompt", "-p", required=True, help="测试提示")
    analyze_parser.add_argument("--model", "-m", default="phi", help="模型名称")
    analyze_parser.add_argument("--decay", default="linear", help="衰减函数")

    # decay-curve 命令
    curve_parser = subparsers.add_parser("decay-curve", help="绘制衰减曲线")
    curve_parser.add_argument("--decay", "-d", required=True, help="衰减函数")
    curve_parser.add_argument("--max-positions", "-n", type=int, default=2048, help="最大位置数")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    if args.command == "compare":
        cmd_compare(args)
    elif args.command == "analyze":
        cmd_analyze(args)
    elif args.command == "decay-curve":
        cmd_decay_curve(args)


if __name__ == "__main__":
    main()
