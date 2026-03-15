"""
Experiment Runner

运行多衰减函数对比实验并保存结果。
"""

import csv
import json
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

# 添加项目根目录到路径
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class ExperimentRunner:
    """
    对比实验运行器。

    支持：
    - 加载配置
    - 多衰减函数实验
    - 结果保存
    """

    def __init__(self, config_path: Optional[str] = None):
        """
        初始化实验运行器。

        Args:
            config_path: 配置文件路径
        """
        self.config = self._load_config(config_path)
        self.results: List[Dict[str, Any]] = []
        self.experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """加载配置文件。"""
        import yaml

        default_config = {
            "model": {
                "name": "microsoft/Phi-2",
            },
            "decay": {
                "default": "linear",
                "params": {
                    "linear": {"max_position": 2048},
                    "exponential": {"lambda_rate": 0.01},
                    "sigmoid": {"k": 0.1, "t0": 1024},
                    "inverse": {"c": 100},
                },
            },
            "experiment": {
                "output_dir": "data/raw",
                "processed_dir": "data/processed",
            },
            "evaluation": {
                "metrics": ["instruction_following", "context_consistency", "information_retention"],
            },
        }

        if config_path and os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    loaded_config = yaml.safe_load(f)
                    # 合并配置
                    default_config.update(loaded_config)
            except Exception as e:
                print(f"Warning: Failed to load config from {config_path}: {e}")

        return default_config

    def load_model(self):
        """加载模型。"""
        from context_memory_simulator.models.hf_integration import HFModelWrapper

        model_name = self.config.get("model", {}).get("name", "microsoft/Phi-2")
        return HFModelWrapper(model_name)

    def run_decay_experiment(
        self,
        decay_fn: str,
        decay_params: Optional[Dict] = None,
        prompt: Optional[str] = None,
        max_tokens: int = 50,
    ) -> Dict[str, Any]:
        """
        运行单个衰减函数的实验。

        Args:
            decay_fn: 衰减函数名称
            decay_params: 衰减函数参数
            prompt: 测试提示
            max_tokens: 最大生成长度

        Returns:
            实验结果
        """
        from context_memory_simulator.core.simulator import ContextMemorySimulator
        from context_memory_simulator.evaluation.evaluator import evaluate_conversation

        # 初始化模拟器
        simulator = ContextMemorySimulator(
            decay_fn=decay_fn,
            decay_params=decay_params,
        )

        # 设置提示
        if prompt is None:
            prompt = "请分析以下文本的记忆衰减效应：这是一个长文本，用于测试记忆保留能力。"

        # 生成
        start_time = time.time()
        result = simulator.generate_with_memory(prompt, max_tokens=max_tokens)
        gen_time = time.time() - start_time

        # 分析
        analysis = simulator.analyze_attention_patterns(prompt)

        # 构建结果
        experiment_result = {
            "experiment_id": self.experiment_id,
            "decay_fn": decay_fn,
            "decay_params": decay_params or {},
            "prompt_length": len(prompt),
            "context_length": result["context_length"],
            "generation_time": gen_time,
            "response": result["response"],
            "attention_entropy_decayed": analysis["attention_entropy_decayed"],
            "attention_span_decayed": analysis["attention_span_decayed"],
            "stats": result["stats"],
        }

        return experiment_result

    def run_comparison(
        self,
        decay_functions: Optional[List[str]] = None,
        prompts: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        运行多衰减函数对比实验。

        Args:
            decay_functions: 衰减函数列表
            prompts: 测试提示列表

        Returns:
            所有实验结果
        """
        if decay_functions is None:
            decay_functions = ["linear", "exponential", "sigmoid", "inverse"]

        if prompts is None:
            prompts = [
                "请分析以下文本的记忆衰减效应：这是一个长文本，用于测试记忆保留能力。",
                "请记住以下指令并执行：保持回答简洁，不要添加额外信息。",
                "回答问题：什么是机器学习？请用三句话概括。",
            ]

        # 加载模型
        print("Loading model...")
        self.load_model()

        # 运行实验
        all_results = []
        for decay_fn in decay_functions:
            decay_params = self.config.get("decay", {}).get("params", {}).get(decay_fn, {})
            print(f"\nRunning experiment: {decay_fn}")

            for i, prompt in enumerate(prompts):
                result = self.run_decay_experiment(
                    decay_fn=decay_fn,
                    decay_params=decay_params,
                    prompt=prompt,
                    max_tokens=50,
                )
                result["prompt_index"] = i
                all_results.append(result)

                print(f"  Prompt {i+1}: context={result['context_length']}, "
                      f"time={result['generation_time']:.2f}s")

        self.results = all_results
        return all_results

    def save_results(self, output_dir: Optional[str] = None) -> str:
        """
        保存实验结果。

        Args:
            output_dir: 输出目录

        Returns:
            保存的文件路径
        """
        if output_dir is None:
            output_dir = self.config.get("experiment", {}).get("processed_dir", "data/processed")

        os.makedirs(output_dir, exist_ok=True)

        # 保存 CSV
        csv_path = os.path.join(output_dir, f"experiment_results_{self.experiment_id}.csv")
        if self.results:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                if self.results:
                    writer = csv.DictWriter(f, fieldnames=self.results[0].keys())
                    writer.writeheader()
                    writer.writerows(self.results)

        # 保存 JSON
        json_path = os.path.join(output_dir, f"experiment_results_{self.experiment_id}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({
                "experiment_id": self.experiment_id,
                "timestamp": datetime.now().isoformat(),
                "results": self.results,
                "config": self.config,
            }, f, indent=2, ensure_ascii=False)

        return csv_path

    def generate_summary(self, output_dir: Optional[str] = None) -> str:
        """
        生成实验摘要报告。

        Args:
            output_dir: 输出目录

        Returns:
            摘要文件路径
        """
        if output_dir is None:
            output_dir = self.config.get("experiment", {}).get("processed_dir", "data/processed")

        os.makedirs(output_dir, exist_ok=True)

        summary_path = os.path.join(output_dir, f"summary_{self.experiment_id}.txt")

        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(f"Experiment Summary - {self.experiment_id}\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 60 + "\n\n")

            # 按衰减函数分组统计
            decay_stats = {}
            for result in self.results:
                decay_fn = result["decay_fn"]
                if decay_fn not in decay_stats:
                    decay_stats[decay_fn] = []
                decay_stats[decay_fn].append(result)

            f.write("Performance by Decay Function:\n")
            f.write("-" * 40 + "\n")
            for decay_fn, results in decay_stats.items():
                avg_context = sum(r["context_length"] for r in results) / len(results)
                avg_time = sum(r["generation_time"] for r in results) / len(results)
                avg_entropy = sum(r["attention_entropy_decayed"] for r in results) / len(results)
                f.write(f"\n{decay_fn}:\n")
                f.write(f"  Avg Context Length: {avg_context:.1f}\n")
                f.write(f"  Avg Generation Time: {avg_time:.2f}s\n")
                f.write(f"  Avg Attention Entropy: {avg_entropy:.4f}\n")

            f.write("\n" + "=" * 60 + "\n")
            f.write("End of Summary\n")

        return summary_path


def run_experiment(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    快速启动实验。

    Args:
        config_path: 配置文件路径

    Returns:
        实验结果
    """
    runner = ExperimentRunner(config_path)

    # 运行对比实验
    print("Starting comparison experiment...")
    results = runner.run_comparison()

    # 保存结果
    csv_path = runner.save_results()
    summary_path = runner.generate_summary()

    print(f"\nResults saved to:")
    print(f"  CSV: {csv_path}")
    print(f"  Summary: {summary_path}")

    return {
        "experiment_id": runner.experiment_id,
        "results": results,
        "csv_path": csv_path,
        "summary_path": summary_path,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run comparison experiments")
    parser.add_argument("--config", "-c", help="Config file path")
    parser.add_argument("--decay", "-d", help="Comma-separated decay functions")
    parser.add_argument("--output", "-o", help="Output directory")

    args = parser.parse_args()

    # 解析衰减函数列表
    decay_functions = None
    if args.decay:
        decay_functions = [d.strip() for d in args.decay.split(",")]

    # 运行实验
    result = run_experiment(args.config)

    print(f"\nExperiment {result['experiment_id']} completed!")
    print(f"Results: {len(result['results'])} experiments run")
