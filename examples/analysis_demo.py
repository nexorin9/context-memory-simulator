"""
Analysis Demo

加载预定义 prompt、分析 attention patterns、显示衰减影响。
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# 预定义的测试 prompts
PREDEFINED_PROMPTS = {
    "long_instruction": {
        "text": "请按以下步骤执行复杂的指令：第一步，分析输入文本；第二步，提取关键信息；第三步，生成摘要；第四步，检查格式；第五步，输出结果。",
        "instructions": ["分析输入文本", "提取关键信息", "生成摘要", "检查格式", "输出结果"],
    },
    "multi_turn_context": {
        "text": "用户问：什么是机器学习？回答：机器学习是让计算机自动学习模式的技术。用户接着问：那深度学习呢？回答：深度学习是机器学习的一个分支，使用深层神经网络。现在的问题是：请总结以上对话的核心内容。",
    },
    "fact_question": {
        "text": "问题：什么是 Transformer 模型？它是在哪篇论文中提出的？回答：Transformer 是一种基于自注意力机制的神经网络架构，由 Vaswani 等人在 2017 年的 'Attention Is All You Need' 论文中提出。",
    },
}


def load_model():
    """加载模型（可选）。"""
    try:
        from context_memory_simulator.models.hf_integration import HFModelWrapper
        return HFModelWrapper("microsoft/Phi-2")
    except Exception as e:
        print(f"模型加载失败，使用模拟器模式: {e}")
        return None


def analyze_prompt(prompt_text: str, decay_fn: str = "linear"):
    """分析单个 prompt 的注意力模式。"""
    from context_memory_simulator.core.simulator import ContextMemorySimulator

    print(f"\n{'=' * 60}")
    print(f"Analyzing: {prompt_text[:50]}...")
    print(f"Decay Function: {decay_fn}")
    print('=' * 60)

    simulator = ContextMemorySimulator(decay_fn=decay_fn)

    # 分析
    analysis = simulator.analyze_attention_patterns(prompt_text)

    print(f"\nResults:")
    print(f"  Context Length: {analysis['context_length']}")
    print(f"  Mean Attention (std): {analysis['mean_attention_std']:.4f}")
    print(f"  Mean Attention (decayed): {analysis['mean_attention_decayed']:.4f}")
    print(f"  Attention Entropy (std): {analysis['attention_entropy_std']:.4f}")
    print(f"  Attention Entropy (decayed): {analysis['attention_entropy_decayed']:.4f}")
    print(f"  Attention Span (std): {analysis['attention_span_std']:.4f}")
    print(f"  Attention Span (decayed): {analysis['attention_span_decayed']:.4f}")

    return analysis


def run_analysis():
    """运行分析示例。"""
    print("=" * 60)
    print("Context Memory Simulator - Analysis Demo")
    print("=" * 60)

    # 加载模型（如果可用）
    model = load_model()

    print("\n使用预定义 prompts 进行分析...")
    print(f"可用 prompts: {list(PREDEFINED_PROMPTS.keys())}")

    # 选择衰减函数
    print("\n选择衰减函数:")
    print("1. linear (线性)")
    print("2. exponential (指数)")
    print("3. sigmoid (Sigmoid)")
    print("4. inverse (反向)")

    try:
        choice = input("\n输入选项 (1-4, 默认=1): ").strip() or "1"
    except EOFError:
        choice = "1"

    decay_map = {"1": "linear", "2": "exponential", "3": "sigmoid", "4": "inverse"}
    decay_fn = decay_map.get(choice, "linear")

    # 分析所有 prompts
    print("\n" + "=" * 60)
    print("开始分析...")
    print("=" * 60)

    for prompt_name, prompt_data in PREDEFINED_PROMPTS.items():
        text = prompt_data["text"]
        analyze_prompt(text, decay_fn=decay_fn)

    print("\n" + "=" * 60)
    print("Analysis completed!")
    print("=" * 60)


def show_decay_comparison():
    """展示不同衰减函数的对比。"""
    print("=" * 60)
    print("Decay Function Comparison")
    print("=" * 60)

    from context_memory_simulator.core.simulator import ContextMemorySimulator
    from context_memory_simulator.utils.visualizer import (
        print_decay_curve,
        print_results_table,
    )

    # 测试 prompt
    prompt = "测试长上下文中的记忆衰减效应。"

    # 使用不同衰减函数
    results = []
    for decay_fn in ["linear", "exponential", "sigmoid", "inverse"]:
        simulator = ContextMemorySimulator(decay_fn=decay_fn)
        result = simulator.generate_with_memory(prompt, max_tokens=20)
        analysis = simulator.analyze_attention_patterns(prompt)
        result["analysis"] = analysis
        results.append(result)

    # 打印结果表
    print("\nResults Table:")
    print_results_table(results)

    # 绘制衰减曲线
    from context_memory_simulator.core.decay_functions import get_decay_function

    print("\nDecay Curves:")
    for decay_fn in ["linear", "exponential", "sigmoid", "inverse"]:
        decay_fn_impl = get_decay_function(decay_fn)
        print(f"\n{decay_fn}:")
        print_decay_curve(decay_fn_impl, max_positions=100, num_points=10)


if __name__ == "__main__":
    run_analysis()
