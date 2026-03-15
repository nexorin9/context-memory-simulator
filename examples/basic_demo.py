"""
Basic Demo

快速上手示例：加载模型、设置不同衰减函数、生成并比较输出。
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def basic_demo():
    """基础演示：使用不同衰减函数生成文本。"""
    print("=" * 60)
    print("Context Memory Simulator - Basic Demo")
    print("=" * 60)

    from context_memory_simulator.core.simulator import ContextMemorySimulator

    # 测试提示
    prompt = "分析以下文本的记忆衰减效应：这是一个用于测试记忆保留能力的长文本。"

    # 衰减函数列表
    decay_functions = ["linear", "exponential", "sigmoid", "inverse"]

    print(f"\nPrompt: {prompt[:50]}...")
    print("-" * 60)

    for decay_fn in decay_functions:
        print(f"\n[Decay: {decay_fn}]")
        try:
            # 创建模拟器
            simulator = ContextMemorySimulator(decay_fn=decay_fn)

            # 生成
            result = simulator.generate_with_memory(prompt, max_tokens=30)

            print(f"Context Length: {result['context_length']}")
            print(f"Response: {result['response'][:100]}...")
            print(f"Generation Time: N/A (simulated)")

        except Exception as e:
            print(f"Error: {e}")

    print("\n" + "=" * 60)
    print("Demo completed!")
    print("=" * 60)


def analyze_demo():
    """分析演示：分析 attention patterns。"""
    print("=" * 60)
    print("Context Memory Simulator - Analysis Demo")
    print("=" * 60)

    from context_memory_simulator.core.simulator import ContextMemorySimulator

    prompt = "测试文本：这是一段用于测试注意力模式分析的文本。"

    print(f"\nPrompt: {prompt}")
    print("-" * 60)

    # 使用不同衰减函数分析
    for decay_fn in ["linear", "exponential"]:
        print(f"\n[Decay: {decay_fn}]")
        try:
            simulator = ContextMemorySimulator(decay_fn=decay_fn)
            analysis = simulator.analyze_attention_patterns(prompt)

            print(f"Context Length: {analysis['context_length']}")
            print(f"Attention Entropy (decayed): {analysis['attention_entropy_decayed']:.4f}")
            print(f"Attention Span (decayed): {analysis['attention_span_decayed']:.4f}")

        except Exception as e:
            print(f"Error: {e}")

    print("\n" + "=" * 60)
    print("Analysis demo completed!")
    print("=" * 60)


def compare_demo():
    """对比演示：比较不同衰减函数。"""
    print("=" * 60)
    print("Context Memory Simulator - Compare Demo")
    print("=" * 60)

    from context_memory_simulator.core.simulator import ContextMemorySimulator

    prompt = "请分析长上下文中的记忆衰减效应。"

    print(f"\nPrompt: {prompt}")
    print("-" * 60)

    # 创建模拟器
    simulator = ContextMemorySimulator()

    # 对比不同衰减函数
    comparisons = simulator.compare_with_different_decays(
        prompt,
        decay_functions=["linear", "exponential", "sigmoid", "inverse"]
    )

    print("\nComparison Results:")
    print("-" * 60)
    for decay_name, output in comparisons.items():
        if "error" in output:
            print(f"{decay_name}: Error - {output['error']}")
        else:
            response_len = len(output.get("response", ""))
            print(f"{decay_name}: response_length={response_len}, context={output.get('context_length', 0)}")

    print("\n" + "=" * 60)
    print("Compare demo completed!")
    print("=" * 60)


if __name__ == "__main__":
    print("\n选择演示模式：")
    print("1. Basic Demo - 生成文本")
    print("2. Analysis Demo - 分析注意力")
    print("3. Compare Demo - 对比衰减函数")
    print("0. 运行所有演示")

    try:
        choice = input("\n输入选项 (0-3): ").strip()
    except EOFError:
        choice = "0"

    if choice == "1":
        basic_demo()
    elif choice == "2":
        analyze_demo()
    elif choice == "3":
        compare_demo()
    else:
        basic_demo()
        print("\n")
        analyze_demo()
        print("\n")
        compare_demo()
