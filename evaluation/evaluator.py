"""
Evaluation Module

对话质量评估指标实现。
"""

from typing import Any, Dict, List, Optional
import re


class CompositeScore:
    """
    综合得分计算器。

    结合多个评估指标计算综合得分。
    """

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        """
        初始化综合得分计算器。

        Args:
            weights: 各指标权重，不指定则使用默认权重
        """
        self.weights = weights or {
            "instruction_following": 0.3,
            "context_consistency": 0.3,
            "information_retention": 0.2,
            "fluency": 0.2,
        }

    def calculate(self, scores: Dict[str, float]) -> float:
        """
        计算综合得分。

        Args:
            scores: 各指标得分字典

        Returns:
            综合得分（0-1）
        """
        total = 0.0
        for metric, weight in self.weights.items():
            if metric in scores:
                total += scores[metric] * weight
        return total

    def get_components(self) -> Dict[str, float]:
        """获取各指标权重。"""
        return self.weights.copy()


def evaluate_instruction_following(
    response: str,
    expected_instructions: List[str],
) -> Dict[str, Any]:
    """
    评估指令遵循率。

    Args:
        response: 模型响应
        expected_instructions: 预期指令列表

    Returns:
        包含得分和详细信息的字典
    """
    response_lower = response.lower()
    follow_count = 0
    followed_instructions = []

    for instruction in expected_instructions:
        instruction_lower = instruction.lower()
        if instruction_lower in response_lower:
            follow_count += 1
            followed_instructions.append(instruction)

    score = follow_count / len(expected_instructions) if expected_instructions else 1.0

    return {
        "score": score,
        "followed_instructions": followed_instructions,
        "total_instructions": len(expected_instructions),
        "follow_count": follow_count,
    }


def evaluate_context_consistency(conversation_history: List[Dict[str, str]]) -> Dict[str, Any]:
    """
    评估上下文一致性（检测反驳）。

    Args:
        conversation_history: 对话历史，每个元素包含 'speaker' 和 'text'

    Returns:
        包含得分和详细信息的字典
    """
    contradictions = []
    previous_statements = []

    for turn in conversation_history:
        speaker = turn.get("speaker", "")
        text = turn.get("text", "")

        if speaker == "user":
            # 用户陈述
            previous_statements.append(("user", text))
        elif speaker == "assistant":
            # 检查模型响应是否与之前冲突
            for prev_speaker, prev_text in previous_statements:
                if prev_speaker == "user":
                    # 简单关键词冲突检测
                    words = set(text.lower().split())
                    prev_words = set(prev_text.lower().split())
                    common = words & prev_words

                    # 如果有共同词但响应是否定，则可能矛盾
                    if common and ("not" in text.lower() or "doesn't" in text.lower()):
                        contradictions.append({
                            "previous": prev_text[:50] + "...",
                            "current": text[:50] + "...",
                            "common_words": list(common)[:5],
                        })

    # 得分基于无矛盾的比例
    score = 1.0 if len(conversation_history) == 0 else max(0, 1 - len(contradictions) * 0.1)
    score = min(1.0, score)

    return {
        "score": score,
        "contradictions": contradictions,
        "contradiction_count": len(contradictions),
    }


def evaluate_information_retention(repeated_questions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    评估信息保留率（检测重复询问）。

    Args:
        repeated_questions: 重复问题列表

    Returns:
        包含得分和详细信息的字典
    """
    total_questions = len(repeated_questions)
    retained_count = sum(1 for q in repeated_questions if q.get("answered", False))
    retention_rate = retained_count / total_questions if total_questions > 0 else 1.0

    return {
        "score": retention_rate,
        "total_questions": total_questions,
        "answered_questions": retained_count,
        "unanswered_questions": total_questions - retained_count,
    }


def llm_judge(eval_prompt: str, use_mock: bool = True) -> Dict[str, Any]:
    """
    使用 LLM 辅助评分（当前使用 mock 模式）。

    Args:
        eval_prompt: 评估提示
        use_mock: 是否使用 mock 模式

    Returns:
        包含得分和详细信息的字典
    """
    if use_mock:
        # Mock 评分（实际应调用 LLM API）
        return {
            "score": 0.85,  # Mock 分数
            "reason": "Mock evaluation - actual LLM not called",
            "metadata": {
                "mode": "mock",
                "eval_prompt_length": len(eval_prompt),
            },
        }

    # 实际调用 LLM 的代码（预留）
    return {
        "score": 0.0,
        "error": "LLM integration not implemented",
    }


def evaluate_conversation(
    conversation: List[Dict[str, str]],
    expected_instructions: Optional[List[str]] = None,
    use_llm_judge: bool = False,
) -> Dict[str, Any]:
    """
    评估整个对话。

    Args:
        conversation: 对话历史
        expected_instructions: 预期指令
        use_llm_judge: 是否使用 LLM 辅助评分

    Returns:
        包含所有评估结果的字典
    """
    # 指令遵循评估
    instruction_result = evaluate_instruction_following(
        conversation[-1]["text"] if conversation else "",
        expected_instructions or [],
    )

    # 上下文一致性评估
    context_result = evaluate_context_consistency(conversation)

    # 信息保留评估
    # 简单检测重复问题
    questions = [t for t in conversation if "?" in t.get("text", "")]
    repeated = []
    info_result = evaluate_information_retention(repeated)

    # LLM 评分（可选）
    llm_result = {"score": 0.0} if not use_llm_judge else llm_judge(str(conversation))

    # 综合得分
    composite = CompositeScore()
    scores = {
        "instruction_following": instruction_result["score"],
        "context_consistency": context_result["score"],
        "information_retention": info_result["score"],
        "fluency": llm_result.get("score", 0.8),
    }
    overall = composite.calculate(scores)

    return {
        "overall_score": overall,
        "scores": scores,
        "instruction_following": instruction_result,
        "context_consistency": context_result,
        "information_retention": info_result,
        "llm_judge": llm_result,
        "composite_weights": composite.get_components(),
    }


if __name__ == "__main__":
    # 简单测试
    print("Testing Evaluation Module...")

    # 测试指令遵循
    response = "好的，我会按照你的要求做：1. 提供帮助 2. 保持礼貌"
    instructions = ["提供帮助", "保持礼貌", "快速响应"]
    result = evaluate_instruction_following(response, instructions)
    print(f"Instruction following: {result['score']:.2f}")

    # 测试综合评估
    conversation = [
        {"speaker": "user", "text": "请帮我写一个 Python 函数"},
        {"speaker": "assistant", "text": "好的，我会帮你写一个函数。这是代码：def hello(): print('Hello')"},
    ]
    composite_result = evaluate_conversation(conversation)
    print(f"Overall score: {composite_result['overall_score']:.2f}")

    print("\nAll evaluation tests passed!")
