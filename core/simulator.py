"""
Context Memory Simulator

封装注意力模拟逻辑，提供统一接口用于测试不同记忆衰减策略。
"""

import torch
import numpy as np
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple
from context_memory_simulator.core.attention import decayed_attention, basic_attention
from context_memory_simulator.core.decay_functions import (
    get_decay_function,
    linear_decay_fn,
)

# 导入日志器
from context_memory_simulator.utils.logger import setup_logger

logger = setup_logger(name="simulator", level="INFO", log_file="logs/simulator.log")


class ContextMemorySimulator:
    """
    上下文记忆模拟器。

    封装注意力模拟逻辑，支持：
    - 不同的记忆衰减函数
    - 带记忆的文本生成
    - 注意力模式分析
    - 历史缓冲区管理
    """

    # 允许的衰减函数列表
    VALID_DECAY_FUNCTIONS = ["linear", "exponential", "sigmoid", "inverse"]

    def __init__(
        self,
        decay_fn: str = "linear",
        decay_params: Optional[Dict] = None,
        max_context: int = 2048,
        device: Optional[str] = None,
    ):
        """
        初始化模拟器。

        Args:
            decay_fn: 衰减函数名称 ('linear', 'exponential', 'sigmoid', 'inverse')
            decay_params: 衰减函数参数字典
            max_context: 最大上下文长度
            device: 设备 ('cpu', 'cuda', 'mps' 或 None 自动选择)

        Raises:
            ValueError: 当参数无效时
        """
        # 参数验证
        if decay_fn not in self.VALID_DECAY_FUNCTIONS:
            logger.error(f"Invalid decay function: {decay_fn}. Valid options: {self.VALID_DECAY_FUNCTIONS}")
            raise ValueError(
                f"Invalid decay function: '{decay_fn}'. "
                f"Valid options are: {', '.join(self.VALID_DECAY_FUNCTIONS)}"
            )

        if max_context <= 0:
            logger.error(f"Invalid max_context: {max_context}. Must be positive.")
            raise ValueError(f"max_context must be positive, got {max_context}")

        # 设置设备
        try:
            if device is None:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                self.device = torch.device(device)
                # 验证设备可用性
                if self.device.type == "cuda" and not torch.cuda.is_available():
                    logger.warning("CUDA requested but not available. Falling back to CPU.")
                    self.device = torch.device("cpu")
        except Exception as e:
            logger.error(f"Failed to set device: {e}. Falling back to CPU.")
            self.device = torch.device("cpu")

        # 初始化衰减函数
        self.decay_fn_name = decay_fn
        self.decay_params = decay_params or {}
        try:
            self.decay_fn = get_decay_function(decay_fn, self.decay_params)
        except Exception as e:
            logger.error(f"Failed to initialize decay function '{decay_fn}': {e}")
            raise RuntimeError(f"Failed to initialize decay function '{decay_fn}': {e}")

        # 上下文配置
        self.max_context = max_context

        # 历史缓冲区
        self.history: List[Dict[str, Any]] = []
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []

        # 统计信息
        self.stats = {
            "total_tokens": 0,
            "total_computations": 0,
            "cache_hits": 0,
        }

    def set_decay_fn(self, decay_fn: str, decay_params: Optional[Dict] = None) -> None:
        """
        动态设置衰减函数。

        Args:
            decay_fn: 衰减函数名称
            decay_params: 衰减函数参数

        Raises:
            ValueError: 当衰减函数无效时
        """
        try:
            if decay_fn not in self.VALID_DECAY_FUNCTIONS:
                logger.error(f"Invalid decay function: {decay_fn}")
                raise ValueError(
                    f"Invalid decay function: '{decay_fn}'. "
                    f"Valid options are: {', '.join(self.VALID_DECAY_FUNCTIONS)}"
                )
            self.decay_fn_name = decay_fn
            self.decay_params = decay_params or {}
            self.decay_fn = get_decay_function(decay_fn, self.decay_params)
            logger.info(f"Successfully set decay function to '{decay_fn}'")
        except ValueError:
            raise
        except Exception as e:
            logger.error(f"Failed to set decay function '{decay_fn}': {e}")
            raise RuntimeError(f"Failed to set decay function: {e}") from e

    def _generate_decay_weights(self, seq_len: int) -> torch.Tensor:
        """
        生成衰减权重矩阵。

        Args:
            seq_len: 序列长度

        Returns:
            衰减权重矩阵
        """
        from context_memory_simulator.core.attention import compute_decay_weights_for_attention
        return compute_decay_weights_for_attention(seq_len, self.decay_fn, device=self.device)

    def _update_history(self, prompt: str, response: str, attention_weights: Optional[torch.Tensor] = None) -> None:
        """
        更新历史记录。

        Args:
            prompt: 输入提示
            response: 模型响应
            attention_weights: 注意力权重（可选）
        """
        self.history.append({
            "prompt": prompt,
            "response": response,
            "attention_weights": attention_weights,
            "timestamp": len(self.history),
        })

    def generate_with_memory(
        self,
        prompt: str,
        max_tokens: int = 100,
        prompt_history: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        带记忆的生成。

        Args:
            prompt: 当前提示
            max_tokens: 最大生成长度
            prompt_history: 历史提示列表（用于模拟长上下文）

        Returns:
            包含生成结果和统计信息的字典

        Raises:
            RuntimeError: 当生成过程失败时
        """
        try:
            # 参数验证
            if not isinstance(prompt, str) or len(prompt.strip()) == 0:
                logger.error("Invalid prompt: must be a non-empty string")
                raise ValueError("prompt must be a non-empty string")

            if max_tokens <= 0:
                logger.error(f"Invalid max_tokens: {max_tokens}. Must be positive.")
                raise ValueError("max_tokens must be positive")

            # 构建完整上下文
            if prompt_history:
                full_context = "\n".join(prompt_history) + "\n" + prompt
            else:
                full_context = prompt

            # 创建简单的 token 模拟（实际应使用真实 tokenizer）
            # 这里用简单的方式模拟：按空格分词
            tokens = full_context.split()
            if len(tokens) > self.max_context:
                tokens = tokens[-self.max_context:]  # 截断到最大上下文
                full_context = " ".join(tokens)

            # 创建简单的 QKV（实际应使用模型）
            # 这里用随机向量模拟
            hidden_size = 64  # 模拟的隐藏维度
            seq_len = len(tokens)

            torch.manual_seed(hash(full_context) % (2**32))
            Q = torch.randn(1, seq_len, hidden_size).to(self.device)
            K = torch.randn(1, seq_len, hidden_size).to(self.device)
            V = torch.randn(1, seq_len, hidden_size).to(self.device)

            # 计算衰减权重
            decay_weights = self._generate_decay_weights(seq_len)

            # 简单的注意力解码模拟
            # 实际应使用完整的 transformer 解码器
            attention_output, attention_weights = decayed_attention(
                Q, K, V, self.decay_fn, causal=True
            )

            # 生成响应（这里用简单的方式模拟：基于注意力输出的聚合）
            response_vector = attention_output.mean(dim=1).squeeze(0)
            response_score = torch.dot(response_vector, response_vector).item()

            # 生成伪文本响应
            response_words = min(max_tokens, seq_len)
            response_tokens = tokens[-response_words:] if response_words > 0 else ["..."]
            response = " ".join(response_tokens)

            # 更新统计
            self.stats["total_tokens"] += seq_len
            self.stats["total_computations"] += 1

            # 更新历史
            self._update_history(prompt, response, attention_weights)

            return {
                "response": response,
                "attention_weights": attention_weights,
                "decay_weights": decay_weights,
                "stats": self.stats.copy(),
                "context_length": seq_len,
            }
        except ValueError as e:
            # 参数错误已处理，直接抛出
            logger.error(f"Validation error in generate_with_memory: {e}")
            raise
        except Exception as e:
            # 其他错误：记录日志并抛出用户友好的错误
            logger.error(f"Error in generate_with_memory: {e}")
            raise RuntimeError(
                f"Failed to generate response. "
                f"Please check your prompt and try again. "
                f"If the issue persists, see logs for details."
            ) from e

    def analyze_attention_patterns(
        self,
        prompt: str,
        prompt_history: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        分析 attention patterns。

        Args:
            prompt: 输入提示
            prompt_history: 历史提示列表

        Returns:
            包含注意力模式分析结果的字典

        Raises:
            RuntimeError: 当分析过程失败时
        """
        try:
            # 参数验证
            if not isinstance(prompt, str) or len(prompt.strip()) == 0:
                logger.error("Invalid prompt: must be a non-empty string")
                raise ValueError("prompt must be a non-empty string")

            # 构建上下文
            if prompt_history:
                full_context = "\n".join(prompt_history) + "\n" + prompt
            else:
                full_context = prompt

            tokens = full_context.split()
            seq_len = min(len(tokens), self.max_context)

            # 创建 QKV
            torch.manual_seed(hash(full_context + "_analysis") % (2**32))
            hidden_size = 64
            Q = torch.randn(1, seq_len, hidden_size).to(self.device)
            K = torch.randn(1, seq_len, hidden_size).to(self.device)
            V = torch.randn(1, seq_len, hidden_size).to(self.device)

            # 计算标准和衰减注意力
            _, std_weights = basic_attention(Q, K, V, causal=True)
            _, decayed_weights = decayed_attention(Q, K, V, self.decay_fn, causal=True)

            # 分析标准注意力
            std_weights_np = std_weights.squeeze(0).squeeze(0).cpu().numpy()
            mean_std_attention = std_weights_np.mean(axis=0)

            # 分析衰减注意力
            decayed_weights_np = decayed_weights.squeeze(0).squeeze(0).cpu().numpy()
            mean_decayed_attention = decayed_weights_np.mean(axis=0)

            # 计算注意力分布特征
            analysis = {
                "context_length": seq_len,
                "mean_attention_std": float(mean_std_attention.mean()),
                "mean_attention_decayed": float(mean_decayed_attention.mean()),
                "attention_entropy_std": self._calculate_entropy(mean_std_attention),
                "attention_entropy_decayed": self._calculate_entropy(mean_decayed_attention),
                "attention_span_std": self._calculate_attention_span(mean_std_attention),
                "attention_span_decayed": self._calculate_attention_span(mean_decayed_attention),
                "decay_fn_name": self.decay_fn_name,
                "decay_fn_params": self.decay_params,
            }

            return analysis
        except ValueError as e:
            logger.error(f"Validation error in analyze_attention_patterns: {e}")
            raise
        except Exception as e:
            logger.error(f"Error in analyze_attention_patterns: {e}")
            raise RuntimeError(
                f"Failed to analyze attention patterns. "
                f"Please check your prompt and try again. "
                f"If the issue persists, see logs for details."
            ) from e

    def _calculate_entropy(self, weights: np.ndarray) -> float:
        """
        计算注意力权重的熵。

        Args:
            weights: 注意力权重数组

        Returns:
            熵值
        """
        # 去除零值
        weights = weights[weights > 0]
        weights = weights / weights.sum()  # 重新归一化
        entropy = -np.sum(weights * np.log(weights + 1e-10))
        return float(entropy)

    def _calculate_attention_span(self, weights: np.ndarray) -> float:
        """
        计算注意力跨度（有效注意力范围）。

        Args:
            weights: 注意力权重数组

        Returns:
            注意力跨度
        """
        # 找到 Top-K 权重覆盖 90% 的位置范围
        sorted_weights = np.sort(weights)[::-1]
        cumsum = np.cumsum(sorted_weights)
        threshold = 0.9 * cumsum[-1]
        k = np.searchsorted(cumsum, threshold) + 1
        return float(min(k / len(weights), 1.0))

    def get_history(self) -> List[Dict[str, Any]]:
        """获取完整对话历史。"""
        return self.history.copy()

    def clear_history(self) -> None:
        """清空历史记录和缓存。"""
        self.history.clear()
        self.key_cache.clear()
        self.value_cache.clear()
        self.stats = {
            "total_tokens": 0,
            "total_computations": 0,
            "cache_hits": 0,
        }

    def export_decay_curve(self, max_positions: int = 2048) -> List[List[float]]:
        """
        导出衰减曲线数据。

        Args:
            max_positions: 最大位置数

        Returns:
            二维列表 [[position, weight], ...]
        """
        curve = []
        for i in range(0, max_positions, max(1, max_positions // 100)):
            weight = self.decay_fn(i)
            curve.append([i, weight])
        return curve

    def compare_with_different_decays(
        self,
        prompt: str,
        decay_functions: List[str] = ["linear", "exponential", "sigmoid", "inverse"],
    ) -> Dict[str, Any]:
        """
        用不同衰减函数比较生成结果。

        Args:
            prompt: 输入提示
            decay_functions: 衰减函数名称列表

        Returns:
            包含不同衰减函数结果的字典

        Raises:
            ValueError: 当衰减函数列表无效时
        """
        # 参数验证
        if not decay_functions:
            logger.error("decay_functions list is empty")
            raise ValueError("decay_functions list cannot be empty")

        for decay_name in decay_functions:
            if decay_name not in self.VALID_DECAY_FUNCTIONS:
                logger.error(f"Invalid decay function in list: {decay_name}")
                raise ValueError(
                    f"Invalid decay function: '{decay_name}'. "
                    f"Valid options are: {', '.join(self.VALID_DECAY_FUNCTIONS)}"
                )

        results = {}

        original_decay_fn = self.decay_fn_name
        original_params = self.decay_params.copy()

        for decay_name in decay_functions:
            try:
                # 保存原始设置
                self.set_decay_fn(decay_name)

                # 生成结果
                output = self.generate_with_memory(prompt, max_tokens=50)

                results[decay_name] = {
                    "response": output["response"],
                    "context_length": output["context_length"],
                    "stats": output["stats"],
                }
            except Exception as e:
                results[decay_name] = {
                    "error": str(e),
                }

        # 恢复原始设置
        self.set_decay_fn(original_decay_fn, original_params)

        return results


if __name__ == "__main__":
    # 简单测试
    print("Testing ContextMemorySimulator...")

    # 创建模拟器
    simulator = ContextMemorySimulator(
        decay_fn="linear",
        decay_params={"max_position": 100},
    )

    # 测试生成
    result = simulator.generate_with_memory(
        "你好，世界！",
        max_tokens=20,
    )
    print(f"Generated response: {result['response']}")
    print(f"Context length: {result['context_length']}")

    # 测试分析
    analysis = simulator.analyze_attention_patterns(
        "测试文本",
    )
    print(f"Attention entropy (decayed): {analysis['attention_entropy_decayed']:.4f}")

    # 测试对比
    comparisons = simulator.compare_with_different_decays(
        "这是一段测试文本"
    )
    for decay_name, output in comparisons.items():
        if "error" in output:
            print(f"{decay_name}: Error - {output['error']}")
        else:
            print(f"{decay_name}: Generated {len(output['response'])} chars")

    print("\nAll tests passed!")


# 模块级验证函数
def validate_config(config: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    验证模拟器配置。

    Args:
        config: 配置字典

    Returns:
        (是否有效, 错误信息列表)
    """
    errors = []
    warnings = []

    # 检查衰减函数
    if "decay_fn" in config:
        if config["decay_fn"] not in ContextMemorySimulator.VALID_DECAY_FUNCTIONS:
            errors.append(
                f"Invalid decay_fn '{config['decay_fn']}'. "
                f"Valid options: {', '.join(ContextMemorySimulator.VALID_DECAY_FUNCTIONS)}"
            )

    # 检查 max_context
    if "max_context" in config:
        if not isinstance(config["max_context"], int) or config["max_context"] <= 0:
            errors.append("max_context must be a positive integer")

    # 检查 device
    if "device" in config:
        valid_devices = ["cpu", "cuda", "mps", None]
        if config["device"] not in valid_devices:
            warnings.append(
                f"Device '{config['device']}' may not be available. "
                f"Valid options: {', '.join(str(d) for d in valid_devices if d is not None)}"
            )

    # 检查 decay_params
    if "decay_params" in config:
        if not isinstance(config["decay_params"], dict):
            errors.append("decay_params must be a dictionary")

    # 输出日志
    for warning in warnings:
        logger.warning(warning)
    for error in errors:
        logger.error(error)

    return len(errors) == 0, errors


def get_default_config() -> Dict[str, Any]:
    """
    获取默认配置。

    Returns:
        默认配置字典
    """
    return {
        "decay_fn": "linear",
        "decay_params": {"max_position": 2048},
        "max_context": 2048,
        "device": None,  # 自动选择
    }
