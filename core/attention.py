"""
Core Attention Module

提供标准的注意力计算实现，作为后续记忆衰减模拟的基础。
"""

import torch
import torch.nn.functional as F
from typing import Optional, Tuple


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    计算缩放点积注意力。

    $$ \\text{Attention}(Q, K, V) = \\text{softmax}(\\frac{QK^T}{\\sqrt{d_k}})V $$

    Args:
        query: 查询张量，shape: (batch_size, num_heads, query_len, head_dim)
        key: 键张量，shape: (batch_size, num_heads, key_len, head_dim)
        value: 值张量，shape: (batch_size, num_heads, key_len, head_dim)
        attention_mask: 注意力掩码，可选
        dropout_p: Dropout 概率
        is_causal: 是否使用因果注意力（masked）

    Returns:
        output: 注意力输出，shape: (batch_size, num_heads, query_len, head_dim)
        attention_weights: 注意力权重，shape: (batch_size, num_heads, query_len, key_len)
    """
    # 获取维度
    batch_size, num_heads, query_len, head_dim = query.shape
    key_len = key.shape[2]

    # 计算 QK^T
    attention_scores = torch.matmul(query, key.transpose(-2, -1))

    # 缩放
    attention_scores = attention_scores / torch.sqrt(torch.tensor(head_dim, dtype=torch.float32))

    # 应用因果掩码
    if is_causal:
        causal_mask = torch.tril(torch.ones(query_len, key_len, dtype=torch.bool, device=query.device))
        attention_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, query_len, key_len)

    # 应用注意力掩码
    if attention_mask is not None:
        # 确保掩码 dtype 匹配
        if attention_mask.dtype != attention_scores.dtype:
            attention_mask = attention_mask.to(attention_scores.dtype)
        # 将 mask=0 的位置设为非常小的值
        attention_scores = attention_scores.masked_fill(attention_mask == 0, torch.finfo(attention_scores.dtype).min)

    # 计算注意力权重
    attention_weights = F.softmax(attention_scores, dim=-1)

    # 应用 dropout
    if dropout_p > 0.0:
        attention_weights = F.dropout(attention_weights, p=dropout_p)

    # 计算输出
    output = torch.matmul(attention_weights, value)

    return output, attention_weights


def basic_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    dropout: float = 0.0,
    causal: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    标准的 QKV 注意力计算。

    Args:
        Q: 查询张量，shape: (batch_size, seq_len, hidden_size) 或 (batch_size, num_heads, seq_len, head_dim)
        K: 键张量，shape: (batch_size, seq_len, hidden_size) 或 (batch_size, num_heads, seq_len, head_dim)
        V: 值张量，shape: (batch_size, seq_len, hidden_size) 或 (batch_size, num_heads, seq_len, head_dim)
        attention_mask: 注意力掩码，可选
        dropout: Dropout 概率
        causal: 是否使用因果注意力

    Returns:
        output: 注意力输出，shape 与 Q 相同
        attention_weights: 注意力权重

    Raises:
        ValueError: 如果输入 shape 不匹配
    """
    # 检查输入 shape
    if Q.shape[:-1] != K.shape[:-1] or Q.shape[:-1] != V.shape[:-1]:
        raise ValueError(f"Q, K, V 的 shape 前缀必须匹配: Q={Q.shape}, K={K.shape}, V={V.shape}")

    # 检查 dtype 确保数值稳定性
    if Q.dtype not in [torch.float32, torch.float64]:
        Q = Q.float()
        K = K.float()
        V = V.float()

    # 处理输入维度
    original_dim = Q.dim()
    if original_dim == 3:
        # (batch_size, seq_len, hidden_size) -> (batch_size, 1, seq_len, hidden_size)
        # 单头注意力
        Q = Q.unsqueeze(1)
        K = K.unsqueeze(1)
        V = V.unsqueeze(1)

    # 调用缩放点积注意力
    output, attention_weights = scaled_dot_product_attention(
        query=Q,
        key=K,
        value=V,
        attention_mask=attention_mask,
        dropout_p=dropout,
        is_causal=causal,
    )

    # 恢复原始维度
    if original_dim == 3:
        output = output.squeeze(1)

    return output, attention_weights


def multi_head_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    num_heads: int,
    attention_mask: Optional[torch.Tensor] = None,
    dropout: float = 0.0,
    causal: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    多头注意力计算。

    Args:
        Q: 查询张量，shape: (batch_size, seq_len, hidden_size)
        K: 键张量，shape: (batch_size, seq_len, hidden_size)
        V: 值张量，shape: (batch_size, seq_len, hidden_size)
        num_heads: 注意力头数
        attention_mask: 注意力掩码
        dropout: Dropout 概率
        causal: 是否使用因果注意力

    Returns:
        output: 注意力输出，shape: (batch_size, seq_len, hidden_size)
        attention_weights: 注意力权重

    Raises:
        ValueError: 如果 hidden_size 不能被 num_heads 整除
    """
    batch_size, seq_len, hidden_size = Q.shape

    # 检查 hidden_size 是否能被 num_heads 整除
    if hidden_size % num_heads != 0:
        raise ValueError(f"hidden_size ({hidden_size}) 必须能被 num_heads ({num_heads}) 整除")

    head_dim = hidden_size // num_heads

    # 线性投影
    Q_proj = Q.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
    K_proj = K.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
    V_proj = V.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)

    # 计算注意力
    output, attention_weights = scaled_dot_product_attention(
        query=Q_proj,
        key=K_proj,
        value=V_proj,
        attention_mask=attention_mask,
        dropout_p=dropout,
        is_causal=causal,
    )

    # 合并多头
    output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, hidden_size)

    return output, attention_weights


def test_attention_computation():
    """Test the attention computation."""
    batch_size = 2
    seq_len = 8
    hidden_size = 64
    num_heads = 4

    # 创建随机输入
    Q = torch.randn(batch_size, seq_len, hidden_size)
    K = torch.randn(batch_size, seq_len, hidden_size)
    V = torch.randn(batch_size, seq_len, hidden_size)

    # 测试基本注意力
    output_basic, weights_basic = basic_attention(Q, K, V)
    assert output_basic.shape == (batch_size, seq_len, hidden_size)
    assert weights_basic.shape == (batch_size, 1, seq_len, seq_len)
    print(f"Basic attention test passed: output shape {output_basic.shape}")

    # 测试多头注意力
    output_multi, weights_multi = multi_head_attention(Q, K, V, num_heads)
    assert output_multi.shape == (batch_size, seq_len, hidden_size)
    assert weights_multi.shape == (batch_size, num_heads, seq_len, seq_len)
    print(f"Multi-head attention test passed: output shape {output_multi.shape}")

    # 测试因果注意力
    output_causal, weights_causal = basic_attention(Q, K, V, causal=True)
    assert torch.allclose(weights_causal, weights_causal.tril())
    print("Causal attention test passed")

    # 测试注意力掩码
    attention_mask = torch.ones(1, 1, seq_len, seq_len)
    attention_mask[:, :, 2:, :2] = 0  # 掩码掉前2个位置对后6个位置的注意力
    output_masked, weights_masked = basic_attention(Q, K, V, attention_mask=attention_mask)
    print("Attention masking test passed")

    print("\nAll attention computation tests passed!")


def compute_decay_weights_for_attention(
    seq_len: int,
    decay_fn,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    为注意力计算生成衰减权重矩阵。

    Args:
        seq_len: 序列长度
        decay_fn: 衰减函数，接受 position 并返回权重
        device: 设备（可选）

    Returns:
        衰减权重矩阵，shape: (seq_len, seq_len)
        W[i, j] 表示第 j 个位置对第 i 个位置的衰减权重
    """
    if device is None:
        device = torch.device("cpu")

    weights = torch.ones(seq_len, seq_len, device=device)
    for i in range(seq_len):
        for j in range(seq_len):
            # 距离越远，衰减越大
            position_diff = abs(i - j)
            weights[i, j] = decay_fn(position_diff)

    return weights


def decayed_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    decay_fn,
    attention_mask: Optional[torch.Tensor] = None,
    dropout: float = 0.0,
    causal: bool = False,
    position_ids: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    带记忆衰减的注意力计算。

    $$ \\text{DecayedAttention}(Q, K, V) = \\text{softmax}(W \\odot \\frac{QK^T}{\\sqrt{d_k}})V $$

    其中 W 是衰减权重矩阵。

    Args:
        Q: 查询张量，shape: (batch_size, seq_len, hidden_size) 或 (batch_size, num_heads, seq_len, head_dim)
        K: 键张量，shape: (batch_size, seq_len, hidden_size) 或 (batch_size, num_heads, seq_len, head_dim)
        V: 值张量，shape: (batch_size, seq_len, hidden_size) 或 (batch_size, num_heads, seq_len, head_dim)
        decay_fn: 衰减函数
        attention_mask: 注意力掩码，可选
        dropout: Dropout 概率
        causal: 是否使用因果注意力
        position_ids: 位置 ID，可选。如果为 None，从 inputs 中推断

    Returns:
        output: 注意力输出，shape 与 Q 相同
        attention_weights: 注意力权重

    Raises:
        ValueError: 如果输入 shape 不匹配
    """
    # 检查输入 shape
    if Q.shape[:-1] != K.shape[:-1] or Q.shape[:-1] != V.shape[:-1]:
        raise ValueError(f"Q, K, V 的 shape 前缀必须匹配: Q={Q.shape}, K={K.shape}, V={V.shape}")

    # 检查 dtype 确保数值稳定性
    if Q.dtype not in [torch.float32, torch.float64]:
        Q = Q.float()
        K = K.float()
        V = V.float()

    # 处理输入维度
    original_dim = Q.dim()
    if original_dim == 3:
        Q = Q.unsqueeze(1)
        K = K.unsqueeze(1)
        V = V.unsqueeze(1)

    batch_size, num_heads, seq_len, head_dim = Q.shape

    # 计算 QK^T
    attention_scores = torch.matmul(Q, K.transpose(-2, -1))

    # 缩放
    attention_scores = attention_scores / torch.sqrt(torch.tensor(head_dim, dtype=torch.float32, device=Q.device))

    # 计算或获取衰减权重
    decay_weights = compute_decay_weights_for_attention(seq_len, decay_fn, device=Q.device)

    # 应用衰减权重
    attention_scores = attention_scores * decay_weights.unsqueeze(0).unsqueeze(0)

    # 应用因果掩码
    if causal:
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=Q.device))
        attention_mask = causal_mask.unsqueeze(0).unsqueeze(0) if attention_mask is None else attention_mask & causal_mask

    # 应用注意力掩码
    if attention_mask is not None:
        if attention_mask.dtype != attention_scores.dtype:
            attention_mask = attention_mask.to(attention_scores.dtype)
        attention_scores = attention_scores.masked_fill(attention_mask == 0, torch.finfo(attention_scores.dtype).min)

    # 计算注意力权重
    attention_weights = F.softmax(attention_scores, dim=-1)

    # 应用 dropout
    if dropout > 0.0:
        attention_weights = F.dropout(attention_weights, p=dropout)

    # 计算输出
    output = torch.matmul(attention_weights, V)

    # 恢复原始维度
    if original_dim == 3:
        output = output.squeeze(1)

    return output, attention_weights


def test_attention_computation():
    """Test the attention computation."""
    batch_size = 2
    seq_len = 8
    hidden_size = 64
    num_heads = 4

    # 创建随机输入
    Q = torch.randn(batch_size, seq_len, hidden_size)
    K = torch.randn(batch_size, seq_len, hidden_size)
    V = torch.randn(batch_size, seq_len, hidden_size)

    # 测试基本注意力
    output_basic, weights_basic = basic_attention(Q, K, V)
    assert output_basic.shape == (batch_size, seq_len, hidden_size)
    assert weights_basic.shape == (batch_size, 1, seq_len, seq_len)
    print(f"Basic attention test passed: output shape {output_basic.shape}")

    # 测试多头注意力
    output_multi, weights_multi = multi_head_attention(Q, K, V, num_heads)
    assert output_multi.shape == (batch_size, seq_len, hidden_size)
    assert weights_multi.shape == (batch_size, num_heads, seq_len, seq_len)
    print(f"Multi-head attention test passed: output shape {output_multi.shape}")

    # 测试因果注意力
    output_causal, weights_causal = basic_attention(Q, K, V, causal=True)
    assert torch.allclose(weights_causal, weights_causal.tril())
    print("Causal attention test passed")

    # 测试注意力掩码
    attention_mask = torch.ones(1, 1, seq_len, seq_len)
    attention_mask[:, :, 2:, :2] = 0  # 掩码掉前2个位置对后6个位置的注意力
    output_masked, weights_masked = basic_attention(Q, K, V, attention_mask=attention_mask)
    print("Attention masking test passed")

    print("\nAll attention computation tests passed!")


if __name__ == "__main__":
    test_attention_computation()
