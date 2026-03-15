"""
Tests for attention computation module.
"""

import pytest
import torch
from context_memory_simulator.core.attention import (
    basic_attention,
    scaled_dot_product_attention,
    multi_head_attention,
)


class TestScaledDotProductAttention:
    """Test scaled dot product attention computation."""

    def test_output_shape(self):
        """Test that output has correct shape."""
        batch_size = 2
        num_heads = 4
        query_len = 8
        key_len = 8
        head_dim = 16

        Q = torch.randn(batch_size, num_heads, query_len, head_dim)
        K = torch.randn(batch_size, num_heads, key_len, head_dim)
        V = torch.randn(batch_size, num_heads, key_len, head_dim)

        output, attention_weights = scaled_dot_product_attention(Q, K, V)

        assert output.shape == (batch_size, num_heads, query_len, head_dim)
        assert attention_weights.shape == (batch_size, num_heads, query_len, key_len)

    def test_attention_weights_sum_to_one(self):
        """Test that attention weights sum to 1 along key dimension."""
        batch_size = 2
        num_heads = 2
        query_len = 5
        key_len = 5
        head_dim = 8

        Q = torch.randn(batch_size, num_heads, query_len, head_dim)
        K = torch.randn(batch_size, num_heads, key_len, head_dim)
        V = torch.randn(batch_size, num_heads, key_len, head_dim)

        output, attention_weights = scaled_dot_product_attention(Q, K, V)

        # Should sum to 1 along key dimension (dim=-1)
        weights_sum = attention_weights.sum(dim=-1)
        assert torch.allclose(weights_sum, torch.ones_like(weights_sum), atol=1e-6)

    def test_causal_masking(self):
        """Test that causal attention masks future positions."""
        batch_size = 1
        num_heads = 1
        seq_len = 4
        head_dim = 8

        Q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        K = torch.randn(batch_size, num_heads, seq_len, head_dim)
        V = torch.randn(batch_size, num_heads, seq_len, head_dim)

        output, attention_weights = scaled_dot_product_attention(Q, K, V, is_causal=True)

        # After softmax, upper triangle should be 0 (no future attention)
        assert torch.allclose(attention_weights, attention_weights.tril())

    def test numerical_stability(self):
        """Test numerical stability with extreme values."""
        batch_size = 1
        num_heads = 1
        query_len = 4
        key_len = 4
        head_dim = 8

        # Large values that could cause overflow
        Q = torch.randn(batch_size, num_heads, query_len, head_dim) * 10
        K = torch.randn(batch_size, num_heads, key_len, head_dim) * 10
        V = torch.randn(batch_size, num_heads, key_len, head_dim)

        # Should not raise any errors
        output, attention_weights = scaled_dot_product_attention(Q, K, V)

        assert not torch.isnan(output).any()
        assert not torch.isnan(attention_weights).any()


class TestBasicAttention:
    """Test basic attention computation."""

    def test_output_shape_3d(self):
        """Test output shape for 3D input (single head)."""
        batch_size = 2
        seq_len = 8
        hidden_size = 64

        Q = torch.randn(batch_size, seq_len, hidden_size)
        K = torch.randn(batch_size, seq_len, hidden_size)
        V = torch.randn(batch_size, seq_len, hidden_size)

        output, attention_weights = basic_attention(Q, K, V)

        assert output.shape == (batch_size, seq_len, hidden_size)
        # Single head: (batch_size, 1, seq_len, seq_len)
        assert attention_weights.shape == (batch_size, 1, seq_len, seq_len)

    def test(batch_size=2, seq_len=8, hidden_size=64):
        """Test with different input shapes."""
        Q = torch.randn(batch_size, seq_len, hidden_size)
        K = torch.randn(batch_size, seq_len, hidden_size)
        V = torch.randn(batch_size, seq_len, hidden_size)

        output, _ = basic_attention(Q, K, V)
        assert output.shape == (batch_size, seq_len, hidden_size)


class TestMultiHeadAttention:
    """Test multi-head attention computation."""

    def test_output_shape(self):
        """Test output shape for multi-head attention."""
        batch_size = 2
        seq_len = 8
        hidden_size = 64
        num_heads = 4

        Q = torch.randn(batch_size, seq_len, hidden_size)
        K = torch.randn(batch_size, seq_len, hidden_size)
        V = torch.randn(batch_size, seq_len, hidden_size)

        output, attention_weights = multi_head_attention(Q, K, V, num_heads)

        assert output.shape == (batch_size, seq_len, hidden_size)
        assert attention_weights.shape == (batch_size, num_heads, seq_len, seq_len)

    def test_head_dimension_divisible(self):
        """Test that hidden_size must be divisible by num_heads."""
        batch_size = 2
        seq_len = 8
        hidden_size = 65  # Not divisible by 4
        num_heads = 4

        Q = torch.randn(batch_size, seq_len, hidden_size)
        K = torch.randn(batch_size, seq_len, hidden_size)
        V = torch.randn(batch_size, seq_len, hidden_size)

        with pytest.raises(ValueError):
            multi_head_attention(Q, K, V, num_heads)

    def test_multi_head_equals_single_head(self):
        """Test that multi-head with 1 head equals single head attention."""
        batch_size = 2
        seq_len = 8
        hidden_size = 64

        Q = torch.randn(batch_size, seq_len, hidden_size)
        K = torch.randn(batch_size, seq_len, hidden_size)
        V = torch.randn(batch_size, seq_len, hidden_size)

        # Use seed for reproducibility
        torch.manual_seed(42)
        output_single, _ = basic_attention(Q, K, V)

        torch.manual_seed(42)
        output_multi, _ = multi_head_attention(Q, K, V, num_heads=1)

        assert torch.allclose(output_single, output_multi, atol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
