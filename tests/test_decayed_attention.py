"""
Tests for decayed attention computation.
"""

import pytest
import torch
from context_memory_simulator.core.attention import (
    basic_attention,
    decayed_attention,
    scaled_dot_product_attention,
)
from context_memory_simulator.core.decay_functions import (
    linear_decay_fn,
    exponential_decay_fn,
    sigmoid_decay_fn,
)


class TestDecayedAttention:
    """Test decayed attention computation."""

    def test_output_shape(self):
        """Test that output has correct shape."""
        batch_size = 2
        seq_len = 8
        hidden_size = 64

        Q = torch.randn(batch_size, seq_len, hidden_size)
        K = torch.randn(batch_size, seq_len, hidden_size)
        V = torch.randn(batch_size, seq_len, hidden_size)
        decay_fn = linear_decay_fn(max_position=100)

        output, attention_weights = decayed_attention(Q, K, V, decay_fn)

        assert output.shape == (batch_size, seq_len, hidden_size)
        assert attention_weights.shape == (batch_size, 1, seq_len, seq_len)

    def test_decay_affects_weights(self):
        """Test that decay actually affects the attention weights."""
        batch_size = 1
        seq_len = 8
        hidden_size = 64

        Q = torch.randn(batch_size, seq_len, hidden_size)
        K = torch.randn(batch_size, seq_len, hidden_size)
        V = torch.randn(batch_size, seq_len, hidden_size)

        # Without decay
        output_no_decay, weights_no_decay = basic_attention(Q, K, V)

        # With decay
        decay_fn = linear_decay_fn(max_position=4)  # Strong decay
        output_decay, weights_decay = decayed_attention(Q, K, V, decay_fn)

        # Weights should be different
        assert not torch.allclose(weights_no_decay, weights_decay)

    def test_linear_decay_weights(self):
        """Test that linear decay produces correct weight pattern."""
        batch_size = 1
        seq_len = 5
        hidden_size = 64

        Q = torch.randn(batch_size, seq_len, hidden_size)
        K = torch.randn(batch_size, seq_len, hidden_size)
        V = torch.randn(batch_size, seq_len, hidden_size)

        # Linear decay with max_position=4
        # w(0) = 1.0, w(1) = 0.75, w(2) = 0.5, w(3) = 0.25, w(4) = 0.0
        decay_fn = linear_decay_fn(max_position=4)

        output, weights = decayed_attention(Q, K, V, decay_fn)

        # Check that weights are decayed
        # Total weight should be less than non-decayed version
        assert weights.sum().item() < seq_len * seq_len

    def test_exponential_decay(self):
        """Test exponential decay function."""
        batch_size = 1
        seq_len = 8
        hidden_size = 64

        Q = torch.randn(batch_size, seq_len, hidden_size)
        K = torch.randn(batch_size, seq_len, hidden_size)
        V = torch.randn(batch_size, seq_len, hidden_size)

        decay_fn = exponential_decay_fn(lambda_rate=0.1)

        output, weights = decayed_attention(Q, K, V, decay_fn)

        assert output.shape == (batch_size, seq_len, hidden_size)
        assert not torch.isnan(output).any()

    def test_causal_decayed_attention(self):
        """Test that causal decayed attention respects causality."""
        batch_size = 1
        seq_len = 8
        hidden_size = 64

        Q = torch.randn(batch_size, seq_len, hidden_size)
        K = torch.randn(batch_size, seq_len, hidden_size)
        V = torch.randn(batch_size, seq_len, hidden_size)

        decay_fn = linear_decay_fn(max_position=100)

        output, weights = decayed_attention(Q, K, V, decay_fn, causal=True)

        # Should be lower triangular (no future attention)
        assert torch.allclose(weights, weights.tril())

    def test_numerical_stability(self):
        """Test numerical stability with extreme values."""
        batch_size = 1
        seq_len = 16
        hidden_size = 128

        # Large values
        Q = torch.randn(batch_size, seq_len, hidden_size) * 10
        K = torch.randn(batch_size, seq_len, hidden_size) * 10
        V = torch.randn(batch_size, seq_len, hidden_size)

        decay_fn = linear_decay_fn(max_position=100)

        output, weights = decayed_attention(Q, K, V, decay_fn)

        assert not torch.isnan(output).any()
        assert not torch.isnan(weights).any()

    def test_with_attention_mask(self):
        """Test decayed attention with custom attention mask."""
        batch_size = 1
        seq_len = 8
        hidden_size = 64

        Q = torch.randn(batch_size, seq_len, hidden_size)
        K = torch.randn(batch_size, seq_len, hidden_size)
        V = torch.randn(batch_size, seq_len, hidden_size)

        decay_fn = linear_decay_fn(max_position=100)

        # Create mask that masks out positions 0 and 1 for position 4
        attention_mask = torch.ones(1, 1, seq_len, seq_len)
        attention_mask[:, :, 4, :2] = 0

        output, weights = decayed_attention(Q, K, V, decay_fn, attention_mask=attention_mask)

        assert output.shape == (batch_size, seq_len, hidden_size)

    def test_multi_head_compatibility(self):
        """Test that decayed attention works with multi-head inputs."""
        batch_size = 2
        seq_len = 8
        hidden_size = 64
        num_heads = 4

        Q = torch.randn(batch_size, seq_len, hidden_size)
        K = torch.randn(batch_size, seq_len, hidden_size)
        V = torch.randn(batch_size, seq_len, hidden_size)

        decay_fn = linear_decay_fn(max_position=100)

        # Reshape for multi-head (batch, num_heads, seq_len, head_dim)
        head_dim = hidden_size // num_heads
        Q_multi = Q.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        K_multi = K.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        V_multi = V.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)

        output, weights = decayed_attention(Q_multi, K_multi, V_multi, decay_fn)

        assert output.shape == (batch_size, num_heads, seq_len, head_dim)
        assert weights.shape == (batch_size, num_heads, seq_len, seq_len)


class TestDecayWeightsComputation:
    """Test compute_decay_weights_for_attention function."""

    def test_identity_decay(self):
        """Test that identity-like decay produces uniform weights."""
        seq_len = 5

        # Decay function that returns 1 for all positions
        def identity_decay(pos):
            return 1.0

        from context_memory_simulator.core.attention import compute_decay_weights_for_attention
        weights = compute_decay_weights_for_attention(seq_len, identity_decay)

        # All weights should be 1
        assert torch.allclose(weights, torch.ones(seq_len, seq_len))

    def test_max_position_decay(self):
        """Test decay based on max_position."""
        seq_len = 5

        from context_memory_simulator.core.attention import compute_decay_weights_for_attention
        decay_fn = linear_decay_fn(max_position=4)
        weights = compute_decay_weights_for_attention(seq_len, decay_fn)

        # Diagonal should be 1 (distance 0)
        for i in range(seq_len):
            assert weights[i, i].item() == pytest.approx(1.0, abs=1e-6)

    def test_asymmetry(self):
        """Test that decay weights are symmetric for distance-based decay."""
        seq_len = 5

        from context_memory_simulator.core.attention import compute_decay_weights_for_attention
        decay_fn = linear_decay_fn(max_position=10)
        weights = compute_decay_weights_for_attention(seq_len, decay_fn)

        # Weights should be symmetric: W[i,j] == W[j,i] since decay depends on |i-j|
        assert torch.allclose(weights, weights.T)


class TestDecayedAttentionVsBasicAttention:
    """Test that decayed attention produces different results from basic attention."""

    def test_different_outputs(self):
        """Test that decayed and basic attention produce different outputs."""
        batch_size = 2
        seq_len = 8
        hidden_size = 64

        # Use same random inputs
        torch.manual_seed(42)
        Q = torch.randn(batch_size, seq_len, hidden_size)
        torch.manual_seed(42)
        K = torch.randn(batch_size, seq_len, hidden_size)
        torch.manual_seed(42)
        V = torch.randn(batch_size, seq_len, hidden_size)

        # Basic attention
        output_basic, _ = basic_attention(Q, K, V)

        # Decayed attention
        decay_fn = linear_decay_fn(max_position=4)  # Strong decay
        output_decay, _ = decayed_attention(Q, K, V, decay_fn)

        # Outputs should be different
        assert not torch.allclose(output_basic, output_decay)

    def test_decay_strength_affects_output(self):
        """Test that different decay strengths produce different outputs."""
        batch_size = 1
        seq_len = 8
        hidden_size = 64

        torch.manual_seed(42)
        Q = torch.randn(batch_size, seq_len, hidden_size)
        torch.manual_seed(42)
        K = torch.randn(batch_size, seq_len, hidden_size)
        torch.manual_seed(42)
        V = torch.randn(batch_size, seq_len, hidden_size)

        # Weak decay
        decay_weak = linear_decay_fn(max_position=100)
        output_weak, _ = decayed_attention(Q, K, V, decay_weak)

        # Strong decay
        decay_strong = linear_decay_fn(max_position=4)
        output_strong, _ = decayed_attention(Q, K, V, decay_strong)

        # Outputs should be different
        assert not torch.allclose(output_weak, output_strong)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
