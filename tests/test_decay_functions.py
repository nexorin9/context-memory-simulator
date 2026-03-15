"""
Tests for memory decay functions.
"""

import pytest
import torch
from context_memory_simulator.core.decay_functions import (
    linear_decay,
    linear_decay_fn,
    exponential_decay,
    exponential_decay_fn,
    sigmoid_decay,
    sigmoid_decay_fn,
    inverse_decay,
    inverse_decay_fn,
    get_decay_function,
    compute_decay_weights,
    visualize_decay_curve,
    get_all_decay_functions,
)


class TestLinearDecay:
    """Test linear decay function."""

    def test_linear_decay_boundary(self):
        """Test linear decay at boundary positions."""
        max_pos = 100
        # Position 0 should have weight 1.0
        assert linear_decay(0, max_pos) == pytest.approx(1.0, abs=1e-6)
        # Position at max should have weight 0.0
        assert linear_decay(max_pos - 1, max_pos) == pytest.approx(0.01, abs=1e-6)

    def test_linear_decay_middle(self):
        """Test linear decay at middle position."""
        max_pos = 100
        # At position 50, weight should be 0.5
        assert linear_decay(50, max_pos) == pytest.approx(0.5, abs=1e-6)

    def test_linear_decay_fn(self):
        """Test linear_decay_fn returns closing function."""
        decay_fn = linear_decay_fn(max_position=100)
        assert decay_fn(0) == pytest.approx(1.0, abs=1e-6)
        assert decay_fn(50) == pytest.approx(0.5, abs=1e-6)
        assert decay_fn(100) == pytest.approx(0.0, abs=1e-6)


class TestExponentialDecay:
    """Test exponential decay function."""

    def test_exponential_decay_boundary(self):
        """Test exponential decay at position 0."""
        # At position 0, weight should be 1.0
        assert exponential_decay(0, lambda_rate=0.01) == pytest.approx(1.0, abs=1e-6)

    def test_exponential_decay_known_values(self):
        """Test exponential decay with known values."""
        # e^(-0.01 * 100) = e^(-1) ≈ 0.367879
        result = exponential_decay(100, lambda_rate=0.01)
        expected = 2.718281828 ** (-1)  # e^(-1)
        assert result == pytest.approx(expected, abs=1e-4)

    def test_exponential_decay_fn(self):
        """Test exponential_decay_fn returns closing function."""
        decay_fn = exponential_decay_fn(lambda_rate=0.01)
        assert decay_fn(0) == pytest.approx(1.0, abs=1e-6)
        assert decay_fn(100) == pytest.approx(0.367879, abs=1e-4)


class TestSigmoidDecay:
    """Test Sigmoid decay function."""

    def test_sigmoid_decay_at_midpoint(self):
        """Test Sigmoid decay at midpoint t0."""
        # At position t0, weight should be 0.5
        result = sigmoid_decay(1024, k=0.1, t0=1024)
        assert result == pytest.approx(0.5, abs=1e-4)

    def test_sigmoid_decay_extremes(self):
        """Test Sigmoid decay at extreme positions."""
        # Very large position -> weight approaches 1
        result = sigmoid_decay(10000, k=0.1, t0=1024)
        assert result == pytest.approx(1.0, abs=1e-4)

        # Very small position -> weight approaches 0
        result = sigmoid_decay(0, k=0.1, t0=1024)
        assert result == pytest.approx(0.0, abs=1e-4)

    def test_sigmoid_decay_fn(self):
        """Test sigmoid_decay_fn returns closing function."""
        decay_fn = sigmoid_decay_fn(k=0.1, t0=1024)
        assert decay_fn(1024) == pytest.approx(0.5, abs=1e-4)


class TestInverseDecay:
    """Test inverse decay function."""

    def test_inverse_decay_boundary(self):
        """Test inverse decay at position 0."""
        # At position 0, weight should be 1.0
        assert inverse_decay(0, c=100) == pytest.approx(1.0, abs=1e-6)

    def test_inverse_decay_known_values(self):
        """Test inverse decay with known values."""
        # c=100, t=100: w = 100/(100+100) = 0.5
        result = inverse_decay(100, c=100)
        assert result == pytest.approx(0.5, abs=1e-6)

        # c=100, t=400: w = 100/(100+400) = 0.2
        result = inverse_decay(400, c=100)
        assert result == pytest.approx(0.2, abs=1e-6)

    def test_inverse_decay_fn(self):
        """Test inverse_decay_fn returns closing function."""
        decay_fn = inverse_decay_fn(c=100)
        assert decay_fn(0) == pytest.approx(1.0, abs=1e-6)
        assert decay_fn(100) == pytest.approx(0.5, abs=1e-6)


class TestGetDecayFunction:
    """Test get_decay_function factory function."""

    def test_get_linear(self):
        """Test getting linear decay function."""
        decay_fn = get_decay_function('linear', {'max_position': 100})
        assert decay_fn(0) == pytest.approx(1.0, abs=1e-6)
        assert decay_fn(50) == pytest.approx(0.5, abs=1e-6)

    def test_get_exponential(self):
        """Test getting exponential decay function."""
        decay_fn = get_decay_function('exponential', {'lambda_rate': 0.01})
        assert decay_fn(0) == pytest.approx(1.0, abs=1e-6)

    def test_get_sigmoid(self):
        """Test getting sigmoid decay function."""
        decay_fn = get_decay_function('sigmoid', {'k': 0.1, 't0': 1024})
        assert decay_fn(1024) == pytest.approx(0.5, abs=1e-4)

    def test_get_inverse(self):
        """Test getting inverse decay function."""
        decay_fn = get_decay_function('inverse', {'c': 100})
        assert decay_fn(0) == pytest.approx(1.0, abs=1e-6)
        assert decay_fn(100) == pytest.approx(0.5, abs=1e-6)

    def test_get_invalid_name(self):
        """Test that invalid name raises ValueError."""
        with pytest.raises(ValueError):
            get_decay_function('invalid')


class TestComputeDecayWeights:
    """Test compute_decay_weights function."""

    def test_compute_single_position(self):
        """Test computing weight for single position."""
        decay_fn = linear_decay_fn(max_position=100)
        positions = torch.tensor([50])
        weights = compute_decay_weights(positions, decay_fn)
        assert weights.shape == (1,)
        assert weights[0] == pytest.approx(0.5, abs=1e-6)

    def test_compute_multiple_positions(self):
        """Test computing weights for multiple positions."""
        decay_fn = linear_decay_fn(max_position=100)
        positions = torch.tensor([0, 25, 50, 75, 100])
        weights = compute_decay_weights(positions, decay_fn)
        assert weights.shape == (5,)
        assert weights[0] == pytest.approx(1.0, abs=1e-6)
        assert weights[2] == pytest.approx(0.5, abs=1e-6)
        assert weights[4] == pytest.approx(0.0, abs=1e-6)


class TestVisualizeDecayCurve:
    """Test visualize_decay_curve function."""

    def test_visualize_returns_correct_length(self):
        """Test that visualization returns correct number of points."""
        decay_fn = linear_decay_fn(max_position=2048)
        curve = visualize_decay_curve(decay_fn, max_positions=2048, num_points=10)
        assert len(curve) == 10

    def test_visualize_returns_pairs(self):
        """Test that visualization returns [position, weight] pairs."""
        decay_fn = linear_decay_fn(max_position=100)
        curve = visualize_decay_curve(decay_fn, max_positions=100, num_points=5)
        for pair in curve:
            assert len(pair) == 2
            assert isinstance(pair[0], int)
            assert isinstance(pair[1], float)


class TestGetAllDecayFunctions:
    """Test get_all_decay_functions function."""

    def test_returns_all_functions(self):
        """Test that all decay functions are returned."""
        functions = get_all_decay_functions()
        assert 'linear' in functions
        assert 'exponential' in functions
        assert 'sigmoid' in functions
        assert 'inverse' in functions

    def test_functions_have_required_keys(self):
        """Test that each function has required metadata."""
        functions = get_all_decay_functions()
        required_keys = ['name', 'formula', 'description', 'params']
        for func_name, func_info in functions.items():
            for key in required_keys:
                assert key in func_info, f"Missing key {key} in {func_name}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
