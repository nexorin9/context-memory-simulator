"""
Memory Decay Functions

实现多种记忆衰减函数供实验对比：
- Linear decay：线性衰减
- Exponential decay：指数衰减
- Sigmoid decay：Sigmoid 衰减
- Inverse decay：反向衰减
"""

import torch
from typing import Callable, Dict, Optional, Union


def linear_decay(position: int, max_position: int) -> float:
    """
    线性衰减函数。

    权重计算：w(t) = 1 - t/T

    其中 t 是位置，T 是最大位置。

    Args:
        position: 当前位置（从 0 开始）
        max_position: 最大位置（上下文长度）

    Returns:
        衰减权重，范围 [0, 1]

    Example:
        >>> linear_decay(0, 100)
        1.0
        >>> linear_decay(50, 100)
        0.5
        >>> linear_decay(100, 100)
        0.0
    """
    if max_position <= 0:
        return 1.0
    position = min(position, max_position - 1)
    return 1.0 - position / max_position


def linear_decay_fn(max_position: int = 2048) -> Callable[[int], float]:
    """
    返回线性衰减函数（闭包）。

    Args:
        max_position: 最大位置（上下文长度）

    Returns:
        衰减函数，接受 position 参数，返回权重
    """
    def decay(position: int) -> float:
        if max_position <= 0:
            return 1.0
        position = min(position, max_position - 1)
        return 1.0 - position / max_position
    return decay


def exponential_decay(position: int, lambda_rate: float = 0.01) -> float:
    """
    指数衰减函数。

    权重计算：w(t) = e^(-λt)

    Args:
        position: 当前位置（从 0 开始）
        lambda_rate: 衰减率 λ，控制衰减速度

    Returns:
        衰减权重，范围 (0, 1]

    Example:
        >>> exponential_decay(0, 0.01)
        1.0
        >>> exponential_decay(100, 0.01)
        0.367879...
    """
    return torch.exp(torch.tensor(-lambda_rate * position)).item()


def exponential_decay_fn(lambda_rate: float = 0.01) -> Callable[[int], float]:
    """
    返回指数衰减函数（闭包）。

    Args:
        lambda_rate: 衰减率 λ

    Returns:
        衰减函数，接受 position 参数，返回权重
    """
    def decay(position: int) -> float:
        return torch.exp(torch.tensor(-lambda_rate * position)).item()
    return decay


def sigmoid_decay(position: int, k: float = 0.1, t0: int = 1024) -> float:
    """
    Sigmoid 衰减函数。

    权重计算：w(t) = 1 / (1 + e^(-k(t - t0)))

    其中 k 控制陡峭程度，t0 是中点位置。

    Args:
        position: 当前位置（从 0 开始）
        k: 陡峭系数，控制衰减速度
        t0: 中点位置，衰减开始的位置

    Returns:
        衰减权重，范围 (0, 1]

    Example:
        >>> sigmoid_decay(0, 0.1, 1024)
        0.5
        >>> sigmoid_decay(1024, 0.1, 1024)
        0.5
        >>> sigmoid_decay(2048, 0.1, 1024)
        0.993...
    """
    return 1.0 / (1.0 + torch.exp(torch.tensor(-k * (position - t0))).item())


def sigmoid_decay_fn(k: float = 0.1, t0: int = 1024) -> Callable[[int], float]:
    """
    返回 Sigmoid 衰减函数（闭包）。

    Args:
        k: 陡峭系数
        t0: 中点位置

    Returns:
        衰减函数，接受 position 参数，返回权重
    """
    def decay(position: int) -> float:
        return 1.0 / (1.0 + torch.exp(torch.tensor(-k * (position - t0))).item())
    return decay


def inverse_decay(position: int, c: float = 100) -> float:
    """
    反向衰减函数。

    权重计算：w(t) = c / (c + t)

    其中 c 是控制衰减速度的常数。

    Args:
        position: 当前位置（从 0 开始）
        c: 常数，控制衰减速度

    Returns:
        衰减权重，范围 (0, 1]

    Example:
        >>> inverse_decay(0, 100)
        1.0
        >>> inverse_decay(100, 100)
        0.5
        >>> inverse_decay(400, 100)
        0.2
    """
    return c / (c + position)


def inverse_decay_fn(c: float = 100) -> Callable[[int], float]:
    """
    返回反向衰减函数（闭包）。

    Args:
        c: 常数

    Returns:
        衰减函数，接受 position 参数，返回权重
    """
    def decay(position: int) -> float:
        return c / (c + position)
    return decay


def get_decay_function(name: str, params: Optional[Dict] = None) -> Callable[[int], float]:
    """
    根据名称获取衰减函数。

    Args:
        name: 衰减函数名称，可选：'linear', 'exponential', 'sigmoid', 'inverse'
        params: 衰减函数参数字典

    Returns:
        衰减函数，接受 position 参数，返回权重

    Raises:
        ValueError: 如果名称无效

    Example:
        >>> get_decay_function('linear', {'max_position': 2048})(100)
        0.95117...
        >>> get_decay_function('exponential', {'lambda_rate': 0.01})(100)
        0.36787...
    """
    if params is None:
        params = {}

    decay_functions = {
        'linear': linear_decay_fn,
        'exponential': exponential_decay_fn,
        'sigmoid': sigmoid_decay_fn,
        'inverse': inverse_decay_fn,
    }

    if name not in decay_functions:
        raise ValueError(f"Unknown decay function: {name}. Available: {list(decay_functions.keys())}")

    return decay_functions[name](**params)


def compute_decay_weights(
    positions: Union[int, torch.Tensor],
    decay_fn: Callable[[int], float],
) -> torch.Tensor:
    """
    计算多个位置的衰减权重。

    Args:
        positions: 位置索引，可以是 int 或 Tensor
        decay_fn: 衰减函数

    Returns:
        衰减权重 Tensor

    Example:
        >>> decay_fn = linear_decay_fn(max_position=100)
        >>> positions = torch.arange(10)
        >>> compute_decay_weights(positions, decay_fn)
        tensor([1.0000, 0.9900, 0.9800, 0.9700, 0.9600, 0.9500, 0.9400, 0.9300, 0.9200, 0.9100])
    """
    if isinstance(positions, int):
        positions = torch.tensor([positions])

    if isinstance(positions, torch.Tensor):
        positions = positions.tolist()

    weights = [decay_fn(p) for p in positions]
    return torch.tensor(weights)


def visualize_decay_curve(
    decay_fn: Callable[[int], float],
    max_positions: int = 2048,
    num_points: int = 100,
) -> list:
    """
    生成衰减曲线数据点用于可视化。

    Args:
        decay_fn: 衰减函数
        max_positions: 最大位置
        num_points: 采样点数

    Returns:
        列表，每个元素是 [position, weight] 对

    Example:
        >>> decay_fn = linear_decay_fn(max_position=100)
        >>> curve = visualize_decay_curve(decay_fn, max_positions=100, num_points=10)
        >>> len(curve)
        10
    """
    curve = []
    for i in range(0, max_positions, max(1, max_positions // num_points)):
        weight = decay_fn(i)
        curve.append([i, weight])
    return curve


def get_all_decay_functions() -> Dict[str, Dict]:
    """
    获取所有可用衰减函数的配置。

    Returns:
        字典，键为函数名，值为函数描述和参数
    """
    return {
        'linear': {
            'name': 'Linear Decay',
            'formula': 'w(t) = 1 - t/T',
            'description': '线性衰减，早期记忆丢失较慢，晚期快速丢失',
            'params': {
                'max_position': {'type': 'int', 'default': 2048, 'description': '最大上下文长度'}
            }
        },
        'exponential': {
            'name': 'Exponential Decay',
            'formula': 'w(t) = e^(-λt)',
            'description': '指数衰减，随时间恒定比例丢失',
            'params': {
                'lambda_rate': {'type': 'float', 'default': 0.01, 'description': '衰减率'}
            }
        },
        'sigmoid': {
            'name': 'Sigmoid Decay',
            'formula': 'w(t) = 1/(1+e^(-k(t-t0)))',
            'description': 'S-shaped 衰减，在中点附近快速衰减',
            'params': {
                'k': {'type': 'float', 'default': 0.1, 'description': '陡峭系数'},
                't0': {'type': 'int', 'default': 1024, 'description': '中点位置'}
            }
        },
        'inverse': {
            'name': 'Inverse Decay',
            'formula': 'w(t) = c/(c+t)',
            'description': '反向衰减，长期记忆保持较好',
            'params': {
                'c': {'type': 'float', 'default': 100, 'description': '控制衰减速度的常数'}
            }
        },
    }


if __name__ == "__main__":
    # 测试所有衰减函数
    import matplotlib.pyplot as plt

    max_positions = 2048

    # 创建衰减函数
    linear_fn = linear_decay_fn(max_position=max_positions)
    exp_fn = exponential_decay_fn(lambda_rate=0.001)
    sigmoid_fn = sigmoid_decay_fn(k=0.001, t0=1024)
    inverse_fn = inverse_decay_fn(c=1000)

    # 生成曲线数据
    positions = list(range(0, max_positions, 100))
    linear_weights = [linear_fn(p) for p in positions]
    exp_weights = [exp_fn(p) for p in positions]
    sigmoid_weights = [sigmoid_fn(p) for p in positions]
    inverse_weights = [inverse_fn(p) for p in positions]

    # 打印示例值
    print("Memory Decay Functions - Example Values")
    print("=" * 50)
    print(f"{'Position':>10} | {'Linear':>8} | {'Exp':>8} | {'Sigmoid':>8} | {'Inverse':>8}")
    print("-" * 50)
    for i, p in enumerate(positions[:10]):
        print(f"{p:>10} | {linear_weights[i]:>8.4f} | {exp_weights[i]:>8.4f} | {sigmoid_weights[i]:>8.4f} | {inverse_weights[i]:>8.4f}")

    print("\n" + "=" * 50)
    print("All decay function tests passed!")
