# Context Memory Simulator

LLM 上下文窗口的记忆衰减模拟器 - 探索不同记忆策略对对话质量的影响

## 项目简介

Context Memory Simulator 是一个实验性项目，用于模拟和研究 LLM（大语言模型）在长对话场景下的**记忆衰减现象**。

随着对话历史的增长，模型对早期上下文的"记忆"会逐渐减弱。这种衰减并非简单的距离衰减，而是受到多种因素影响：

- **注意力机制的固有特性**：softmax 归一化导致早期 tokens 的注意力分数被压缩
- **位置编码的局限性**：绝对或相对位置编码在长上下文中可能失效
- **训练数据的分布**：模型主要在有限上下文长度上训练

本项目通过**可控的实验**，模拟不同记忆衰减函数对对话质量的影响，帮助我们理解：

- 哪些衰减函数更符合实际模型行为？
- 多长的对话历史会导致显著的记忆丢失？
- 不同衰减策略（线性、指数、Sigmoid）有何差异？

## 快速开始

### 安装依赖

```bash
cd context-memory-simulator
pip install -r requirements.txt
```

### 基础使用

```bash
# 运行对比实验
python -m experiments.cli compare \
    --decay linear,exp,sigmoid \
    --prompt "请记住以下指令并执行：..." \
    --model mistral

# 查看衰减曲线
python -m experiments.cli decay-curve --decay linear --max-positions 2048

# 运行 Web 界面
streamlit run ui/app.py --server.port 8501
```

## 技术原理

### 记忆衰减模型

我们用衰减函数 $w(t)$ 表示第 $t$ 个时间步的记忆保留率：

- **线性衰减**: $w(t) = 1 - t/T$
- **指数衰减**: $w(t) = e^{-\lambda t}$
- **Sigmoid 衰减**: $w(t) = 1/(1+e^{-k(t-t_0)})$
- **反向衰减**: $w(t) = c/(c+t)$

### 注意力计算

标准注意力计算：
$$\text{Attention}(Q, K, V) = \text{softmax}(\frac{QK^T}{\sqrt{d_k}})V$$

带记忆衰减的注意力：
$$\text{DecayedAttention}(Q, K, V) = \text{softmax}(W \odot \frac{QK^T}{\sqrt{d_k}})V$$

其中 $W$ 是衰减权重矩阵，$\odot$ 表示逐元素乘法。

## 实验设计

### 评估维度

- **指令遵循率**：模型是否遵循早前的指令
- **上下文一致性**：是否产生自相矛盾的内容
- **信息保留率**：是否重复询问已提供的信息
- **综合得分**：LLM 辅助评分

### 测试场景

- 短对话测试（3-5 轮）
- 长上下文测试（10+ 轮）
- 多轮对话测试（20+ 轮）
- 安全性测试（ Jailbreak 尝试）

## 项目结构

```
context-memory-simulator/
├── core/                    # 核心模块
│   ├── attention.py        # 注意力计算
│   ├── decay_functions.py  # 衰减函数库
│   └── simulator.py        # 模拟器主类
├── models/                  # 模型集成
│   └── hf_integration.py   # HuggingFace Transformers 集成
├── experiments/             # 实验脚本
│   ├── cli.py              # CLI 接口
│   ├── experiment_runner.py # 实验运行器
│   └── configs/            # 实验配置
├── evaluation/              # 评估器
│   └── evaluator.py        # 对话质量评估
├── utils/                   # 工具函数
│   └── visualizer.py       # 结果可视化
├── ui/                      # Web UI
│   └── app.py              # Streamlit 应用
├── examples/                # 示例脚本
│   ├── basic_demo.py
│   ├── analysis_demo.py
│   └── run_comparison.py
├── tests/                   # 单元测试
├── data/                    # 数据目录
│   ├── raw/               # 原始实验数据
│   ├── processed/         # 处理后的数据
│   └── samples/           # 示例数据
├── logs/                    # 日志文件
├── config.yaml             # 配置文件
├── requirements.txt        # 依赖列表
└── README.md
```

## 技术栈

- **Python 3.10+**
- **PyTorch** - 深度学习框架
- **Transformers** - HuggingFace 模型库
- **Streamlit** - Web 界面
- **Pandas + Plotly** - 数据处理和可视化

## 配置说明

参考 `config.example.yaml` 创建 `config.yaml`：

```yaml
model:
  name: "mistralai/Mistral-7B-v0.1"
  max_context: 8192

decay:
  default: "linear"
  params:
    max_position: 2048

evaluation:
  llm_judge: "microsoft/Phi-2"  # 可选，用于辅助评分
```

## 扩展阅读

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Transformer 原论文
- [Long-Context Language Modeling](https://arxiv.org/abs/2307.03170) - 长上下文 LM
- [Memory Management in LLMs](https://arxiv.org/abs/2310.03714) - 内存管理Survey

## 实验结果示例

运行实验后，结果将保存在 `data/processed/` 目录：

- `experiment_results.csv` - 详细实验数据
- `summary.txt` - 实验总结报告
- `decay_curve.png` - 衰减曲线图（运行后生成）

示例命令：
```bash
python -m experiments.experiment_runner
```

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
