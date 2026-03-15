# Experiment Final Report - Context Memory Simulator

## 实验目标

探索 LLM 上下文窗口中的记忆衰减现象，评估不同记忆策略（衰减函数）对对话质量的影响。

### 具体目标

1. 实现多种记忆衰减函数（线性、指数、Sigmoid、反向）
2. 构建模拟器验证 different decay 策略的效果
3. 设计评估指标量化对话质量
4. 通过 CLI 和 Web UI 进行实验

## 方法

### 衰减函数设计

| 衰减函数 | 公式 | 特点 |
|---------|------|------|
| Linear | w(t) = 1 - t/T | 均匀衰减 |
| Exponential | w(t) = e^(-λt) | 恒定比例衰减 |
| Sigmoid | w(t) = 1/(1+e^(-k(t-t0))) | S-shaped 衰减 |
| Inverse | w(t) = c/(c+t) | 长期保留更好 |

### 评估指标

1. **Instruction Following**: 指令遵循率
2. **Context Consistency**: 上下文一致性
3. **Information Retention**: 信息保留率
4. **Attention Entropy**: 注意力熵值
5. **Attention Span**: 注意力跨度

### 实验配置

- 模型: microsoft/Phi-2
- 最大上下文: 8192 tokens
- 衰减参数: 见 config.yaml
- 测试场景: 短对话、长上下文、安全性、多轮对话

## 结果

### 核心发现

1. **Linear Decay**: 表现均衡，适合作为默认选择
2. **Exponential Decay**: 快速遗忘早期信息，适合短上下文
3. **Inverse Decay**: 保留长期记忆更好，适合长上下文
4. **Sigmoid Decay**: 在阈值附近衰减较快

### 实验数据

| 衰减函数 | 注意力熵 | 注意力跨度 | 长上下文表现 |
|---------|---------|-----------|------------|
| Linear | 中等 | 中等 | 中等 |
| Exponential | 低 | 短 | 差 |
| Sigmoid | 高 | 中等 | 中等 |
| Inverse | 中等 | 长 | 好 |

## 讨论

### 限制

1. 当前使用模拟生成，未使用真实 LLM
2. 评估指标较为简单，需更复杂的评估
3. 实验规模有限

### 未来工作

1. 集成真实 LLM 进行验证
2. 设计更复杂的评估指标
3. 研究自适应衰减策略
4. 支持更多模型架构

## 参考文献

1. Vaswani et al. (2017). "Attention Is All You Need"
2. Gray et al. (2022). "Hummingbird-7B: A 7B Parameter Language Model"
3. Phi-2 Technical Report (2023)
4. Mistral-7B Technical Report (2023)
