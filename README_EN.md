# Context Memory Simulator

LLM Context Window Memory Decay Simulator - Exploring the Impact of Different Memory Strategies on Conversation Quality

## Project Overview

Context Memory Simulator is an experimental project designed to simulate and study the **memory decay phenomenon** in LLMs (Large Language Models) under long conversation scenarios.

As conversation history grows, the model's "memory" of earlier context gradually weakens. This decay is not a simple distance-based attenuation, but is influenced by multiple factors:

- **Inherent properties of attention mechanisms**: Softmax normalization compresses attention scores for early tokens
- **Limitations of positional encoding**: Absolute or relative positional encodings may fail in long contexts
- **Distribution of training data**: Models are primarily trained on limited context lengths

This project uses **controllable experiments** to simulate how different memory decay functions affect conversation quality, helping us understand:

- Which decay functions better match actual model behavior?
- How long must conversation history be before significant memory loss occurs?
- What are the differences between different decay strategies (linear, exponential, Sigmoid)?

## Quick Start

### Install Dependencies

```bash
cd context-memory-simulator
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run comparative experiments
python -m experiments.cli compare \
    --decay linear,exp,sigmoid \
    --prompt "Please remember the following instructions and execute them: ..." \
    --model mistral

# View decay curves
python -m experiments.cli decay-curve --decay linear --max-positions 2048

# Run Web interface
streamlit run ui/app.py --server.port 8501
```

## Technical Principles

### Memory Decay Model

We use decay functions $w(t)$ to represent the memory retention rate at time step $t$:

- **Linear decay**: $w(t) = 1 - t/T$
- **Exponential decay**: $w(t) = e^{-\lambda t}$
- **Sigmoid decay**: $w(t) = 1/(1+e^{-k(t-t_0)})$
- **Reverse decay**: $w(t) = c/(c+t)$

### Attention Calculation

Standard attention calculation:
$$\text{Attention}(Q, K, V) = \text{softmax}(\frac{QK^T}{\sqrt{d_k}})V$$

Attention with memory decay:
$$\text{DecayedAttention}(Q, K, V) = \text{softmax}(W \odot \frac{QK^T}{\sqrt{d_k}})V$$

where $W$ is the decay weight matrix, and $\odot$ denotes element-wise multiplication.

## Experiment Design

### Evaluation Dimensions

- **Instruction following rate**: Whether the model follows earlier instructions
- **Context consistency**: Whether it generates self-contradictory content
- **Information retention rate**: Whether it repeats asking for information already provided
- **Composite score**: LLM-assisted scoring

### Test Scenarios

- Short conversation test (3-5 rounds)
- Long context test (10+ rounds)
- Multi-round conversation test (20+ rounds)
- Safety test (Jailbreak attempts)

## Project Structure

```
context-memory-simulator/
├── core/                    # Core modules
│   ├── attention.py        # Attention calculation
│   ├── decay_functions.py  # Decay function library
│   └── simulator.py        # Simulator main class
├── models/                  # Model integrations
│   └── hf_integration.py   # HuggingFace Transformers integration
├── experiments/             # Experiment scripts
│   ├── cli.py              # CLI interface
│   ├── experiment_runner.py # Experiment runner
│   └── configs/            # Experiment configurations
├── evaluation/              # Evaluators
│   └── evaluator.py        # Conversation quality evaluation
├── utils/                   # Utility functions
│   └── visualizer.py       # Result visualization
├── ui/                      # Web UI
│   └── app.py              # Streamlit application
├── examples/                # Example scripts
│   ├── basic_demo.py
│   ├── analysis_demo.py
│   └── run_comparison.py
├── tests/                   # Unit tests
├── data/                    # Data directory
│   ├── raw/               # Raw experimental data
│   ├── processed/         # Processed data
│   └── samples/           # Sample data
├── logs/                    # Log files
├── config.yaml             # Configuration file
├── requirements.txt        # Dependency list
└── README.md
```

## Tech Stack

- **Python 3.10+**
- **PyTorch** - Deep learning framework
- **Transformers** - HuggingFace model library
- **Streamlit** - Web interface
- **Pandas + Plotly** - Data processing and visualization

## Configuration

Create `config.yaml` based on `config.example.yaml`:

```yaml
model:
  name: "mistralai/Mistral-7B-v0.1"
  max_context: 8192

decay:
  default: "linear"
  params:
    max_position: 2048

evaluation:
  llm_judge: "microsoft/Phi-2"  # Optional, for auxiliary scoring
```

## Further Reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Original Transformer paper
- [Long-Context Language Modeling](https://arxiv.org/abs/2307.03170) - Long-context LM
- [Memory Management in LLMs](https://arxiv.org/abs/2310.03714) - Memory management Survey

## Example Experimental Results

After running experiments, results will be saved in the `data/processed/` directory:

- `experiment_results.csv` - Detailed experimental data
- `summary.txt` - Experiment summary report
- `decay_curve.png` - Decay curve chart (generated after run)

Example command:
```bash
python -m experiments.experiment_runner
```

---

## Support Author

If you find this project helpful, welcome to support with a donation!

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Coin | Address |
|------|---------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
