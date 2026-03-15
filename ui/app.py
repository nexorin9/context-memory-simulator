"""
Streamlit Web UI - Basic Framework

创建简单的 Web 界面用于交互式实验。
"""

import streamlit as st
from typing import Dict, List, Optional, Tuple

# 页面配置
st.set_page_config(
    page_title="Context Memory Simulator",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 标题
st.title("🧠 Context Memory Simulator")
st.markdown("LLM 上下文窗口的记忆衰减模拟器")

# 侧边栏
with st.sidebar:
    st.header("配置")

    # 模型选择
    model_name = st.selectbox(
        "选择模型",
        ["microsoft/Phi-2", "mistralai/Mistral-7B-v0.1", "google/gemma-7b"],
        index=0,
    )

    # 衰减函数选择
    decay_fn = st.selectbox(
        "选择衰减函数",
        ["linear", "exponential", "sigmoid", "inverse"],
        index=0,
    )

    # 衰减参数
    st.subheader("衰减参数")
    if decay_fn == "linear":
        max_pos = st.number_input("max_position", min_value=1, max_value=8192, value=2048)
        decay_params = {"max_position": max_pos}
    elif decay_fn == "exponential":
        lambda_rate = st.number_input("lambda_rate", min_value=0.001, max_value=0.1, value=0.01)
        decay_params = {"lambda_rate": lambda_rate}
    elif decay_fn == "sigmoid":
        k = st.number_input("k", min_value=0.01, max_value=1.0, value=0.1)
        t0 = st.number_input("t0", min_value=1, max_value=8192, value=1024)
        decay_params = {"k": k, "t0": t0}
    else:  # inverse
        c = st.number_input("c", min_value=10, max_value=1000, value=100)
        decay_params = {"c": c}

    # 生成参数
    st.subheader("生成参数")
    max_tokens = st.slider("max_tokens", min_value=10, max_value=500, value=100)
    temperature = st.slider("temperature", min_value=0.1, max_value=2.0, value=1.0)

# 主区域
st.header("输入")

# 文本输入框
prompt = st.text_area(
    "输入提示",
    value="请分析长上下文中的记忆衰减效应。",
    height=100,
)

# 历史上下文输入（可选）
st.subheader("可选：历史上下文")
history_context = st.text_area(
    "历史上下文（可选，用于模拟长对话）",
    height=100,
)

# 生成按钮
col1, col2 = st.columns(2)
with col1:
    generate_button = st.button("生成", type="primary", use_container_width=True)
with col2:
    analyze_button = st.button("分析注意力", use_container_width=True)

# 模拟器实例
simulator = None

if "simulator" not in st.session_state:
    st.session_state.simulator = None

if generate_button or analyze_button:
    try:
        from context_memory_simulator.core.simulator import ContextMemorySimulator

        # 创建模拟器
        simulator = ContextMemorySimulator(
            decay_fn=decay_fn,
            decay_params=decay_params,
        )
        st.session_state.simulator = simulator

        # 构建完整提示
        full_prompt = prompt
        if history_context:
            full_prompt = f"{history_context}\n\n当前问题: {prompt}"

        with st.spinner("生成中..."):
            if generate_button:
                # 生成
                result = simulator.generate_with_memory(full_prompt, max_tokens=max_tokens)

                st.success("生成完成！")

                # 显示结果
                st.subheader("生成结果")
                st.write(result["response"])

                # 显示统计信息
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("上下文长度", result["context_length"])
                with col2:
                    st.metric("生成 token", max_tokens)
                with col3:
                    st.metric("总计算次数", result["stats"].get("total_computations", 0))

            if analyze_button:
                # 分析
                analysis = simulator.analyze_attention_patterns(full_prompt)

                st.success("分析完成！")

                # 显示分析结果
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("注意力模式")
                    st.metric("上下文长度", analysis["context_length"])
                    st.metric("平均注意力 (标准)", f"{analysis['mean_attention_std']:.4f}")
                    st.metric("平均注意力 (衰减)", f"{analysis['mean_attention_decayed']:.4f}")

                with col2:
                    st.subheader("分布特征")
                    st.metric("注意力熵 (标准)", f"{analysis['attention_entropy_std']:.4f}")
                    st.metric("注意力熵 (衰减)", f"{analysis['attention_entropy_decayed']:.4f}")
                    st.metric("注意力跨度 (标准)", f"{analysis['attention_span_std']:.4f}")
                    st.metric("注意力跨度 (衰减)", f"{analysis['attention_span_decayed']:.4f}")

    except Exception as e:
        st.error(f"错误: {e}")
        st.info("提示：模型可能需要下载，请稍等...")

# 绘制衰减曲线
st.subheader("衰减曲线")
if simulator:
    decay_fn_name = simulator.decay_fn_name
    decay_params = simulator.decay_params

    # 使用模拟器的衰减函数
    def get_decay_fn(name, params):
        from context_memory_simulator.core.decay_functions import get_decay_function
        return get_decay_function(name, params)

    decay_fn = get_decay_fn(decay_fn_name, decay_params)

    # 生成曲线数据
    import numpy as np
    max_pos = decay_params.get("max_position", 2048)
    positions = list(range(0, max_pos, max_pos // 50))
    weights = [decay_fn(p) for p in positions]

    # 绘制曲线
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=positions,
        y=weights,
        mode="lines+markers",
        name=decay_fn_name,
        line=dict(shape="spline"),
    ))

    fig.update_layout(
        title="记忆衰减曲线",
        xaxis_title="位置",
        yaxis_title="权重",
        height=400,
    )

    st.plotly_chart(fig, use_container_width=True)

else:
    st.info("请先运行生成或分析操作以绘制衰减曲线")

# 清除按钮
if st.button("清除历史"):
    st.session_state.simulator = None
    st.rerun()

# 页脚
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Context Memory Simulator | LLM 上下文窗口的记忆衰减模拟器"
    "</div>",
    unsafe_allow_html=True,
)
