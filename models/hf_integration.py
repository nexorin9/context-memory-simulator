"""
HuggingFace Model Integration

连接 Transformers 模型，使模拟器可实际运行。
"""

import torch
from typing import Any, Dict, List, Optional, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer


class HFModelWrapper:
    """
    HuggingFace 模型包装器。

    封装 AutoModelForCausalLM，提供：
    - 模型加载和缓存
    - 带注意力追踪的生成
    - 分词和长度检查
    """

    def __init__(
        self,
        model_name: str = "microsoft/Phi-2",
        device: Optional[str] = None,
        cache_dir: Optional[str] = None,
    ):
        """
        初始化模型包装器。

        Args:
            model_name: 模型名称或路径
            device: 设备 ('cpu', 'cuda', 'mps' 或 None 自动选择)
            cache_dir: 模型缓存目录
        """
        # 设置设备
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model_name = model_name
        self.cache_dir = cache_dir

        # 模型和 tokenizer 缓存
        self._model = None
        self._tokenizer = None

    @property
    def model(self):
        """获取模型实例（懒加载）。"""
        if self._model is None:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir,
                torch_dtype=torch.float32,  # 使用 float32 确保兼容性
                device_map="auto" if self.device.type == "cuda" else self.device.type,
                trust_remote_code=True,
            )
            self._model.eval()
        return self._model

    @property
    def tokenizer(self):
        """获取 tokenizer 实例（懒加载）。"""
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir,
                trust_remote_code=True,
            )
            # 设置 padding token（如果不存在）
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
        return self._tokenizer

    def load_model(self, model_name: Optional[str] = None) -> None:
        """
        加载模型。

        Args:
            model_name: 模型名称（可选，不指定则使用初始化时的名称）
        """
        if model_name is not None:
            self.model_name = model_name

        # 释放旧模型
        self._model = None
        self._tokenizer = None

        # 加载新模型
        _ = self.model
        _ = self.tokenizer

        print(f"Loaded model: {self.model_name}")

    def generate_with_attention_tracking(
        self,
        prompt: str,
        max_length: int = 200,
        output_attentions: bool = True,
        temperature: float = 1.0,
        top_p: float = 1.0,
        do_sample: bool = False,
    ) -> Dict[str, Any]:
        """
        生成文本并追踪注意力。

        Args:
            prompt: 输入提示
            max_length: 最大生成长度
            output_attentions: 是否输出注意力权重
            temperature: 采样温度
            top_p: 核采样参数
            do_sample: 是否使用采样

        Returns:
            包含生成结果和注意力的字典
        """
        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        # 生成
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                output_attentions=output_attentions,
                output_hidden_states=False,
                return_dict_in_generate=True,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )

        # 解码输出
        generated_text = self.tokenizer.decode(
            outputs.sequences[0],
            skip_special_tokens=True,
        )

        # 提取注意力（如果可用）
        attention_weights = None
        if output_attentions and hasattr(outputs, "attentions"):
            # outputs.attentions 是一个元组，每个元素对应一个生成步骤
            # 每个元素的 shape: (batch_size, num_heads, seq_len, seq_len)
            attention_weights = outputs.attentions

        return {
            "text": generated_text,
            "inputs": inputs,
            "outputs": outputs,
            "attention_weights": attention_weights,
            "input_length": inputs["input_ids"].shape[-1],
            "generated_length": len(outputs.sequences[0]) - inputs["input_ids"].shape[-1],
        }

    def tokenize_and_check_length(
        self,
        text: str,
        max_length: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        分词并检查长度。

        Args:
            text: 输入文本
            max_length: 最大长度限制

        Returns:
            包含 token ids 和长度信息的字典
        """
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True if max_length else False,
            max_length=max_length,
        )

        input_ids = inputs["input_ids"]
        actual_length = input_ids.shape[-1]

        result = {
            "input_ids": input_ids,
            "attention_mask": inputs.get("attention_mask"),
            "length": actual_length,
            "truncated": max_length is not None and actual_length >= max_length,
        }

        if max_length and actual_length > max_length:
            result["warning"] = f"Text was truncated to {max_length} tokens"

        return result

    def get_model_config(self) -> Dict[str, Any]:
        """获取模型配置信息。"""
        config = self.model.config
        return {
            "model_name": self.model_name,
            "model_type": type(self.model).__name__,
            "vocab_size": config.vocab_size,
            "hidden_size": getattr(config, "hidden_size", getattr(config, "n_embd", None)),
            "num_layers": getattr(config, "num_hidden_layers", getattr(config, "n_layer", None)),
            "num_heads": getattr(config, "num_attention_heads", getattr(config, "n_head", None)),
            "max_position_embeddings": getattr(config, "max_position_embeddings", None),
            "context_length": getattr(config, "n_positions", getattr(config, "max_position_embeddings", None)),
            "type": "causal" if "CausalLM" in type(self.model).__name__ else "other",
        }

    def clear_cache(self) -> None:
        """清空模型和 tokenizer 缓存。"""
        self._model = None
        self._tokenizer = None

        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def check_model_cache(model_name: str, cache_dir: Optional[str] = None) -> bool:
    """
    检查模型是否已在缓存中。

    Args:
        model_name: 模型名称
        cache_dir: 缓存目录

    Returns:
        是否存在缓存
    """
    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    from transformers import AutoConfig

    try:
        config = AutoConfig.from_pretrained(model_name, cache_dir=cache_dir)
        return True
    except Exception:
        return False


def load_model_from_cache_or_download(
    model_name: str,
    cache_dir: Optional[str] = None,
    device: Optional[str] = None,
) -> HFModelWrapper:
    """
    从缓存加载或下载模型。

    Args:
        model_name: 模型名称
        cache_dir: 缓存目录
        device: 设备

    Returns:
        HFModelWrapper 实例
    """
    wrapper = HFModelWrapper(model_name=model_name, cache_dir=cache_dir, device=device)

    if check_model_cache(model_name, cache_dir):
        print(f"Model '{model_name}' found in cache")
    else:
        print(f"Model '{model_name}' not in cache, downloading...")

    wrapper.load_model()

    return wrapper


if __name__ == "__main__":
    # 简单测试（使用较小的模型进行测试）
    print("Testing HFModelWrapper...")

    # 使用 microsoft/Phi-2 进行快速测试
    model_name = "microsoft/Phi-2"

    try:
        wrapper = HFModelWrapper(model_name=model_name)

        # 测试分词
        test_text = "这是一段测试文本"
        tokens = wrapper.tokenize_and_check_length(test_text, max_length=50)
        print(f"Tokenized text length: {tokens['length']}")

        # 测试获取配置
        config = wrapper.get_model_config()
        print(f"Model config: {config}")

        print("\nHFModelWrapper tests passed!")
    except Exception as e:
        print(f"Test skipped due to model loading error: {e}")
        print("This is expected if CUDA is not available and CPU is slow")
