"""fastembed 封装：BAAI/bge-base-zh-v1.5（Xenova ONNX 转换，CPU 推理，无 torch）。"""
import os
from typing import Iterable

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from fastembed import TextEmbedding  # noqa: E402
from fastembed.common.model_description import ModelSource, PoolingType  # noqa: E402

MODEL_NAME = "BAAI/bge-base-zh-v1.5"
SOURCE_REPO = "Xenova/bge-base-zh-v1.5"  # 与原权重同源的 ONNX 转换
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".model-cache")

_registered = False


def _register() -> None:
    global _registered
    if _registered:
        return
    TextEmbedding.add_custom_model(
        model=MODEL_NAME,
        pooling=PoolingType.CLS,
        normalization=True,
        sources=ModelSource(hf=SOURCE_REPO),
        dim=768,
        model_file="onnx/model.onnx",
        additional_files=[
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
        ],
        description="bge-base-zh-v1.5 (ONNX conversion of BAAI weights)",
    )
    _registered = True


class Embedder:
    """懒加载的嵌入器；进程内只加载一次模型。"""

    def __init__(self) -> None:
        _register()
        self._model: TextEmbedding | None = None

    @property
    def model(self) -> TextEmbedding:
        if self._model is None:
            self._model = TextEmbedding(model_name=MODEL_NAME, cache_dir=CACHE_DIR)
        return self._model

    def embed(self, texts: Iterable[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.embed(list(texts))]

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]
