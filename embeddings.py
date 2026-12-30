"""Mean pooling and L2 normalization for the MiniLM ONNX export."""
from pathlib import Path
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL = Path(__file__).parent / ".cache" / "model"


class MiniLM:
    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
        self.tokenizer.enable_padding()
        self.tokenizer.enable_truncation(max_length=256)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(MODEL / "model.onnx"), options,
                                            providers=["CPUExecutionProvider"])

    def encode(self, texts):
        items = self.tokenizer.encode_batch(texts)
        ids = np.array([x.ids for x in items], dtype=np.int64)
        mask = np.array([x.attention_mask for x in items], dtype=np.int64)
        inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden = self.session.run(None, inputs)[0]
        pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        return pooled / np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-12)
