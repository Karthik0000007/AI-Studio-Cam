"""Convert LY Corporation's clip-japanese-base-v2 to ONNX, for the comparison in docs/EVALUATION.md.

    uv run --group ly-clip python scripts/export_ly_clip.py OUTPUT_FOLDER

This is a development tool. It needs PyTorch, which the app itself never uses. It runs Python
code from the model's repository, so the commit that was reviewed is pinned below.
"""

import argparse
import hashlib
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModel, AutoTokenizer

REPOSITORY = "line-corporation/clip-japanese-base-v2"
REVISION = "20189a7374da156cb0fdaff7066f7c670558cc60"


class Vision(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model.get_image_features(pixel_values=pixel_values)


class Text(torch.nn.Module):
    """One sentence without padding, so the mask and positions follow from its length."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(input_ids.shape[1])[None]
        return self.model.get_text_features(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            position_ids=positions,
        )


def export(module: torch.nn.Module, example: torch.Tensor, name: str, folder: Path) -> None:
    # The exporter restores the mode of the outer module, which would turn dropout back on.
    module.eval()
    axes = {"input_ids": {1: "length"}} if name == "text" else {}
    input_name = "input_ids" if name == "text" else "pixel_values"
    full = folder / f"{name}_fp32.onnx"
    torch.onnx.export(
        module,
        (example,),
        str(full),
        input_names=[input_name],
        output_names=["embedding"],
        dynamic_axes=axes,
        opset_version=17,
        dynamo=False,
    )
    small = folder / f"ly_clip_{name}.onnx"
    quantize_dynamic(full, small, weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul"])
    with torch.no_grad():
        expected = module(example).numpy()[0]
    for path in (full, small):
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        found = session.run(None, {input_name: example.numpy()})[0][0]
        similarity = found @ expected / np.linalg.norm(found) / np.linalg.norm(expected)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        size = path.stat().st_size // 1_000_000
        print(f"{path.name}: cosine to PyTorch {similarity:.5f}, {size} MB, sha256 {digest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder: Path = parser.parse_args().folder
    folder.mkdir(parents=True, exist_ok=True)
    options = {"revision": REVISION, "trust_remote_code": True}
    model = AutoModel.from_pretrained(REPOSITORY, **options).eval()
    tokenizer = AutoTokenizer.from_pretrained(REPOSITORY, **options)
    shutil.copy(
        hf_hub_download(REPOSITORY, "spiece.model", revision=REVISION),
        folder / "ly_clip_tokenizer.model",
    )
    for text in ("猫", "コーヒーカップ", "A Cup of coffee", "机の上の赤いペン。"):
        print(f"{text!a}: {tokenizer(text)['input_ids'][0].tolist()}")
    export(Text(model), tokenizer("机の上の赤いペン")["input_ids"], "text", folder)
    export(Vision(model), torch.rand(1, 3, 224, 224), "vision", folder)


if __name__ == "__main__":
    main()
