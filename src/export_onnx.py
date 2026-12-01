"""Export trained ConvNeXt Multi-Head checkpoint to ONNX and verify ONNXRuntime numerical parity."""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from dataset import save_label_maps
from model import ConvNeXtMultiHeadClassifier


class _OnnxExportWrapper(nn.Module):
    def __init__(self, model: ConvNeXtMultiHeadClassifier):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor):
        return self.model.forward_tuple(x, include_features=True)


def _compress_onnx_weights_fp16(onnx_path: Path, min_elements: int = 16) -> int:
    """Compress FP32 ONNX tensor initializers/constants to FP16 + Cast-to-FP32 nodes."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(onnx_path))
    graph = model.graph
    cast_nodes = []
    const_casts = {}
    count = 0

    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= min_elements:
                orig_name = init.name
                fp16_name = f"{orig_name}__fp16"
                init.CopyFrom(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
                cast_nodes.append(
                    helper.make_node("Cast", inputs=[fp16_name], outputs=[orig_name], to=TensorProto.FLOAT, name=f"cast_init_{count}")
                )
                count += 1

    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT:
                    arr = numpy_helper.to_array(attr.t)
                    if arr.size >= min_elements:
                        orig_out = node.output[0]
                        fp16_out = f"{orig_out}__fp16"
                        attr.t.CopyFrom(numpy_helper.from_array(arr.astype(np.float16), name=attr.t.name))
                        node.output[0] = fp16_out
                        const_casts[fp16_out] = helper.make_node(
                            "Cast", inputs=[fp16_out], outputs=[orig_out], to=TensorProto.FLOAT, name=f"cast_const_{count}"
                        )
                        count += 1

    reordered = list(cast_nodes)
    for node in graph.node:
        reordered.append(node)
        if node.op_type == "Constant" and node.output and node.output[0] in const_casts:
            reordered.append(const_casts[node.output[0]])

    del graph.node[:]
    graph.node.extend(reordered)
    onnx.save(model, str(onnx_path))
    onnx.checker.check_model(str(onnx_path))
    return count


def export_to_onnx(checkpoint_path: Path, onnx_path: Path, opset: int = 17, fp16_weights: bool = False):
    device = torch.device("cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    label_maps = dict(ckpt["label_maps"])
    img_size = int(ckpt.get("img_size", 256))
    arch = ckpt.get("arch", "tiny")
    label_maps["img_size"] = img_size

    crop_counts = {c: len(label_maps["idx_to_cond"][c]) for c in label_maps["crops"]}
    model = ConvNeXtMultiHeadClassifier(crop_counts, arch=arch, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    wrapper = _OnnxExportWrapper(model).eval()
    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    save_label_maps(label_maps, onnx_path.parent / "label_maps.json")

    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=["image"],
        output_names=["crop_logits", "chili_logits", "corn_logits", "rice_logits", "features"],
        dynamic_axes={
            "image": {0: "batch"},
            "crop_logits": {0: "batch"},
            "chili_logits": {0: "batch"},
            "corn_logits": {0: "batch"},
            "rice_logits": {0: "batch"},
            "features": {0: "batch"},
        },
        opset_version=opset,
        dynamo=False,
    )

    if fp16_weights:
        _compress_onnx_weights_fp16(onnx_path)

    # Verify parity between PyTorch and ONNXRuntime
    with torch.no_grad():
        pt_outs = [t.numpy() for t in wrapper(dummy)]
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(None, {"image": dummy.numpy()})
    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_outs, ort_outs))
    tol = 2e-2 if fp16_weights else 1e-3
    mode_tag = "FP16-weights" if fp16_weights else "FP32"
    print(f"Exported ONNX ({mode_tag}) to {onnx_path} ({onnx_path.stat().st_size/1024/1024:.2f} MB) | max_abs_diff={max_diff:.2e}")
    if max_diff > tol:
        raise RuntimeError(f"ONNX parity check failed: max_abs_diff={max_diff} > {tol}")


def main():
    parser = argparse.ArgumentParser(description="Export ConvNeXt Multi-Head .pt to .onnx")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_model.pt"))
    parser.add_argument("--onnx-out", type=Path, default=Path("checkpoints/plant_convnext_multihead.onnx"))
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--fp16", action="store_true", help="Compress FP32 weights to FP16 inside ONNX (~53 MB) for GitHub/lightweight distribution.")
    args = parser.parse_args()
    export_to_onnx(args.checkpoint, args.onnx_out, opset=args.opset, fp16_weights=args.fp16)


if __name__ == "__main__":
    main()
