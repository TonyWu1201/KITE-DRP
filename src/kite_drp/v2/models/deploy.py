"""Audit a single Stage 4 student using strictly training-fold calibration inputs."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from kite_drp.v2.contracts import sha256_file
from kite_drp.v2.models.student import StudentNet
from kite_drp.v2.teachers import atomic_output, write_summary

_INPUTS = ("x", "availability", "feature_mask")
_OUTPUTS = ("mu", "sigma", "hallmark")
_OPSET = 17


def _check_graph(path: Path, *, quantized: bool) -> None:
    import onnx

    model = onnx.load(path)
    onnx.checker.check_model(model)
    graph = model.graph
    versions = {op.domain: op.version for op in model.opset_import}
    if versions.get("") != _OPSET:
        raise ValueError("Unexpected ONNX opset")
    if (
        tuple(n.name for n in graph.input) != _INPUTS
        or tuple(n.name for n in graph.output) != _OUTPUTS
    ):
        raise ValueError("Unexpected deployment inputs or outputs")
    for item in (*graph.input, *graph.output):
        if any(dim.dim_value <= 0 for dim in item.type.tensor_type.shape.dim):
            raise ValueError("Expected a static shape")
    names = [n.name for n in (*graph.node, *graph.initializer)]
    forbidden = ("teacher", "selector", "projector", "crispr", "new_drug")
    if any(term in name.lower() for term in forbidden for name in names):
        raise ValueError("Training-only parameters in deployment graph")
    for node in graph.node:
        if node.domain not in ("", "ai.onnx") or node.op_type.startswith(
            ("Random", "Dropout", "Multinomial", "Bernoulli", "If", "Loop", "Scan")
        ):
            raise ValueError(f"Unexpected operator {node.domain}/{node.op_type}")
    if quantized:
        has_int8 = any(
            t.data_type == onnx.TensorProto.INT8 and len(t.dims) == 2 for t in graph.initializer
        )
        if not has_int8 or not any(n.op_type == "DequantizeLinear" for n in graph.node):
            raise ValueError("No INT8 matrices in QDQ export")


def _quantize(source: Path, dest: Path, rows: list[dict[str, np.ndarray]]) -> None:
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self.it = iter(rows)

        def get_next(self) -> dict[str, np.ndarray] | None:
            return next(self.it, None)

        def rewind(self) -> None:
            self.it = iter(rows)

    prepared = dest.with_name("prepared.onnx")
    # Preserve residual additions separately. MatMulAddFusion would treat
    # activations from other branches as dynamic GEMM biases during QDQ.
    quant_pre_process(str(source), str(prepared), skip_symbolic_shape=True, skip_optimization=True)
    quantize_static(
        str(prepared),
        str(dest),
        Reader(),
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        calibration_providers=["CPUExecutionProvider"],
    )


def _max_error(
    path: Path, rows: list[dict[str, np.ndarray]], refs: list[tuple[np.ndarray, ...]]
) -> float:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    maximum = 0.0
    for inputs, expected in zip(rows, refs, strict=True):
        actual = session.run(list(_OUTPUTS), inputs)
        for y, target in zip(actual, expected, strict=True):
            if y.shape != target.shape or not np.isfinite(y).all() or not np.isfinite(target).all():
                raise ValueError("Non-finite or incorrectly shaped deployment output")
            maximum = max(maximum, float(np.abs(y - target).max()))
        if not (actual[1] > 0).all():
            raise ValueError("Deployment uncertainty must be positive")
    return maximum


@torch.no_grad()
def audit_deployment(
    model: StudentNet,
    x: np.ndarray | Tensor,
    availability: np.ndarray | Tensor | None = None,
    feature_mask: np.ndarray | Tensor | None = None,
    *,
    out_dir: str | Path | None = None,
    max_samples: int = 32,
) -> dict[str, Any]:
    """Measure opset-17 fidelity and actual static INT8 size on a single student.

    Pass only rows from the current outer training fold. The first max_samples
    calibrate activation ranges and check conversion fidelity, never predictive
    quality. The optional manifest is published after both models are verified.
    """
    if max_samples < 1 or not len(x):
        raise ValueError("Missing training calibration rows")

    def as_cpu(value: np.ndarray | Tensor) -> Tensor:
        return torch.as_tensor(value[:max_samples], device="cpu", dtype=torch.float32)

    inputs = model._inputs(
        as_cpu(x),
        None if availability is None else as_cpu(availability),
        None if feature_mask is None else as_cpu(feature_mask),
    )
    deploy = model.export_deploy_model().cpu().float()
    rows: list[dict[str, np.ndarray]] = []
    refs: list[tuple[np.ndarray, ...]] = []
    for i in range(len(inputs[0])):
        sample = tuple(t[i : i + 1] for t in inputs)
        rows.append(dict(zip(_INPUTS, (t.numpy() for t in sample), strict=True)))
        refs.append(tuple(t.numpy() for t in deploy(*sample)))

    with tempfile.TemporaryDirectory(prefix="kite-student-") as tmp:
        fp = Path(tmp) / "student.fp32.onnx"
        q8 = Path(tmp) / "student.int8.onnx"
        # Pin the legacy exporter, which emits native opset-17 operators.
        torch.onnx.export(
            deploy,
            tuple(t[:1] for t in inputs),
            str(fp),
            input_names=list(_INPUTS),
            output_names=list(_OUTPUTS),
            opset_version=_OPSET,
            dynamo=False,
        )
        _check_graph(fp, quantized=False)
        fp_error = _max_error(fp, rows, refs)
        if fp_error >= 1e-5:
            raise ValueError(f"FP32 alignment failed: max absolute error {fp_error:g}")
        _quantize(fp, q8, rows)
        _check_graph(q8, quantized=True)
        q_error = _max_error(q8, rows, refs)
        params = sum(p.numel() for p in deploy.parameters())
        max_params, max_bytes = model.config.deploy_limits
        size = q8.stat().st_size
        result = {
            "opset": _OPSET,
            "n_calibration": len(rows),
            "deploy_params": params,
            "est_int8_mb": params / 1e6,
            "fp32_bytes": fp.stat().st_size,
            "int8_bytes": size,
            "int8_mb": size / 1e6,
            "fp32_max_abs_error": fp_error,
            "int8_max_abs_error": q_error,
            "budget_passed": params <= max_params and size <= max_bytes,
            "fp32_sha256": sha256_file(fp),
            "int8_sha256": sha256_file(q8),
        }
        if out_dir is not None:
            for path in (fp, q8):
                with atomic_output(Path(out_dir) / path.name) as sink:
                    sink.write(path.read_bytes())
            write_summary(Path(out_dir) / "deployment.json", result)
        return result
