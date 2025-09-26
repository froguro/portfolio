# ONNX Model Analyzer

This Python script analyzes an ONNX model and estimates:

* **FLOPs (Floating Point Operations)** per layer
* **Memory Accessed** per layer
* **Operational Intensity** (FLOPs per byte)
* **Total model FLOPs**
* **Overall computational intensity**

It supports a variety of common ONNX operators and provides a layer-by-layer breakdown if desired.

---

## 📦 Requirements

* Python 3.7+
* `onnx`
* `numpy`

Install the dependencies:

```bash
pip install onnx numpy
```

---

## 📂 Usage

```bash
python analyze_model.py path/to/model.onnx [--verbose]
```

### Arguments:

* `model_path`: Path to your ONNX model file.
* `--verbose`: (Optional) Print detailed stats per layer.

---

## 🔍 Output

The script will print:

* Input tensor shape and size (in bytes)
* Total estimated FLOPs
* Overall computational intensity (FLOPs per byte)
* (Optional with `--verbose`) Per-layer statistics including:

  * Input/Output shape
  * Estimated FLOPs
  * Memory accessed
  * Operational intensity

---

## ✅ Supported Operators

This script currently supports FLOPs/memory estimates for the following ONNX ops:

* `Conv`
* `Gemm`, `MatMul`
* `Relu`, `Sigmoid`, `Tanh`, `LeakyRelu`
* `Add`, `Sub`, `Mul`, `Div`
* `MaxPool`, `AveragePool`, `GlobalAveragePool`
* `BatchNormalization`
* `Softmax`
* `Flatten`, `Reshape`, `Transpose`, `Concat`, `Resize`

Unsupported or unhandled ops are skipped with a warning or silently ignored.
