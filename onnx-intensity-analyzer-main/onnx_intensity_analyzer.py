import onnx
import numpy as np
import os
import tempfile
import argparse
from typing import Optional, List

def load_and_infer_shapes_for_analysis(model_path: str, input_shape: Optional[List[int]] = None):
    """
    Load ONNX model for computational intensity analysis (structure only, no external data needed)
    """
    print(f"Loading model structure for analysis: {model_path}")
    
    try:
        # Load without external data (structure only)
        model = onnx.load(model_path, load_external_data=False)
        print("Loaded model structure without external data")
        
        if input_shape:
            input_tensor = model.graph.input[0]
            for i, dim in enumerate(input_shape):
                input_tensor.type.tensor_type.shape.dim[i].dim_value = dim
            print(f"Modified input shape to: {input_shape}")
        
        # Try shape inference on structure only
        try:
            model = onnx.shape_inference.infer_shapes(model)
            print("Successfully inferred shapes using structure only")
            return model
            
        except ValueError as e:
            if "exceeds maximum protobuf size" in str(e):
                print("Structure too large for regular inference, using path method...")
                
                with tempfile.NamedTemporaryFile(suffix='.onnx', delete=False) as temp_input:
                    temp_input_path = temp_input.name
                
                with tempfile.NamedTemporaryFile(suffix='.onnx', delete=False) as temp_output:
                    temp_output_path = temp_output.name
                
                try:
                    onnx.save(model, temp_input_path)
                    onnx.shape_inference.infer_shapes_path(temp_input_path, temp_output_path)
                    model = onnx.load(temp_output_path, load_external_data=False)
                    print("Successfully inferred shapes using path method")
                    return model
                    
                finally:
                    for temp_path in [temp_input_path, temp_output_path]:
                        if os.path.exists(temp_path):
                            os.unlink(temp_path)
            else:
                raise e
                
    except Exception as e:
        print(f"Error loading model: {e}")
        raise


def get_input_tensor_info(onnx_model):
    input_tensor = onnx_model.graph.input[0]
    tensor_type = input_tensor.type.tensor_type
    elem_type = tensor_type.elem_type
    shape = [int(dim.dim_value) if dim.HasField("dim_value") else 1 for dim in tensor_type.shape.dim]
    return shape, elem_type

def get_input_size_bytes(shape, elem_type):
    dtype_sizes = {
        1: 4, 2: 8, 3: 1, 4: 2, 5: 2,
        6: 4, 7: 8, 9: 2, 10: 2, 11: 8
    }
    return np.prod(shape) * dtype_sizes.get(elem_type, 4)

def get_value_info_by_name(graph, name):
    for value in list(graph.value_info) + list(graph.input) + list(graph.output):
        if value.name == name:
            return value
    return None

def shape_from_value(value_info):
    if value_info is None:
        return None
    return [int(dim.dim_value) if dim.HasField("dim_value") else 1 for dim in value_info.type.tensor_type.shape.dim]

def dtype_size(elem_type):
    return {
        1: 4, 2: 8, 3: 1, 4: 2, 5: 2,
        6: 4, 7: 8, 9: 2, 10: 2, 11: 8
    }.get(elem_type, 4)

def compute_flops_and_collect(model):
    flops = 0
    layer_stats = []

    for node in model.graph.node:
        layer = {
            "name": node.name or node.output[0],
            "type": node.op_type,
            "flops": 0,
            "memory": 0,
            "intensity": 0.0,
            "input_shape": None,
            "output_shape": None
        }

        input_shape = shape_from_value(get_value_info_by_name(model.graph, node.input[0])) if node.input else None
        output_shape = shape_from_value(get_value_info_by_name(model.graph, node.output[0])) if node.output else None
        if input_shape is None or output_shape is None:
            print(f"Warning: Missing shape info for node '{node.name or node.output[0]}', skipping FLOPs calculation.")
            continue

        if node.op_type == "Conv":
            try:
                weight_tensor = next(init for init in model.graph.initializer if init.name == node.input[1])
                out_channels = weight_tensor.dims[0]
                in_channels = weight_tensor.dims[1]
                kernel_size = np.prod(weight_tensor.dims[2:])
                output_elems = np.prod(output_shape)
                # the number of operations consists of in_channels * kernel_size multiplications 
                # and in_channels * kernal_size - 1 additions, approx. in_channels * kernal_size additions
                ops = 2 * output_elems * in_channels * kernel_size
                # how much memory is read/written, multiplied by 4 bytes
                memory = (
                    np.prod(input_shape) +
                    np.prod(weight_tensor.dims) +
                    output_elems
                ) * 4
            except:
                print(f"Warning: Skipping Conv node '{node.name}' due to missing initializers.\n")
                continue

        elif node.op_type in ["Gemm", "MatMul"]:
            try:
                # Try to get input and output shapes for FLOPs calculation
                if input_shape is None or output_shape is None:
                    print(f"Warning: Missing shape info for MatMul node '{node.name or node.output[0]}'. Skipping.")
                    continue

                # MatMul FLOPs: 2 * M * N * K
                # where input shapes: (M x K), (K x N), output shape (M x N)
                M = input_shape[0]
                K = input_shape[1]
                N = output_shape[1]

                ops = 2 * M * N * K
                memory = (np.prod(input_shape) + np.prod(output_shape)) * 4  # approximate bytes: input + output

            except Exception as e:
                print(f"Warning: Exception in MatMul FLOPs calculation: {e}")
                continue

        elif node.op_type in ["Relu", "Sigmoid", "Tanh", "LeakyRelu"]:
            try:
                ops = np.prod(input_shape)
                memory = 2 * ops * 4
            except:
                print(f"Warning: Skipping Relu node '{node.name}' due to missing initializers.\n")
                continue

        elif node.op_type in ["Add", "Mul", "Div", "Sub"]:
            ops = np.prod(output_shape)
            memory = 3 * ops * 4  # two reads + one write

        elif node.op_type in ["MaxPool", "AveragePool"]:
            ops = np.prod(output_shape)
            kernel_shape = None
            for attr in node.attribute:
                if attr.name == "kernel_shape":
                    kernel_shape = np.prod(attr.ints)
            ops *= kernel_shape if kernel_shape else 1
            memory = (np.prod(input_shape) + np.prod(output_shape)) * 4

        elif node.op_type == "GlobalAveragePool":
            ops = np.prod(input_shape)
            memory = (np.prod(input_shape) + np.prod(output_shape)) * 4

        elif node.op_type == "BatchNormalization":
            ops = 4 * np.prod(input_shape)  # mean, var, scale, shift
            memory = 6 * np.prod(input_shape) * 4

        elif node.op_type == "Softmax":
            ops = 5 * np.prod(input_shape)  # exp + sum + div
            memory = 2 * np.prod(input_shape) * 4

        elif node.op_type in ["Flatten", "Reshape", "Transpose", "Concat", "Resize"]:
            ops = 0  # reshapes, etc. don’t compute
            memory = (np.prod(input_shape) + np.prod(output_shape)) * 4

        elif node.op_type == "Dropout":
            continue  # Ignore during inference

        else:
            continue  # Unknown or unsupported

        intensity = ops / memory if memory else 0
        layer.update({
            "input_shape": input_shape,
            "output_shape": output_shape,
            "flops": int(ops),
            "memory": int(memory),
            "intensity": float(intensity)
        })
        flops += ops
        layer_stats.append(layer)

    return flops, layer_stats


def main():
    parser = argparse.ArgumentParser(description="Compute FLOPs and intensity for an ONNX model.")
    parser.add_argument("model_path", type=str, help="Path to the ONNX model file.")
    parser.add_argument("--verbose", action="store_true", help="Print detailed information about each layer.")
    parser.add_argument(
        "--input_shape",
        type=str,
        help="Optional comma-separated shape for the first input, e.g. '1,16'."
    )
    args = parser.parse_args()

#    model = onnx.load(args.model_path, load_external_data=True)
#
#    if args.input_shape:
#        dims = [int(x) for x in args.input_shape.split(",")]
#        input_tensor = model.graph.input[0]
#        for i, dim in enumerate(dims):
#            input_tensor.type.tensor_type.shape.dim[i].dim_value = dim
#        print(f"[INFO] Overridden input shape: {dims}")
#
#    model = onnx.shape_inference.infer_shapes(model)
#
#    onnx.checker.check_model(model)
    model = load_and_infer_shapes_for_analysis(args.model_path)

    input_shape, elem_type = get_input_tensor_info(model)
    input_size = get_input_size_bytes(input_shape, elem_type)

    total_flops, layer_stats = compute_flops_and_collect(model)
    intensity = total_flops / input_size if input_size else 0

    if args.verbose:
        for layer in layer_stats:
            print(f"Layer: {layer['name']} ({layer['type']})")
            print(f"  Input Shape: {layer['input_shape']}")
            print(f"  Output Shape: {layer['output_shape']}")
            print(f"  Estimated FLOPs: {layer['flops']}")
            print(f"  Memory Accessed: {layer['memory']} bytes")
            print(f"  Operational Intensity: {layer['intensity']:.2f} ops/byte\n")

    print(f"Input shape: {input_shape}")
    print(f"Input size: {input_size} bytes")
    print(f"Total FLOPs: {total_flops}")
    print(f"Overall Computational Intensity: {intensity:.2f} FLOPs/byte")

if __name__ == "__main__":
    main()
