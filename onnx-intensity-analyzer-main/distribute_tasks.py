import ray
import onnxruntime as ort
import onnx
import numpy as np
import socket
import os
import time
import psutil
from typing import Dict, Any, Optional, List

# Start Ray with dashboard
ray.init(dashboard_host="0.0.0.0", dashboard_port=8265, ignore_reinit_error=True)

class ComputationalIntensityCalculator:
     """Your original computational intensity calculator"""
     
     @staticmethod
     def get_input_tensor_info(onnx_model):
         input_tensor = onnx_model.graph.input[0]
         tensor_type = input_tensor.type.tensor_type
         elem_type = tensor_type.elem_type
         shape = [int(dim.dim_value) if dim.HasField("dim_value") else 1 
                 for dim in tensor_type.shape.dim]
         return shape, elem_type
 
     @staticmethod
     def get_input_size_bytes(shape, elem_type):
         dtype_sizes = {
             1: 4, 2: 8, 3: 1, 4: 2, 5: 2,
             6: 4, 7: 8, 9: 2, 10: 2, 11: 8
         }
         return np.prod(shape) * dtype_sizes.get(elem_type, 4)
 
     @staticmethod
     def get_value_info_by_name(graph, name):
         for value in list(graph.value_info) + list(graph.input) + list(graph.output):
             if value.name == name:
                 return value
         return None
 
     @staticmethod
     def shape_from_value(value_info):
         if value_info is None:
             return None
         return [int(dim.dim_value) if dim.HasField("dim_value") else 1 
                 for dim in value_info.type.tensor_type.shape.dim]
 
     @staticmethod
     def dtype_size(elem_type):
         return {
             1: 4, 2: 8, 3: 1, 4: 2, 5: 2,
             6: 4, 7: 8, 9: 2, 10: 2, 11: 8
         }.get(elem_type, 4)
 
     @staticmethod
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
 
             input_shape = ComputationalIntensityCalculator.shape_from_value(
                 ComputationalIntensityCalculator.get_value_info_by_name(model.graph, node.input[0])
             ) if node.input else None
             
             output_shape = ComputationalIntensityCalculator.shape_from_value(
                 ComputationalIntensityCalculator.get_value_info_by_name(model.graph, node.output[0])
             ) if node.output else None
 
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
                 ops = 0  # reshapes, etc. don't compute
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
 
     @classmethod
     def analyze_model(cls, model_path: str, input_shape: Optional[List[int]] = None, verbose: bool = False):
         """Analyze ONNX model and return computational intensity"""
         model = onnx.load(model_path, load_external_data=True)
 
         if input_shape:
             dims = input_shape
             input_tensor = model.graph.input[0]
             for i, dim in enumerate(dims):
                 input_tensor.type.tensor_type.shape.dim[i].dim_value = dim
             if verbose:
                 print(f"[INFO] Overridden input shape: {dims}")
 
         model = onnx.shape_inference.infer_shapes(model)
         onnx.checker.check_model(model)
 
         input_shape_actual, elem_type = cls.get_input_tensor_info(model)
         input_size = cls.get_input_size_bytes(input_shape_actual, elem_type)
 
         total_flops, layer_stats = cls.compute_flops_and_collect(model)
         intensity = total_flops / input_size if input_size else 0
 
         if verbose:
             for layer in layer_stats:
                 print(f"Layer: {layer['name']} ({layer['type']})")
                 print(f"  Input Shape: {layer['input_shape']}")
                 print(f"  Output Shape: {layer['output_shape']}")
                 print(f"  Estimated FLOPs: {layer['flops']}")
                 print(f"  Memory Accessed: {layer['memory']} bytes")
                 print(f"  Operational Intensity: {layer['intensity']:.2f} ops/byte\n")
 
         return {
             "input_shape": input_shape_actual,
             "input_size": input_size,
             "total_flops": total_flops,
             "intensity": intensity,
             "layer_stats": layer_stats
         }

@ray.remote(num_cpus=1, resources={"device": 1})
class DeviceWorker:
    def __init__(self):
        self.name = "device"
        self.hostname = socket.gethostname()
        self.pid = os.getpid()
        self.providers = ['CPUExecutionProvider']
        print(f"[{self.name.upper()}] Started on HOST: {self.hostname}, PID: {self.pid}")
    
    def get_node_info(self):
        return {
            "worker_type": self.name,
            "hostname": self.hostname,
            "pid": self.pid,
            "cpu_count": psutil.cpu_count(),
            "memory_gb": psutil.virtual_memory().total / (1024**3),
            "ray_node_id": ray.get_runtime_context().get_node_id()
        }
    
    def run_inference(self, model_path: str, inputs: Dict[str, np.ndarray], intensity_info: Dict):
        node_info = self.get_node_info()
        
        print(f"[{self.name.upper()}] EXECUTING ON:")
        print(f"  Hostname: {node_info['hostname']}")
        print(f"  Ray Node ID: {node_info['ray_node_id']}")
        print(f"  Process ID: {node_info['pid']}")
        print(f"  Model: {model_path}")
        print(f"  Computational Intensity: {intensity_info['intensity']:.2f} FLOPs/byte")
        print(f"  Total FLOPs: {intensity_info['total_flops']:,}")
        
        start_time = time.time()
        
        try:
            session = ort.InferenceSession(model_path, providers=self.providers)
            outputs = session.run(None, inputs)
            inference_time = time.time() - start_time
            
            return {
                "worker_type": self.name,
                "node_info": node_info,
                "intensity_info": intensity_info,
                "outputs": outputs,
                "inference_time": inference_time,
                "success": True,
                "output_shapes": [out.shape for out in outputs]
            }
        except Exception as e:
            return {
                "worker_type": self.name,
                "node_info": node_info,
                "intensity_info": intensity_info,
                "success": False,
                "error": str(e),
                "inference_time": time.time() - start_time
            }

@ray.remote(num_cpus=2, resources={"server": 1})
class ServerWorker:
    def __init__(self):
        self.name = "server"
        self.hostname = socket.gethostname()
        self.pid = os.getpid()
        available_providers = ort.get_available_providers()
        if 'CUDAExecutionProvider' in available_providers:
            self.providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        else:
            self.providers = ['CPUExecutionProvider']
        print(f"[{self.name.upper()}] Started on HOST: {self.hostname}, PID: {self.pid}")
    
    def get_node_info(self):
        return {
            "worker_type": self.name,
            "hostname": self.hostname,
            "pid": self.pid,
            "cpu_count": psutil.cpu_count(),
            "memory_gb": psutil.virtual_memory().total / (1024**3),
            "ray_node_id": ray.get_runtime_context().get_node_id(),
            "providers": self.providers
        }
    
    def run_inference(self, model_path: str, inputs: Dict[str, np.ndarray], intensity_info: Dict):
        node_info = self.get_node_info()
        
        print(f"[{self.name.upper()}] EXECUTING ON:")
        print(f"  Hostname: {node_info['hostname']}")
        print(f"  Ray Node ID: {node_info['ray_node_id']}")
        print(f"  Process ID: {node_info['pid']}")
        print(f"  Providers: {node_info['providers']}")
        print(f"  Model: {model_path}")
        print(f"  Computational Intensity: {intensity_info['intensity']:.2f} FLOPs/byte")
        print(f"  Total FLOPs: {intensity_info['total_flops']:,}")
        
        start_time = time.time()
        
        try:
            session = ort.InferenceSession(model_path, providers=self.providers)
            outputs = session.run(None, inputs)
            inference_time = time.time() - start_time
            
            return {
                "worker_type": self.name,
                "node_info": node_info,
                "intensity_info": intensity_info,
                "outputs": outputs,
                "inference_time": inference_time,
                "success": True,
                "output_shapes": [out.shape for out in outputs]
            }
        except Exception as e:
            return {
                "worker_type": self.name,
                "node_info": node_info,
                "intensity_info": intensity_info,
                "success": False,
                "error": str(e),
                "inference_time": time.time() - start_time
            }

class IntensityBasedDistributedRunner:
    def __init__(self, intensity_threshold: float = 1.0):
        """
        Initialize distributed runner with your computational intensity calculator
        
        Args:
            intensity_threshold: FLOPs/byte threshold for routing decisions
        """
        self.device_worker = DeviceWorker.remote()
        self.server_worker = ServerWorker.remote()
        self.intensity_threshold = intensity_threshold
        self.calculator = ComputationalIntensityCalculator()
        
        print(f"Intensity-based distributed runner initialized")
        print(f"Intensity threshold: {intensity_threshold} FLOPs/byte")
        print(f"- Models with intensity > {intensity_threshold} → SERVER")
        print(f"- Models with intensity ≤ {intensity_threshold} → DEVICE")
    
    async def verify_node_assignments(self):
        """Verify which nodes our workers are running on"""
        print(f"\n{'='*70}")
        print("VERIFYING NODE ASSIGNMENTS")
        print(f"{'='*70}")
        
        device_info = await self.device_worker.get_node_info.remote()
        server_info = await self.server_worker.get_node_info.remote()
        
        print(f"DEVICE WORKER:")
        print(f"  Hostname: {device_info['hostname']}")
        print(f"  Ray Node ID: {device_info['ray_node_id']}")
        print(f"  Process ID: {device_info['pid']}")
        
        print(f"\nSERVER WORKER:")
        print(f"  Hostname: {server_info['hostname']}")
        print(f"  Ray Node ID: {server_info['ray_node_id']}")
        print(f"  Process ID: {server_info['pid']}")
        print(f"  Providers: {server_info.get('providers', 'N/A')}")
        
        if device_info['ray_node_id'] != server_info['ray_node_id']:
            print(f"\n✅ WORKERS ARE ON DIFFERENT RAY NODES!")
        else:
            print(f"\n⚠️  WORKERS ARE ON THE SAME RAY NODE (normal for local testing)")
        
        return device_info, server_info
    
    async def run_task(self, model_path: str, inputs: Dict[str, np.ndarray], 
                      input_shape: Optional[List[int]] = None, verbose: bool = False):
        """Run inference task using computational intensity for routing"""
        
        print(f"\n{'='*80}")
        print(f"ANALYZING MODEL: {model_path}")
        print(f"{'='*80}")
        
        # Use your computational intensity calculator
        intensity_info = self.calculator.analyze_model(model_path, input_shape, verbose)
        
        print(f"COMPUTATIONAL ANALYSIS RESULTS:")
        print(f"  Input shape: {intensity_info['input_shape']}")
        print(f"  Input size: {intensity_info['input_size']:,} bytes")
        print(f"  Total FLOPs: {intensity_info['total_flops']:,}")
        print(f"  Computational Intensity: {intensity_info['intensity']:.4f} FLOPs/byte")
        print(f"  Threshold: {self.intensity_threshold} FLOPs/byte")
        
        # Make routing decision based on computational intensity
        if intensity_info['intensity'] > self.intensity_threshold:
            print(f"\nHIGH INTENSITY → ROUTING TO SERVER")
            print(f"   ({intensity_info['intensity']:.4f} > {self.intensity_threshold})")
            worker = self.server_worker
        else:
            print(f"\nLOW INTENSITY → ROUTING TO DEVICE")
            print(f"   ({intensity_info['intensity']:.4f} ≤ {self.intensity_threshold})")
            worker = self.device_worker
        
        # Execute the task
        result = await worker.run_inference.remote(model_path, inputs, intensity_info)
        
        print(f"\n{'='*80}")
        print(f"TASK COMPLETED")
        print(f"Worker Type: {result['worker_type'].upper()}")
        print(f"Hostname: {result['node_info']['hostname']}")
        print(f"Ray Node ID: {result['node_info']['ray_node_id']}")
        print(f"Success: {result['success']}")
        print(f"Inference Time: {result['inference_time']:.3f}s")
        if result['success']:
            print(f"Output Shape: {result['output_shapes'][0]}")
        else:
            print(f"Error: {result['error']}")
        print(f"{'='*80}")
        
        return result

# Test function
async def test_intensity_based_distribution():
    print(f"\n{'='*100}")
    print("TESTING INTENSITY-BASED DISTRIBUTED ONNX INFERENCE")
    print(f"{'='*100}")
    
    # Dashboard info
    print(f"Ray Dashboard: http://localhost:8265")
    print(f"Check the Actors tab to see DeviceWorker and ServerWorker")
    
    # Create runner with your intensity threshold
    runner = IntensityBasedDistributedRunner(intensity_threshold=100.0)
    
    # Verify node assignments
    await runner.verify_node_assignments()
    
    # Test with MatMul model
    inputs = {
        "A": np.random.random((1024, 2048)).astype(np.float32),
        "B": np.random.random((2048, 512)).astype(np.float32)
    }
    
    print(f"\nTest input shapes: A{inputs['A'].shape}, B{inputs['B'].shape}")
    
    # Run task with detailed analysis
    result = await runner.run_task(
        "matmul.onnx", 
        inputs, 
        input_shape=[1024, 2048], 
        verbose=True  # Show layer-by-layer analysis
    )
    
    if result['success']:
        print(f"\n✅ VERIFICATION COMPLETE!")
        print(f"Routed to: {result['worker_type']} worker")
        print(f"Executed on: {result['node_info']['hostname']}")
        print(f"Computational intensity: {result['intensity_info']['intensity']:.4f} FLOPs/byte")
        
        # Verify mathematical correctness
        expected = np.matmul(inputs['A'], inputs['B'])
        is_correct = np.allclose(result['outputs'][0], expected)
        print(f"Mathematical correctness: {is_correct}")
        
        if is_correct:
            print(f"Math verification passed")
        else:
            print(f"Math verification failed")
    else:
        print(f"Failed: {result['error']}")

if __name__ == "__main__":
    import asyncio
    
    try:
        asyncio.run(test_intensity_based_distribution())
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        print("\nShutting down Ray...")
        ray.shutdown()

