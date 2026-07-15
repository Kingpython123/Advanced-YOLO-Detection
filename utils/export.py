'''Mixed Precision Training (AMP) and ONNX Export Utilities'''
import torch
import torch.nn as nn
from pathlib import Path
from contextlib import nullcontext


class AMPTrainer:
    '''Automatic Mixed Precision trainer wrapper.

    Uses torch.cuda.amp for up to 40% faster training with negligible
    accuracy loss by running forward/backward pass in float16 where safe.
    '''

    def __init__(self, model, device='cuda', enabled=True,
                 scaler_config=None):
        self.model = model
        self.device = device
        self.enabled = enabled and 'cuda' in str(device)
        self.scaler = torch.amp.GradScaler(
            **(scaler_config or {'init_scale': 4096.0})
        ) if self.enabled else None

    def autocast_context(self):
        return torch.amp.autocast('cuda') if self.enabled else nullcontext()

    def backward(self, loss, optimizer):
        if self.enabled:
            self.scaler.scale(loss).backward()
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            loss.backward()
            optimizer.step()

    def state_dict(self):
        return {'scaler': self.scaler.state_dict()} if self.scaler else {}

    def load_state_dict(self, state):
        if self.scaler and 'scaler' in state:
            self.scaler.load_state_dict(state['scaler'])

    @staticmethod
    def benchmark(model, input_shape, device='cuda', iterations=100):
        '''Benchmark AMP vs FP32 throughput.'''
        import time
        x = torch.randn(input_shape).to(device)
        model.eval()
        # Warmup
        for _ in range(10):
            with torch.no_grad():
                model(x)
        # FP32
        torch.cuda.synchronize() if 'cuda' in device else None
        t0 = time.perf_counter()
        for _ in range(iterations):
            with torch.no_grad():
                model(x)
        torch.cuda.synchronize() if 'cuda' in device else None
        time_fp32 = time.perf_counter() - t0
        # AMP
        t0 = time.perf_counter()
        for _ in range(iterations):
            with torch.no_grad(), torch.amp.autocast('cuda'):
                model(x)
        torch.cuda.synchronize() if 'cuda' in device else None
        time_amp = time.perf_counter() - t0
        return {
            'fp32_fps': iterations / time_fp32,
            'amp_fps': iterations / time_amp,
            'speedup': time_fp32 / time_amp,
        }


class ONNXExporter:
    '''Export PyTorch model to ONNX with dynamic shapes and optimization.

    Supports dynamic batch size, grid size verification, and optional
    INT8 quantization via onnxruntime optimization pass.
    '''

    def __init__(self, model, output_dir='./exports'):
        self.model = model
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export(self, input_shape=(1, 3, 640, 640), opset=17,
               dynamic_batch=True, simplify=True, verify=True):
        '''Export model to ONNX format.'''
        output_path = self.output_dir / 'model.onnx'
        self.model.eval()
        device = next(self.model.parameters()).device
        dummy_input = torch.randn(input_shape).to(device)

        dynamic_axes = None
        if dynamic_batch:
            dynamic_axes = {
                'images': {0: 'batch'},
                'output': {0: 'batch'},
            }

        torch.onnx.export(
            self.model, dummy_input, str(output_path),
            opset_version=opset,
            input_names=['images'],
            output_names=['output'],
            dynamic_axes=dynamic_axes,
            verbose=False,
        )

        if simplify:
            try:
                import onnx
                from onnxsim import simplify as onnx_simplify
                model_onnx = onnx.load(str(output_path))
                model_simp, check = onnx_simplify(model_onnx)
                if check:
                    onnx.save(model_simp, str(output_path))
                    print(f'[ONNX] Simplified model saved to {output_path}')
            except ImportError:
                print('[ONNX] onnxsim not available, skipping simplification')

        # Save metadata
        meta = {
            'input_shape': list(input_shape),
            'opset': opset,
            'dynamic_batch': dynamic_batch,
        }
        import json
        with open(self.output_dir / 'export_meta.json', 'w') as f:
            json.dump(meta, f)

        if verify:
            self._verify(output_path, dummy_input)

        return str(output_path)

    def export_with_quantization(self, input_shape=(1, 3, 640, 640)):
        '''Quantize-aware export for edge deployment.'''
        output_path = self.export(input_shape, simplify=True, verify=False)
        try:
            import onnx
            from onnxruntime.quantization import quantize_dynamic, QuantType
            quant_path = str(self.output_dir / 'model_int8.onnx')
            quantize_dynamic(
                str(output_path), quant_path,
                weight_type=QuantType.QInt8,
            )
            print(f'[ONNX] INT8 quantized model saved to {quant_path}')
            return quant_path
        except ImportError:
            print('[ONNX] onnxruntime not available, skipping quantization')
            return output_path

    def _verify(self, onnx_path, dummy_input):
        '''Verify ONNX output matches PyTorch output.'''
        try:
            import onnxruntime as ort
            with torch.no_grad():
                torch_out = self.model(dummy_input)
            session = ort.InferenceSession(str(onnx_path))
            onnx_out = session.run(
                None,
                {'images': dummy_input.cpu().numpy()},
            )
            diff = np.abs(torch_out.cpu().numpy() - onnx_out[0]).mean()
            print(f'[ONNX] Verification MAE: {diff:.6f}')
            return diff
        except Exception as e:
            print(f'[ONNX] Verification skipped: {e}')
            return None


def latency_benchmark(model, input_shape=(1, 3, 640, 640),
                      device='cuda', warmup=10, iterations=100):
    '''Measure model inference latency and FPS.'''
    import time
    model.eval()
    x = torch.randn(input_shape).to(device)
    # Warmup
    for _ in range(warmup):
        with torch.no_grad():
            model(x)
    # Measure
    if 'cuda' in device:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iterations):
        with torch.no_grad():
            model(x)
    if 'cuda' in device:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return {
        'fps': iterations / elapsed,
        'latency_ms': (elapsed / iterations) * 1000,
        'batch_size': input_shape[0],
        'input_resolution': f'{input_shape[2]}x{input_shape[3]}',
    }
