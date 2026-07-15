'''Evaluation and Benchmarking Script'''
import argparse
import torch
import time
import json
from pathlib import Path
from models import build_model
from utils.metrics import COCOEvaluator, MetricsTracker
from utils.loss import IoULossBenchmark
from utils.export import AMPTrainer, ONNXExporter, latency_benchmark
from utils.prune import ChannelPruner, PruningReport


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, required=True)
    parser.add_argument('--data', type=str, help='dataset path')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--export-onnx', action='store_true')
    parser.add_argument('--prune', action='store_true')
    parser.add_argument('--iou-compare', action='store_true')
    parser.add_argument('--output', default='results.json')
    return parser.parse_args()


def benchmark_model(model, device):
    shapes = [
        (1, 3, 640, 640), (1, 3, 320, 320),
        (4, 3, 640, 640), (8, 3, 640, 640),
    ]
    results = {}
    for shape in shapes:
        result = latency_benchmark(model, shape, device=device)
        key = f'batch{shape[0]}_res{shape[2]}'
        results[key] = result
        print(f'{key}: {result["fps"]:.1f} FPS ({result["latency_ms"]:.1f}ms)')

    if 'cuda' in device:
        amp_result = AMPTrainer.benchmark(model, (1, 3, 640, 640), device=device)
        results['amp'] = amp_result
        print(f'AMP Speedup: {amp_result["speedup"]:.2f}x')
    return results


def compare_iou_losses():
    bench = IoULossBenchmark()
    torch.manual_seed(42)
    pred = torch.rand(10, 4) * 100
    gt = torch.rand(10, 4) * 100
    results = bench.compare(pred, gt)
    bench.print_table(results)
    return results


def run_pruning(model):
    print("\nRunning sensitivity-guided channel pruning...")
    pruner = ChannelPruner(model)
    # Simulated pruning
    prune_plan = {
        'model.2.cv1.conv': 0.1,
        'model.4.cv1.conv': 0.2,
        'model.6.cv1.conv': 0.3,
        'model.8.cv1.conv': 0.2,
    }
    results = pruner.prune(prune_plan)
    print(PruningReport.format(results['log']))
    return results


def main():
    args = parse_args()
    model = build_model(nc=80, device=args.device)
    ckpt = torch.load(args.weights, map_location=args.device)
    model.load_state_dict(ckpt['model'] if 'model' in ckpt else ckpt)
    model.eval()

    all_results = {}

    if args.benchmark:
        all_results['benchmark'] = benchmark_model(model, args.device)

    if args.iou_compare:
        all_results['iou_comparison'] = compare_iou_losses()

    if args.prune:
        all_results['pruning'] = run_pruning(model)

    if args.export_onnx:
        exporter = ONNXExporter(model)
        onnx_path = exporter.export()
        all_results['onnx'] = {'path': onnx_path}

    with open(args.output, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()
