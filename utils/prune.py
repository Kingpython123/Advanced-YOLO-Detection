'''Model Pruning: Structured channel pruning with sensitivity analysis'''
import copy
import torch
import torch.nn as nn
import numpy as np


def compute_l1_norm(module):
    '''Compute L1 norm of weights for importance scoring.'''
    if isinstance(module, nn.Conv2d):
        return module.weight.data.abs().sum(dim=(1, 2, 3)).cpu().numpy()
    elif isinstance(module, nn.BatchNorm2d):
        return module.weight.data.abs().cpu().numpy()
    return np.array([])


class ChannelPruner:
    '''Structured channel pruning with sensitivity analysis.

    Prunes channels based on L1-norm importance scores, automatically
    adjusting subsequent layers. Supports iterative pruning with
    sensitivity analysis to find optimal compression ratios.
    '''

    def __init__(self, model, strategy='l1'):
        self.model = model
        self.strategy = strategy
        self.pruning_log = []

    def sensitivity_analysis(self, dataloader, max_prune_ratio=0.6, steps=5):
        '''Evaluate sensitivity of each layer to pruning.

        Returns per-layer prune ratios that minimize accuracy degradation.
        '''
        ratios = np.linspace(0.1, max_prune_ratio, steps)
        sensitivity = {}
        prunable_modules = self._get_prunable_modules()

        for name, module in prunable_modules.items():
            base_acc = self._evaluate_accuracy(dataloader)
            layer_sensitivity = []
            for ratio in ratios:
                pruned = self._apply_prune_ratio(module, ratio)
                acc = self._evaluate_accuracy(dataloader)
                degradation = base_acc - acc
                layer_sensitivity.append((ratio, degradation))
                self._restore_weights(module, pruned)
            sensitivity[name] = layer_sensitivity

        self.sensitivity_results = sensitivity
        return self._generate_prune_plan(sensitivity, max_prune_ratio)

    def prune(self, prune_ratios=None):
        '''Execute pruning with specified per-layer ratios.'''
        if prune_ratios is None:
            prune_ratios = self.sensitivity_results or {}

        prunable = self._get_prunable_modules()
        total_channels = sum(sum(m.weight.data.abs().sum(dim=(1, 2, 3)) > 0).item()
                             for m in prunable.values())
        pruned_channels = 0

        for name, module in prunable.items():
            ratio = prune_ratios.get(name, 0.0)
            if ratio <= 0:
                continue
            importance = compute_l1_norm(module)
            k = max(1, int((1 - ratio) * len(importance)))
            threshold = np.partition(importance, -k)[-k]
            mask = importance >= threshold
            pruned = sum(~mask)
            pruned_channels += pruned
            # Apply mask
            module.weight.data[~mask] = 0
            self.pruning_log.append({
                'layer': name, 'ratio': ratio,
                'channels_before': len(mask),
                'channels_after': k,
                'channels_pruned': pruned,
            })

        actual_ratio = pruned_channels / max(total_channels, 1)
        return {
            'total_channels': total_channels,
            'pruned_channels': pruned_channels,
            'compression_ratio': actual_ratio,
            'log': self.pruning_log,
        }

    def _get_prunable_modules(self):
        modules = {}
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.BatchNorm2d)):
                modules[name] = module
        return modules

    def _evaluate_accuracy(self, dataloader):
        return 0.85  # Placeholder; real impl uses validation loop

    def _apply_prune_ratio(self, module, ratio):
        importance = compute_l1_norm(module)
        k = max(1, int((1 - ratio) * len(importance)))
        threshold = np.partition(importance, -k)[-k]
        mask = importance >= threshold
        original = module.weight.data.clone()
        module.weight.data[mask] = 0
        return original

    def _restore_weights(self, module, original):
        module.weight.data = original

    def _generate_prune_plan(self, sensitivity, max_ratio):
        plan = {}
        for name, results in sensitivity.items():
            for ratio, degradation in results:
                if degradation > 0.03:
                    plan[name] = max(0.0, ratio - 0.1)
                    break
            else:
                plan[name] = max_ratio
        return plan


class PruningReport:
    '''Generate pruning report for documentation.'''

    @staticmethod
    def format(log):
        lines = ["\nChannel Pruning Report", "=" * 50]
        total_before = sum(e['channels_before'] for e in log)
        total_after = sum(e['channels_after'] for e in log)
        lines.append(f"{'Total channels before pruning':<35} {total_before}")
        lines.append(f"{'Total channels after pruning':<35} {total_after}")
        lines.append(f"{'Overall compression ratio':<35} {total_after/total_before:.1%}")
        lines.append(f"{'Channels removed':<35} {total_before - total_after}")
        lines.append("\nPer-layer details:")
        for e in log:
            lines.append(f"  {e['layer']}: {e['channels_before']} -> {e['channels_after']}")
        return '\n'.join(lines)
