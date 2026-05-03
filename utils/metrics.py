import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve
)


def calculate_metrics(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    y_prob: Optional[torch.Tensor] = None,
    average: str = 'weighted'
) -> Dict[str, float]:
    y_true_np = y_true.cpu().numpy()
    y_pred_np = y_pred.cpu().numpy()
    
    metrics = {
        'accuracy': accuracy_score(y_true_np, y_pred_np),
        'precision': precision_score(y_true_np, y_pred_np, average=average, zero_division=0),
        'recall': recall_score(y_true_np, y_pred_np, average=average, zero_division=0),
        'f1': f1_score(y_true_np, y_pred_np, average=average, zero_division=0)
    }
    
    if y_prob is not None:
        y_prob_np = y_prob.cpu().numpy()
        try:
            if y_prob_np.ndim == 1:
                metrics['auc'] = roc_auc_score(y_true_np, y_prob_np)
            else:
                metrics['auc'] = roc_auc_score(y_true_np, y_prob_np, multi_class='ovr')
        except Exception:
            pass
    
    return metrics


def calculate_eer(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    
    eer_threshold = thresholds[np.nanargmin(np.absolute((fnr - fpr)))]
    eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
    
    return float(eer)


def calculate_far_frr(y_true: np.ndarray, y_scores: np.ndarray, threshold: float) -> Tuple[float, float]:
    y_pred = (y_scores >= threshold).astype(int)
    
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tp = np.sum((y_true == 1) & (y_pred == 1))
    
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    frr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    
    return float(far), float(frr)


def confidence_interval(metric_value: float, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    import scipy.stats as stats
    se = np.sqrt(metric_value * (1 - metric_value) / n)
    z = stats.norm.ppf((1 + confidence) / 2)
    margin = z * se
    return max(0, metric_value - margin), min(1, metric_value + margin)


class AverageMeter:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0.0
    
    def __repr__(self):
        return f'AverageMeter(val={self.val:.4f}, avg={self.avg:.4f}, count={self.count})'


class MetricTracker:
    def __init__(self):
        self.metrics: Dict[str, AverageMeter] = {}
    
    def update(self, metrics_dict: Dict[str, float], n: int = 1):
        for key, value in metrics_dict.items():
            if key not in self.metrics:
                self.metrics[key] = AverageMeter()
            self.metrics[key].update(value, n)
    
    def get(self, key: str) -> float:
        return self.metrics.get(key, AverageMeter()).avg
    
    def get_all(self) -> Dict[str, float]:
        return {key: meter.avg for key, meter in self.metrics.items()}
    
    def reset(self):
        for meter in self.metrics.values():
            meter.reset()
    
    def __repr__(self):
        return f'MetricTracker({self.get_all()})'
