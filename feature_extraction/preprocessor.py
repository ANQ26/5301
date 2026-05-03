import numpy as np
import torch
from typing import List, Tuple, Optional, Dict, Any, Union
from dataclasses import dataclass
import copy

from .trajectory_extractor import HandwritingTrajectory, TrajectoryPoint


@dataclass
class ProcessingConfig:
    target_length: int = 100
    normalize: bool = True
    normalize_range: Tuple[float, float] = (-1.0, 1.0)
    remove_outliers: bool = True
    outlier_threshold: float = 3.0
    smooth_trajectory: bool = True
    smooth_window: int = 5
    fill_missing: bool = True
    fill_method: str = 'linear'
    include_features: bool = True


class DataPreprocessor:
    def __init__(self, config: Optional[ProcessingConfig] = None):
        self.config = config or ProcessingConfig()
    
    def process_trajectory(
        self,
        trajectory: HandwritingTrajectory,
        config: Optional[ProcessingConfig] = None
    ) -> np.ndarray:
        cfg = config or self.config
        
        if len(trajectory) == 0:
            return np.zeros((cfg.target_length, 7 if cfg.include_features else 2), dtype=np.float32)
        
        processed = trajectory.to_array(include_features=cfg.include_features)
        
        if cfg.remove_outliers:
            processed = self._remove_outliers(processed, cfg.outlier_threshold)
        
        if cfg.smooth_trajectory:
            processed = self._smooth_trajectory(processed, cfg.smooth_window)
        
        if cfg.fill_missing:
            processed = self._fill_missing(processed, cfg.fill_method)
        
        processed = self._resample_trajectory(processed, cfg.target_length)
        
        if cfg.normalize:
            processed = self._normalize_trajectory(processed, cfg.normalize_range)
        
        return processed.astype(np.float32)
    
    def _remove_outliers(
        self,
        trajectory: np.ndarray,
        threshold: float
    ) -> np.ndarray:
        if len(trajectory) < 5:
            return trajectory
        
        x = trajectory[:, 0]
        y = trajectory[:, 1]
        
        x_mean, x_std = np.mean(x), np.std(x)
        y_mean, y_std = np.mean(y), np.std(y)
        
        if x_std > 0 and y_std > 0:
            x_z = np.abs(x - x_mean) / x_std
            y_z = np.abs(y - y_mean) / y_std
            
            valid_mask = (x_z < threshold) & (y_z < threshold)
            
            if np.sum(valid_mask) > 0:
                trajectory = trajectory[valid_mask]
        
        return trajectory
    
    def _smooth_trajectory(
        self,
        trajectory: np.ndarray,
        window_size: int
    ) -> np.ndarray:
        if len(trajectory) < window_size:
            return trajectory
        
        smoothed = np.copy(trajectory)
        half_window = window_size // 2
        
        for i in range(trajectory.shape[1]):
            values = trajectory[:, i]
            for j in range(len(values)):
                start = max(0, j - half_window)
                end = min(len(values), j + half_window + 1)
                smoothed[j, i] = np.mean(values[start:end])
        
        return smoothed
    
    def _fill_missing(
        self,
        trajectory: np.ndarray,
        method: str
    ) -> np.ndarray:
        if not np.isnan(trajectory).any():
            return trajectory
        
        filled = np.copy(trajectory)
        
        for i in range(trajectory.shape[1]):
            col = filled[:, i]
            nan_mask = np.isnan(col)
            
            if np.any(nan_mask):
                if method == 'linear':
                    not_nan = ~nan_mask
                    if np.sum(not_nan) >= 2:
                        x = np.arange(len(col))
                        col[nan_mask] = np.interp(
                            x[nan_mask], x[not_nan], col[not_nan]
                        )
                    else:
                        col[nan_mask] = np.mean(col[not_nan]) if np.sum(not_nan) > 0 else 0
                elif method == 'mean':
                    mean_val = np.mean(col[~nan_mask]) if np.sum(~nan_mask) > 0 else 0
                    col[nan_mask] = mean_val
                elif method == 'nearest':
                    not_nan = ~nan_mask
                    if np.sum(not_nan) > 0:
                        for idx in np.where(nan_mask)[0]:
                            nearest_idx = np.argmin(np.abs(np.arange(len(col))[not_nan] - idx))
                            col[idx] = col[~nan_mask][nearest_idx]
                
                filled[:, i] = col
        
        return filled
    
    def _resample_trajectory(
        self,
        trajectory: np.ndarray,
        target_length: int
    ) -> np.ndarray:
        current_length = len(trajectory)
        
        if current_length == target_length:
            return trajectory
        
        features = trajectory.shape[1]
        resampled = np.zeros((target_length, features), dtype=trajectory.dtype)
        
        if current_length == 0:
            return resampled
        
        if current_length > target_length:
            indices = np.linspace(0, current_length - 1, target_length)
            for i in range(features):
                resampled[:, i] = np.interp(indices, np.arange(current_length), trajectory[:, i])
        else:
            original_indices = np.arange(current_length)
            target_indices = np.linspace(0, current_length - 1, target_length)
            
            for i in range(features):
                resampled[:, i] = np.interp(target_indices, original_indices, trajectory[:, i])
        
        return resampled
    
    def _normalize_trajectory(
        self,
        trajectory: np.ndarray,
        target_range: Tuple[float, float]
    ) -> np.ndarray:
        normalized = np.copy(trajectory)
        
        x = trajectory[:, 0]
        y = trajectory[:, 1]
        
        x_min, x_max = np.min(x), np.max(x)
        y_min, y_max = np.min(y), np.max(y)
        
        x_range = x_max - x_min
        y_range = y_max - y_min
        
        target_min, target_max = target_range
        target_scale = target_max - target_min
        
        if x_range > 0:
            normalized[:, 0] = (x - x_min) / x_range * target_scale + target_min
        if y_range > 0:
            normalized[:, 1] = (y - y_min) / y_range * target_scale + target_min
        
        for i in range(2, trajectory.shape[1]):
            col = trajectory[:, i]
            col_min, col_max = np.min(col), np.max(col)
            col_range = col_max - col_min
            if col_range > 0:
                normalized[:, i] = (col - col_min) / col_range * target_scale + target_min
        
        return normalized
    
    def batch_process(
        self,
        trajectories: List[HandwritingTrajectory],
        config: Optional[ProcessingConfig] = None
    ) -> np.ndarray:
        processed_list = []
        
        for traj in trajectories:
            processed = self.process_trajectory(traj, config)
            processed_list.append(processed)
        
        return np.array(processed_list)
    
    def to_tensor(
        self,
        processed_trajectory: np.ndarray
    ) -> torch.Tensor:
        if processed_trajectory.ndim == 2:
            return torch.tensor(processed_trajectory, dtype=torch.float32)
        elif processed_trajectory.ndim == 3:
            return torch.tensor(processed_trajectory, dtype=torch.float32)
        else:
            raise ValueError(f"Unexpected array dimensions: {processed_trajectory.ndim}")
    
    def augment_trajectory(
        self,
        trajectory: np.ndarray,
        scale: Tuple[float, float] = (0.8, 1.2),
        rotation: Tuple[float, float] = (-10, 10),
        translation: Tuple[float, float] = (-0.1, 0.1)
    ) -> np.ndarray:
        augmented = np.copy(trajectory)
        
        scale_factor = np.random.uniform(scale[0], scale[1])
        augmented[:, 0] *= scale_factor
        augmented[:, 1] *= scale_factor
        
        angle_deg = np.random.uniform(rotation[0], rotation[1])
        angle_rad = np.radians(angle_deg)
        cos_angle = np.cos(angle_rad)
        sin_angle = np.sin(angle_rad)
        
        cx = np.mean(augmented[:, 0])
        cy = np.mean(augmented[:, 1])
        
        x_centered = augmented[:, 0] - cx
        y_centered = augmented[:, 1] - cy
        
        augmented[:, 0] = cx + x_centered * cos_angle - y_centered * sin_angle
        augmented[:, 1] = cy + x_centered * sin_angle + y_centered * cos_angle
        
        tx = np.random.uniform(translation[0], translation[1])
        ty = np.random.uniform(translation[0], translation[1])
        augmented[:, 0] += tx
        augmented[:, 1] += ty
        
        return augmented
