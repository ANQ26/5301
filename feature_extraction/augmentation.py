import numpy as np
import torch
from typing import List, Tuple, Optional, Dict, Any, Callable
from dataclasses import dataclass
import copy
import random

from .trajectory_extractor import HandwritingTrajectory, TrajectoryPoint
from .preprocessor import DataPreprocessor


@dataclass
class AugmentationConfig:
    apply_probability: float = 0.5
    augmentations: List[str] = None
    
    def __post_init__(self):
        if self.augmentations is None:
            self.augmentations = [
                'scale', 'rotate', 'translate', 'add_noise',
                'time_warp', 'dropout', 'velocity_change'
            ]


class DataAugmentation:
    def __init__(self, config: Optional[AugmentationConfig] = None):
        self.config = config or AugmentationConfig()
        self._setup_augmentation_functions()
    
    def _setup_augmentation_functions(self):
        self._aug_functions = {
            'scale': self._scale_augmentation,
            'rotate': self._rotate_augmentation,
            'translate': self._translate_augmentation,
            'add_noise': self._add_noise_augmentation,
            'time_warp': self._time_warp_augmentation,
            'dropout': self._dropout_augmentation,
            'velocity_change': self._velocity_change_augmentation,
            'stretch': self._stretch_augmentation,
            'compress': self._compress_augmentation,
            'jitter': self._jitter_augmentation,
        }
    
    def augment(
        self,
        trajectory: np.ndarray,
        num_augmentations: int = 1
    ) -> List[np.ndarray]:
        augmented_list = []
        
        for _ in range(num_augmentations):
            if np.random.random() < self.config.apply_probability:
                num_to_apply = np.random.randint(1, min(3, len(self.config.augmentations)) + 1)
                selected_augs = random.sample(self.config.augmentations, num_to_apply)
                
                augmented = trajectory.copy()
                for aug_name in selected_augs:
                    if aug_name in self._aug_functions:
                        augmented = self._aug_functions[aug_name](augmented)
                
                augmented_list.append(augmented)
            else:
                augmented_list.append(trajectory.copy())
        
        return augmented_list
    
    def augment_trajectory(
        self,
        trajectory: HandwritingTrajectory,
        num_augmentations: int = 1
    ) -> List[HandwritingTrajectory]:
        preprocessor = DataPreprocessor()
        processed = preprocessor.process_trajectory(trajectory)
        
        augmented_processed = self.augment(processed, num_augmentations)
        
        augmented_trajectories = []
        for aug_proc in augmented_processed:
            aug_traj = self._array_to_trajectory(aug_proc, trajectory)
            augmented_trajectories.append(aug_traj)
        
        return augmented_trajectories
    
    def _array_to_trajectory(
        self,
        arr: np.ndarray,
        original: HandwritingTrajectory
    ) -> HandwritingTrajectory:
        points = []
        for i in range(len(arr)):
            point = TrajectoryPoint(
                x=float(arr[i, 0]),
                y=float(arr[i, 1]),
                pressure=float(arr[i, 2]) if arr.shape[1] > 2 else 1.0,
                timestamp=float(arr[i, 3]) if arr.shape[1] > 3 else 0.0,
                velocity=float(arr[i, 4]) if arr.shape[1] > 4 else 0.0,
                acceleration=float(arr[i, 5]) if arr.shape[1] > 5 else 0.0,
                direction=float(arr[i, 6]) if arr.shape[1] > 6 else 0.0,
            )
            points.append(point)
        
        return HandwritingTrajectory(
            points=points,
            stroke_indices=original.stroke_indices,
            user_id=original.user_id,
            character=original.character
        )
    
    def _scale_augmentation(
        self,
        trajectory: np.ndarray,
        scale_range: Tuple[float, float] = (0.7, 1.3)
    ) -> np.ndarray:
        scale_factor = np.random.uniform(scale_range[0], scale_range[1])
        
        augmented = trajectory.copy()
        augmented[:, 0] *= scale_factor
        augmented[:, 1] *= scale_factor
        
        if augmented.shape[1] >= 5:
            augmented[:, 4] *= scale_factor
        
        return augmented
    
    def _rotate_augmentation(
        self,
        trajectory: np.ndarray,
        angle_range: Tuple[float, float] = (-15, 15)
    ) -> np.ndarray:
        angle_deg = np.random.uniform(angle_range[0], angle_range[1])
        angle_rad = np.radians(angle_deg)
        
        cos_angle = np.cos(angle_rad)
        sin_angle = np.sin(angle_rad)
        
        cx = np.mean(trajectory[:, 0])
        cy = np.mean(trajectory[:, 1])
        
        x_centered = trajectory[:, 0] - cx
        y_centered = trajectory[:, 1] - cy
        
        augmented = trajectory.copy()
        augmented[:, 0] = cx + x_centered * cos_angle - y_centered * sin_angle
        augmented[:, 1] = cy + x_centered * sin_angle + y_centered * cos_angle
        
        if augmented.shape[1] >= 7:
            augmented[:, 6] += angle_rad
        
        return augmented
    
    def _translate_augmentation(
        self,
        trajectory: np.ndarray,
        translate_range: Tuple[float, float] = (-0.2, 0.2)
    ) -> np.ndarray:
        x_range = np.max(trajectory[:, 0]) - np.min(trajectory[:, 0])
        y_range = np.max(trajectory[:, 1]) - np.min(trajectory[:, 1])
        
        tx = np.random.uniform(translate_range[0], translate_range[1]) * max(x_range, 0.1)
        ty = np.random.uniform(translate_range[0], translate_range[1]) * max(y_range, 0.1)
        
        augmented = trajectory.copy()
        augmented[:, 0] += tx
        augmented[:, 1] += ty
        
        return augmented
    
    def _add_noise_augmentation(
        self,
        trajectory: np.ndarray,
        noise_std: float = 0.05
    ) -> np.ndarray:
        augmented = trajectory.copy()
        
        x_std = np.std(trajectory[:, 0])
        y_std = np.std(trajectory[:, 1])
        
        noise_x = np.random.normal(0, noise_std * max(x_std, 0.1), len(trajectory))
        noise_y = np.random.normal(0, noise_std * max(y_std, 0.1), len(trajectory))
        
        augmented[:, 0] += noise_x
        augmented[:, 1] += noise_y
        
        if augmented.shape[1] >= 3:
            p_std = np.std(trajectory[:, 2])
            augmented[:, 2] += np.random.normal(0, noise_std * max(p_std, 0.01), len(trajectory))
        
        return augmented
    
    def _time_warp_augmentation(
        self,
        trajectory: np.ndarray,
        warp_factor: Tuple[float, float] = (0.8, 1.2)
    ) -> np.ndarray:
        n_points = len(trajectory)
        if n_points < 3:
            return trajectory
        
        factor = np.random.uniform(warp_factor[0], warp_factor[1])
        
        original_indices = np.arange(n_points)
        new_indices = np.linspace(0, n_points - 1, int(n_points * factor))
        
        augmented = np.zeros((len(new_indices), trajectory.shape[1]), dtype=trajectory.dtype)
        
        for i in range(trajectory.shape[1]):
            augmented[:, i] = np.interp(new_indices, original_indices, trajectory[:, i])
        
        if len(augmented) > n_points:
            indices = np.linspace(0, len(augmented) - 1, n_points).astype(int)
            augmented = augmented[indices]
        
        return augmented
    
    def _dropout_augmentation(
        self,
        trajectory: np.ndarray,
        dropout_rate: float = 0.1
    ) -> np.ndarray:
        n_points = len(trajectory)
        if n_points < 10:
            return trajectory
        
        keep_mask = np.random.random(n_points) > dropout_rate
        
        if np.sum(keep_mask) < 5:
            keep_mask[:5] = True
        
        kept_indices = np.where(keep_mask)[0]
        
        augmented = np.copy(trajectory)
        
        for i in range(n_points):
            if not keep_mask[i]:
                nearest_idx = kept_indices[np.argmin(np.abs(kept_indices - i))]
                augmented[i] = trajectory[nearest_idx]
        
        return augmented
    
    def _velocity_change_augmentation(
        self,
        trajectory: np.ndarray,
        velocity_range: Tuple[float, float] = (0.5, 2.0)
    ) -> np.ndarray:
        if trajectory.shape[1] < 5:
            return trajectory
        
        augmented = trajectory.copy()
        velocity_factor = np.random.uniform(velocity_range[0], velocity_range[1])
        
        augmented[:, 4] *= velocity_factor
        
        if augmented.shape[1] >= 6:
            augmented[:, 5] *= velocity_factor
        
        return augmented
    
    def _stretch_augmentation(
        self,
        trajectory: np.ndarray,
        stretch_range: Tuple[float, float] = (1.0, 1.3)
    ) -> np.ndarray:
        axis = np.random.choice([0, 1])
        factor = np.random.uniform(stretch_range[0], stretch_range[1])
        
        augmented = trajectory.copy()
        center = np.mean(trajectory[:, axis])
        
        augmented[:, axis] = center + (trajectory[:, axis] - center) * factor
        
        return augmented
    
    def _compress_augmentation(
        self,
        trajectory: np.ndarray,
        compress_range: Tuple[float, float] = (0.7, 1.0)
    ) -> np.ndarray:
        return self._stretch_augmentation(trajectory, compress_range)
    
    def _jitter_augmentation(
        self,
        trajectory: np.ndarray,
        jitter_strength: float = 0.02
    ) -> np.ndarray:
        augmented = trajectory.copy()
        
        for i in range(trajectory.shape[1]):
            col_range = np.max(trajectory[:, i]) - np.min(trajectory[:, i])
            if col_range > 0:
                jitter = np.random.normal(0, jitter_strength * col_range, len(trajectory))
                augmented[:, i] += jitter
        
        return augmented
    
    def batch_augment(
        self,
        trajectories: List[np.ndarray],
        num_augmentations: int = 1
    ) -> List[np.ndarray]:
        all_augmented = []
        
        for traj in trajectories:
            augmented = self.augment(traj, num_augmentations)
            all_augmented.extend(augmented)
        
        return all_augmented
    
    def create_augmentation_pipeline(
        self,
        augmentation_list: List[str]
    ) -> Callable:
        def pipeline(trajectory: np.ndarray) -> np.ndarray:
            augmented = trajectory.copy()
            for aug_name in augmentation_list:
                if aug_name in self._aug_functions:
                    augmented = self._aug_functions[aug_name](augmented)
            return augmented
        
        return pipeline
