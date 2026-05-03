import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional, Any, Union
from dataclasses import dataclass
import torch


@dataclass
class TrajectoryPoint:
    x: float
    y: float
    pressure: float = 1.0
    timestamp: float = 0.0
    velocity: float = 0.0
    acceleration: float = 0.0
    direction: float = 0.0


@dataclass
class HandwritingTrajectory:
    points: List[TrajectoryPoint]
    stroke_indices: List[int]
    user_id: Optional[int] = None
    character: Optional[str] = None
    
    def __len__(self) -> int:
        return len(self.points)
    
    def to_array(self, include_features: bool = True) -> np.ndarray:
        if include_features:
            features = []
            for p in self.points:
                features.append([
                    p.x, p.y, p.pressure, p.timestamp,
                    p.velocity, p.acceleration, p.direction
                ])
            return np.array(features)
        else:
            return np.array([[p.x, p.y] for p in self.points])
    
    def to_tensor(self, include_features: bool = True) -> torch.Tensor:
        return torch.tensor(self.to_array(include_features), dtype=torch.float32)
    
    def get_stroke(self, stroke_index: int) -> 'HandwritingTrajectory':
        if stroke_index < 0 or stroke_index >= len(self.stroke_indices) - 1:
            raise ValueError(f"Invalid stroke index: {stroke_index}")
        
        start = self.stroke_indices[stroke_index]
        end = self.stroke_indices[stroke_index + 1]
        stroke_points = self.points[start:end]
        
        return HandwritingTrajectory(
            points=stroke_points,
            stroke_indices=[0, len(stroke_points)],
            user_id=self.user_id,
            character=self.character
        )
    
    def num_strokes(self) -> int:
        return len(self.stroke_indices) - 1


class TrajectoryExtractor:
    def __init__(
        self,
        min_contour_area: int = 10,
        max_contour_area: int = 10000,
        blur_kernel: int = 3,
        threshold_value: int = 127,
        adaptive_threshold: bool = True,
        track_motion: bool = True
    ):
        self.min_contour_area = min_contour_area
        self.max_contour_area = max_contour_area
        self.blur_kernel = blur_kernel
        self.threshold_value = threshold_value
        self.adaptive_threshold = adaptive_threshold
        self.track_motion = track_motion
        
        self.prev_frame = None
        self.trajectory_buffer: List[TrajectoryPoint] = []
        self.stroke_indices: List[int] = [0]
        self.prev_center: Optional[Tuple[int, int]] = None
        self.prev_time: float = 0.0
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        if self.blur_kernel > 1:
            gray = cv2.GaussianBlur(gray, (self.blur_kernel, self.blur_kernel), 0)
        
        if self.adaptive_threshold:
            binary = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 11, 2
            )
        else:
            _, binary = cv2.threshold(
                gray, self.threshold_value, 255, cv2.THRESH_BINARY_INV
            )
        
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        return binary
    
    def detect_contours(self, binary: np.ndarray) -> List[Tuple[np.ndarray, Dict[str, Any]]]:
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        filtered_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.min_contour_area < area < self.max_contour_area:
                M = cv2.moments(contour)
                if M['m00'] > 0:
                    cx = int(M['m10'] / M['m00'])
                    cy = int(M['m01'] / M['m00'])
                    
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = w / h if h > 0 else 0
                    
                    filtered_contours.append((contour, {
                        'area': area,
                        'center': (cx, cy),
                        'bbox': (x, y, w, h),
                        'aspect_ratio': aspect_ratio
                    }))
        
        return filtered_contours
    
    def track_trajectory(
        self,
        frame: np.ndarray,
        current_time: Optional[float] = None
    ) -> Optional[TrajectoryPoint]:
        binary = self.preprocess_frame(frame)
        contours = self.detect_contours(binary)
        
        if not contours:
            if self.prev_center is not None:
                self.stroke_indices.append(len(self.trajectory_buffer))
                self.prev_center = None
            return None
        
        contours.sort(key=lambda x: x[1]['area'], reverse=True)
        main_contour, main_info = contours[0]
        
        center = main_info['center']
        area = main_info['area']
        
        if current_time is None:
            import time
            current_time = time.time()
        
        velocity = 0.0
        acceleration = 0.0
        direction = 0.0
        
        if self.prev_center is not None and self.track_motion:
            dx = center[0] - self.prev_center[0]
            dy = center[1] - self.prev_center[1]
            dt = current_time - self.prev_time
            
            if dt > 0:
                velocity = np.sqrt(dx**2 + dy**2) / dt
                direction = np.arctan2(dy, dx)
                
                if len(self.trajectory_buffer) >= 2:
                    prev_velocity = self.trajectory_buffer[-1].velocity
                    acceleration = (velocity - prev_velocity) / dt if dt > 0 else 0.0
        
        pressure = min(1.0, area / (self.max_contour_area / 2))
        
        point = TrajectoryPoint(
            x=float(center[0]),
            y=float(center[1]),
            pressure=pressure,
            timestamp=current_time,
            velocity=velocity,
            acceleration=acceleration,
            direction=direction
        )
        
        self.trajectory_buffer.append(point)
        self.prev_center = center
        self.prev_time = current_time
        
        return point
    
    def end_stroke(self):
        if self.trajectory_buffer:
            self.stroke_indices.append(len(self.trajectory_buffer))
            self.prev_center = None
    
    def get_current_trajectory(self) -> HandwritingTrajectory:
        return HandwritingTrajectory(
            points=self.trajectory_buffer.copy(),
            stroke_indices=self.stroke_indices.copy()
        )
    
    def reset(self):
        self.prev_frame = None
        self.trajectory_buffer = []
        self.stroke_indices = [0]
        self.prev_center = None
        self.prev_time = 0.0
    
    def extract_from_image(self, image: np.ndarray) -> HandwritingTrajectory:
        binary = self.preprocess_frame(image)
        contours = self.detect_contours(binary)
        
        if not contours:
            return HandwritingTrajectory(points=[], stroke_indices=[0])
        
        all_points = []
        stroke_indices = [0]
        
        for contour, info in contours:
            epsilon = 0.01 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            for point in approx:
                all_points.append(TrajectoryPoint(
                    x=float(point[0][0]),
                    y=float(point[0][1]),
                    pressure=info['area'] / (self.max_contour_area / 2)
                ))
            
            stroke_indices.append(len(all_points))
        
        for i in range(1, len(all_points)):
            dx = all_points[i].x - all_points[i-1].x
            dy = all_points[i].y - all_points[i-1].y
            all_points[i].direction = np.arctan2(dy, dx)
            all_points[i].velocity = np.sqrt(dx**2 + dy**2)
            
            if i > 1:
                all_points[i].acceleration = all_points[i].velocity - all_points[i-1].velocity
        
        return HandwritingTrajectory(
            points=all_points,
            stroke_indices=stroke_indices if len(stroke_indices) > 1 else [0, len(all_points)]
        )
    
    def extract_from_video(
        self,
        video_source: Union[str, int],
        display: bool = False
    ) -> HandwritingTrajectory:
        cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video source: {video_source}")
        
        self.reset()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                self.track_trajectory(frame)
                
                if display:
                    vis_frame = self.visualize_trajectory(frame)
                    cv2.imshow('Trajectory Tracking', vis_frame)
                    
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
        
        finally:
            cap.release()
            if display:
                cv2.destroyAllWindows()
        
        self.end_stroke()
        return self.get_current_trajectory()
    
    def visualize_trajectory(
        self,
        frame: np.ndarray,
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2
    ) -> np.ndarray:
        vis_frame = frame.copy()
        
        if len(self.trajectory_buffer) >= 2:
            points = np.array([[p.x, p.y] for p in self.trajectory_buffer], np.int32)
            
            start_idx = 0
            for end_idx in self.stroke_indices[1:]:
                if end_idx > start_idx:
                    cv2.polylines(
                        vis_frame, [points[start_idx:end_idx]],
                        False, color, thickness
                    )
                start_idx = end_idx
        
        for i, point in enumerate(self.trajectory_buffer):
            cv2.circle(
                vis_frame, (int(point.x), int(point.y)),
                max(2, int(point.pressure * 10)),
                (0, 0, 255), -1
            )
        
        return vis_frame
