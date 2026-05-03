import torch
import torch.nn as nn
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass
import time
from collections import deque
import threading
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import get_logger
from feature_extraction.trajectory_extractor import TrajectoryExtractor, HandwritingTrajectory
from feature_extraction.preprocessor import Preprocessor


logger = get_logger(__name__)


@dataclass
class RealTimeConfig:
    fps: int = 30
    frame_width: int = 640
    frame_height: int = 480
    buffer_size: int = 100
    min_trajectory_length: int = 10
    max_trajectory_length: int = 500
    display_overlay: bool = True
    draw_trajectory: bool = True
    draw_bounding_box: bool = True
    color_trajectory: Tuple[int, int, int] = (0, 255, 0)
    color_bounding_box: Tuple[int, int, int] = (255, 0, 0)
    line_thickness: int = 2
    use_gpu: bool = True
    inference_batch_size: int = 1
    preprocess_input: bool = True


class FrameBuffer:
    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self._buffer: deque = deque(maxlen=max_size)
        self._lock = threading.Lock()
    
    def add(self, frame: np.ndarray, timestamp: Optional[float] = None):
        with self._lock:
            self._buffer.append({
                'frame': frame.copy(),
                'timestamp': timestamp or time.time()
            })
    
    def get_latest(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self._buffer:
                return self._buffer[-1]
            return None
    
    def get_all(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._buffer)
    
    def clear(self):
        with self._lock:
            self._buffer.clear()
    
    def __len__(self) -> int:
        return len(self._buffer)


class TrajectoryBuffer:
    def __init__(self, max_points: int = 500):
        self.max_points = max_points
        self._points: deque = deque(maxlen=max_points)
        self._lock = threading.Lock()
        self._is_recording = False
    
    def start_recording(self):
        with self._lock:
            self._is_recording = True
            self._points.clear()
        logger.info("Started trajectory recording")
    
    def stop_recording(self) -> List[Dict[str, Any]]:
        with self._lock:
            self._is_recording = False
            points = list(self._points)
            self._points.clear()
        logger.info(f"Stopped trajectory recording, collected {len(points)} points")
        return points
    
    def add_point(
        self,
        x: float,
        y: float,
        timestamp: Optional[float] = None,
        pressure: float = 1.0
    ) -> bool:
        with self._lock:
            if not self._is_recording:
                return False
            
            self._points.append({
                'x': x,
                'y': y,
                'timestamp': timestamp or time.time(),
                'pressure': pressure
            })
            return True
    
    def get_points(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._points)
    
    def is_recording(self) -> bool:
        with self._lock:
            return self._is_recording
    
    def __len__(self) -> int:
        return len(self._points)


class RealTimeProcessor:
    def __init__(
        self,
        config: Optional[RealTimeConfig] = None,
        verifier: Optional[Any] = None,
        style_transfer: Optional[Any] = None
    ):
        self.config = config or RealTimeConfig()
        
        self.device = torch.device(
            'cuda' if self.config.use_gpu and torch.cuda.is_available() else 'cpu'
        )
        logger.info(f"Using device: {self.device}")
        
        self.verifier = verifier
        self.style_transfer = style_transfer
        
        self.trajectory_extractor = TrajectoryExtractor()
        self.preprocessor = Preprocessor()
        
        self.frame_buffer = FrameBuffer(max_size=self.config.buffer_size)
        self.trajectory_buffer = TrajectoryBuffer(max_points=self.config.max_trajectory_length)
        
        self._is_running = False
        self._capture_thread: Optional[threading.Thread] = None
        self._processing_thread: Optional[threading.Thread] = None
        
        self._callbacks: Dict[str, List[Callable]] = {
            'on_frame': [],
            'on_trajectory': [],
            'on_verification': [],
            'on_style_transfer': []
        }
        
        self._performance_stats = {
            'fps': 0.0,
            'inference_time': 0.0,
            'preprocess_time': 0.0,
            'frame_count': 0
        }
        
        self._last_frame_time = time.time()
    
    def add_callback(self, event_type: str, callback: Callable):
        if event_type in self._callbacks:
            self._callbacks[event_type].append(callback)
        else:
            logger.warning(f"Unknown event type: {event_type}")
    
    def remove_callback(self, event_type: str, callback: Callable):
        if event_type in self._callbacks and callback in self._callbacks[event_type]:
            self._callbacks[event_type].remove(callback)
    
    def _notify_callbacks(self, event_type: str, **kwargs):
        if event_type in self._callbacks:
            for callback in self._callbacks[event_type]:
                try:
                    callback(**kwargs)
                except Exception as e:
                    logger.error(f"Error in callback for {event_type}: {e}")
    
    def start(self, camera_index: int = 0):
        if self._is_running:
            logger.warning("Processor is already running")
            return
        
        self._is_running = True
        
        self._cap = cv2.VideoCapture(camera_index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
        self._cap.set(cv2.CAP_PROP_FPS, self.config.fps)
        
        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._processing_thread = threading.Thread(target=self._processing_loop, daemon=True)
        
        self._capture_thread.start()
        self._processing_thread.start()
        
        logger.info(f"Real-time processor started with camera index {camera_index}")
    
    def stop(self):
        self._is_running = False
        
        if self._capture_thread is not None:
            self._capture_thread.join(timeout=2.0)
        if self._processing_thread is not None:
            self._processing_thread.join(timeout=2.0)
        
        if hasattr(self, '_cap'):
            self._cap.release()
        
        cv2.destroyAllWindows()
        
        logger.info("Real-time processor stopped")
    
    def _capture_loop(self):
        while self._is_running:
            ret, frame = self._cap.read()
            
            if not ret:
                logger.warning("Failed to capture frame")
                time.sleep(0.01)
                continue
            
            self.frame_buffer.add(frame)
            self._notify_callbacks('on_frame', frame=frame)
            
            current_time = time.time()
            elapsed = current_time - self._last_frame_time
            if elapsed > 0:
                self._performance_stats['fps'] = 0.9 * self._performance_stats['fps'] + 0.1 * (1.0 / elapsed)
            self._last_frame_time = current_time
            self._performance_stats['frame_count'] += 1
            
            delay = 1.0 / self.config.fps
            time.sleep(max(0, delay - elapsed))
    
    def _processing_loop(self):
        while self._is_running:
            latest_frame_data = self.frame_buffer.get_latest()
            
            if latest_frame_data is None:
                time.sleep(0.001)
                continue
            
            frame = latest_frame_data['frame']
            timestamp = latest_frame_data['timestamp']
            
            start_preprocess = time.time()
            processed_frame = self._preprocess_frame(frame)
            self._performance_stats['preprocess_time'] = (
                0.9 * self._performance_stats['preprocess_time'] +
                0.1 * (time.time() - start_preprocess)
            )
            
            start_inference = time.time()
            trajectory_point = self.trajectory_extractor.track_trajectory(processed_frame, timestamp)
            self._performance_stats['inference_time'] = (
                0.9 * self._performance_stats['inference_time'] +
                0.1 * (time.time() - start_inference)
            )
            
            if trajectory_point is not None:
                if self.trajectory_buffer.is_recording():
                    self.trajectory_buffer.add_point(
                        x=trajectory_point.x,
                        y=trajectory_point.y,
                        timestamp=trajectory_point.timestamp,
                        pressure=trajectory_point.pressure
                    )
                self._notify_callbacks('on_trajectory', point=trajectory_point)
            
            time.sleep(0.001)
    
    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        
        return gray
    
    def start_trajectory_recording(self):
        self.trajectory_buffer.start_recording()
    
    def stop_trajectory_recording(self) -> Optional[HandwritingTrajectory]:
        points = self.trajectory_buffer.stop_recording()
        
        if len(points) < self.config.min_trajectory_length:
            logger.warning(f"Trajectory too short: {len(points)} points, minimum required: {self.config.min_trajectory_length}")
            return None
        
        from feature_extraction.trajectory_extractor import TrajectoryPoint
        
        trajectory_points = []
        for p in points:
            tp = TrajectoryPoint(
                x=p['x'],
                y=p['y'],
                timestamp=p['timestamp'],
                pressure=p['pressure']
            )
            trajectory_points.append(tp)
        
        trajectory = HandwritingTrajectory(trajectory_points)
        
        logger.info(f"Created trajectory with {len(trajectory)} points")
        
        return trajectory
    
    def verify_trajectory(
        self,
        user_id: str,
        trajectory: Optional[HandwritingTrajectory] = None,
        image: Optional[np.ndarray] = None
    ) -> Optional[Any]:
        if self.verifier is None:
            logger.error("No verifier configured")
            return None
        
        if trajectory is None and image is None:
            logger.error("Must provide either trajectory or image")
            return None
        
        image_tensor = None
        trajectory_tensor = None
        
        if image is not None:
            if len(image.shape) == 2:
                image = image[np.newaxis, np.newaxis, ...]
            elif len(image.shape) == 3:
                image = image[np.newaxis, ...]
            image_tensor = torch.from_numpy(image).float().to(self.device)
            if image_tensor.size(1) == 3:
                image_tensor = image_tensor.mean(dim=1, keepdim=True)
        
        if trajectory is not None:
            trajectory_features = trajectory.to_features()
            if isinstance(trajectory_features, np.ndarray):
                trajectory_tensor = torch.from_numpy(trajectory_features).float().to(self.device)
            else:
                trajectory_tensor = trajectory_features.to(self.device)
            if trajectory_tensor.dim() == 2:
                trajectory_tensor = trajectory_tensor.unsqueeze(0)
        
        result = self.verifier.verify(
            user_id=user_id,
            image_input=image_tensor,
            trajectory_input=trajectory_tensor,
            return_details=True
        )
        
        self._notify_callbacks('on_verification', result=result, user_id=user_id)
        
        return result
    
    def apply_style_transfer(
        self,
        content_image: np.ndarray,
        style_id: Optional[str] = None,
        style_image: Optional[np.ndarray] = None,
        alpha: Optional[float] = None
    ) -> Optional[np.ndarray]:
        if self.style_transfer is None:
            logger.error("No style transfer configured")
            return None
        
        if len(content_image.shape) == 2:
            content_image = content_image[np.newaxis, np.newaxis, ...]
        elif len(content_image.shape) == 3:
            if content_image.shape[2] == 3:
                content_image = cv2.cvtColor(content_image, cv2.COLOR_BGR2GRAY)
            content_image = content_image[np.newaxis, np.newaxis, ...]
        
        content_tensor = torch.from_numpy(content_image).float().to(self.device)
        
        style_tensor = None
        if style_image is not None:
            if len(style_image.shape) == 2:
                style_image = style_image[np.newaxis, np.newaxis, ...]
            elif len(style_image.shape) == 3:
                if style_image.shape[2] == 3:
                    style_image = cv2.cvtColor(style_image, cv2.COLOR_BGR2GRAY)
                style_image = style_image[np.newaxis, np.newaxis, ...]
            style_tensor = torch.from_numpy(style_image).float().to(self.device)
        
        stylized_tensor = self.style_transfer.transfer_style(
            content_image=content_tensor,
            style_id=style_id,
            style_image=style_tensor,
            alpha=alpha
        )
        
        stylized_np = stylized_tensor.squeeze().cpu().numpy()
        
        if stylized_np.ndim == 3:
            stylized_np = stylized_np[0]
        
        stylized_np = (stylized_np * 255).astype(np.uint8)
        
        self._notify_callbacks('on_style_transfer', result=stylized_np)
        
        return stylized_np
    
    def get_frame_with_overlay(
        self,
        frame: Optional[np.ndarray] = None,
        trajectory: Optional[HandwritingTrajectory] = None,
        verification_result: Optional[Any] = None
    ) -> np.ndarray:
        if frame is None:
            latest = self.frame_buffer.get_latest()
            if latest is None:
                return np.zeros((self.config.frame_height, self.config.frame_width, 3), dtype=np.uint8)
            frame = latest['frame'].copy()
        
        output = frame.copy()
        
        if self.config.draw_trajectory and trajectory is not None:
            points = [(int(p.x), int(p.y)) for p in trajectory]
            if len(points) >= 2:
                for i in range(1, len(points)):
                    cv2.line(
                        output,
                        points[i-1],
                        points[i],
                        self.config.color_trajectory,
                        self.config.line_thickness
                    )
        
        if self.config.draw_bounding_box and trajectory is not None and len(trajectory) > 0:
            points = [(int(p.x), int(p.y)) for p in trajectory]
            x_coords = [p[0] for p in points]
            y_coords = [p[1] for p in points]
            
            x1, x2 = min(x_coords), max(x_coords)
            y1, y2 = min(y_coords), max(y_coords)
            
            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                self.config.color_bounding_box,
                self.config.line_thickness
            )
        
        if verification_result is not None:
            status_text = "VERIFIED" if verification_result.is_verified else "NOT VERIFIED"
            status_color = (0, 255, 0) if verification_result.is_verified else (0, 0, 255)
            
            cv2.putText(
                output,
                f"Status: {status_text}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                status_color,
                2
            )
            
            cv2.putText(
                output,
                f"Similarity: {verification_result.similarity_score:.4f}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
            
            cv2.putText(
                output,
                f"Threshold: {verification_result.threshold:.4f}",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
        
        fps_text = f"FPS: {self._performance_stats['fps']:.1f}"
        cv2.putText(
            output,
            fps_text,
            (output.shape[1] - 150, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )
        
        return output
    
    def get_performance_stats(self) -> Dict[str, float]:
        return {
            'fps': self._performance_stats['fps'],
            'inference_time_ms': self._performance_stats['inference_time'] * 1000,
            'preprocess_time_ms': self._performance_stats['preprocess_time'] * 1000,
            'total_frames': self._performance_stats['frame_count']
        }
    
    def capture_single_frame(self, camera_index: int = 0) -> Optional[np.ndarray]:
        cap = cv2.VideoCapture(camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
        
        ret, frame = cap.read()
        cap.release()
        
        if ret:
            return frame
        else:
            logger.error("Failed to capture single frame")
            return None
    
    def process_image(
        self,
        image: np.ndarray,
        extract_trajectory: bool = True,
        verify: bool = False,
        user_id: Optional[str] = None,
        apply_style: bool = False,
        style_id: Optional[str] = None
    ) -> Dict[str, Any]:
        results = {}
        
        if extract_trajectory:
            trajectory = self.trajectory_extractor.extract_from_image(image)
            results['trajectory'] = trajectory
        
        if verify and user_id is not None and self.verifier is not None:
            image_processed = image.copy()
            if len(image_processed.shape) == 2:
                image_processed = image_processed[np.newaxis, np.newaxis, ...]
            elif len(image_processed.shape) == 3:
                if image_processed.shape[2] == 3:
                    image_processed = cv2.cvtColor(image_processed, cv2.COLOR_BGR2GRAY)
                image_processed = image_processed[np.newaxis, np.newaxis, ...]
            
            image_tensor = torch.from_numpy(image_processed).float().to(self.device)
            
            trajectory_tensor = None
            if 'trajectory' in results and results['trajectory'] is not None:
                trajectory_features = results['trajectory'].to_features()
                if isinstance(trajectory_features, np.ndarray):
                    trajectory_tensor = torch.from_numpy(trajectory_features).float().to(self.device)
                else:
                    trajectory_tensor = trajectory_features.to(self.device)
                if trajectory_tensor.dim() == 2:
                    trajectory_tensor = trajectory_tensor.unsqueeze(0)
            
            verification_result = self.verifier.verify(
                user_id=user_id,
                image_input=image_tensor,
                trajectory_input=trajectory_tensor,
                return_details=True
            )
            results['verification'] = verification_result
        
        if apply_style and self.style_transfer is not None:
            stylized = self.apply_style_transfer(
                content_image=image,
                style_id=style_id
            )
            results['stylized_image'] = stylized
        
        return results
