"""
基于联邦学习的边缘端个性化手写笔迹识别系统
主程序入口 - 稳定运行版本
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
import argparse
import sys
import os
import time
import threading
from collections import deque
from dataclasses import dataclass
import copy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from config import Config
    from utils.logger import get_logger, setup_logger
    HAS_UTILS = True
except ImportError as e:
    print(f"Warning: Could not import some modules: {e}")
    HAS_UTILS = False
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    Config = None

if HAS_UTILS:
    logger = get_logger(__name__)
else:
    logger = logging.getLogger(__name__)


@dataclass
class SystemConfig:
    input_size: Tuple[int, int] = (128, 128)
    num_classes: int = 10
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 10
    verification_threshold: float = 0.85
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'


class SimpleDepthwiseConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU6(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pointwise(x)
        x = self.bn2(x)
        x = self.relu(x)
        return x


class SimpleSEBlock(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 4):
        super().__init__()
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        reduced = max(1, in_channels // reduction)
        self.fc1 = nn.Conv2d(in_channels, reduced, 1, bias=True)
        self.fc2 = nn.Conv2d(reduced, in_channels, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.global_pool(x)
        y = self.fc1(y)
        y = self.relu(y)
        y = self.fc2(y)
        y = self.sigmoid(y)
        return x * y.expand_as(x)


class HandwritingCNN(nn.Module):
    def __init__(self, config: Optional[SystemConfig] = None):
        super().__init__()
        self.config = config or SystemConfig()
        
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            
            SimpleDepthwiseConv(32, 64, stride=1),
            SimpleDepthwiseConv(64, 128, stride=2),
            SimpleSEBlock(128),
            
            SimpleDepthwiseConv(128, 256, stride=2),
            SimpleSEBlock(256),
            
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(self.config.dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(128, self.config.num_classes)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.features(x)
        logits = self.classifier(features)
        return {
            'logits': logits,
            'features': features
        }
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class HandwritingLSTM(nn.Module):
    def __init__(self, config: Optional[SystemConfig] = None):
        super().__init__()
        self.config = config or SystemConfig()
        
        self.lstm = nn.LSTM(
            input_size=7,
            hidden_size=self.config.hidden_size,
            num_layers=self.config.num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=self.config.dropout if self.config.num_layers > 1 else 0
        )
        
        self.attention = nn.Sequential(
            nn.Linear(self.config.hidden_size, self.config.hidden_size // 2),
            nn.Tanh(),
            nn.Linear(self.config.hidden_size // 2, 1)
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(128, self.config.num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        lstm_out, (hidden, _) = self.lstm(x)
        
        attn_weights = F.softmax(self.attention(lstm_out), dim=1)
        weighted = (lstm_out * attn_weights).sum(dim=1)
        
        logits = self.classifier(weighted)
        return {
            'logits': logits,
            'features': weighted
        }


class HandwritingHybrid(nn.Module):
    def __init__(self, config: Optional[SystemConfig] = None):
        super().__init__()
        self.config = config or SystemConfig()
        
        self.cnn = HandwritingCNN(config)
        self.lstm = HandwritingLSTM(config)
        
        self.fusion = nn.Sequential(
            nn.Linear(256 + self.config.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(256, self.config.num_classes)
        )
    
    def forward(
        self,
        image_input: Optional[torch.Tensor] = None,
        trajectory_input: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        cnn_features = None
        lstm_features = None
        
        if image_input is not None:
            cnn_out = self.cnn(image_input)
            cnn_features = cnn_out['features']
        
        if trajectory_input is not None:
            lstm_out = self.lstm(trajectory_input)
            lstm_features = lstm_out['features']
        
        if cnn_features is not None and lstm_features is not None:
            combined = torch.cat([cnn_features, lstm_features], dim=1)
            logits = self.fusion(combined)
        elif cnn_features is not None:
            logits = self.cnn.classifier(cnn_features)
        elif lstm_features is not None:
            logits = self.lstm.classifier(lstm_features)
        else:
            raise ValueError("Must provide at least one input (image or trajectory)")
        
        return {
            'logits': logits,
            'cnn_features': cnn_features,
            'lstm_features': lstm_features
        }


class TrajectoryPoint:
    def __init__(self, x: float, y: float, timestamp: float, pressure: float = 1.0):
        self.x = x
        self.y = y
        self.timestamp = timestamp
        self.pressure = pressure
        self.dx = 0.0
        self.dy = 0.0
        self.velocity = 0.0
        self.acceleration = 0.0
        self.direction = 0.0


class HandwritingTrajectory:
    def __init__(self, points: Optional[List[TrajectoryPoint]] = None):
        self.points = points or []
        self._compute_features()
    
    def _compute_features(self):
        if len(self.points) < 2:
            return
        
        for i in range(1, len(self.points)):
            prev = self.points[i-1]
            curr = self.points[i]
            
            dt = curr.timestamp - prev.timestamp
            if dt > 0:
                curr.dx = curr.x - prev.x
                curr.dy = curr.y - prev.y
                curr.velocity = np.sqrt(curr.dx**2 + curr.dy**2) / dt
                curr.direction = np.arctan2(curr.dy, curr.dx)
                
                if i > 1:
                    prev_vel = self.points[i-1].velocity
                    curr.acceleration = (curr.velocity - prev_vel) / dt
    
    def __len__(self) -> int:
        return len(self.points)
    
    def __getitem__(self, idx: int) -> TrajectoryPoint:
        return self.points[idx]
    
    def to_features(self, max_length: int = 100) -> torch.Tensor:
        if not self.points:
            return torch.zeros(max_length, 7, dtype=torch.float32)
        
        features = []
        for p in self.points:
            features.append([
                p.x, p.y, p.dx, p.dy, p.velocity, p.direction, p.pressure
            ])
        
        features = np.array(features, dtype=np.float32)
        
        if len(features) > max_length:
            features = features[:max_length]
        elif len(features) < max_length:
            padding = np.zeros((max_length - len(features), 7), dtype=np.float32)
            features = np.concatenate([features, padding], axis=0)
        
        return torch.from_numpy(features)


class OpenCVTrajectoryExtractor:
    def __init__(self, config: Optional[SystemConfig] = None):
        self.config = config or SystemConfig()
        self._prev_point: Optional[Tuple[int, int]] = None
        self._prev_time: Optional[float] = None
        self._trajectory_points: List[TrajectoryPoint] = []
        
        self._lower_color = np.array([0, 0, 100])
        self._upper_color = np.array([180, 255, 255])
        self._min_contour_area = 100
        
        self._is_tracking = False
    
    def start_tracking(self):
        self._is_tracking = True
        self._trajectory_points = []
        self._prev_point = None
        self._prev_time = None
        logger.info("Started trajectory tracking")
    
    def stop_tracking(self) -> HandwritingTrajectory:
        self._is_tracking = False
        trajectory = HandwritingTrajectory(self._trajectory_points.copy())
        logger.info(f"Stopped tracking, collected {len(trajectory)} points")
        return trajectory
    
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Optional[TrajectoryPoint]]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self._lower_color, self._upper_color)
        
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        current_point = None
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > self._min_contour_area:
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    
                    current_point = (cx, cy)
                    
                    cv2.circle(frame, (cx, cy), 10, (0, 255, 0), -1)
                    cv2.drawContours(frame, [contour], -1, (0, 255, 0), 2)
        
        trajectory_point = None
        current_time = time.time()
        
        if self._is_tracking and current_point is not None:
            if self._prev_point is not None:
                cv2.line(frame, self._prev_point, current_point, (255, 0, 0), 3)
            
            trajectory_point = TrajectoryPoint(
                x=float(current_point[0]),
                y=float(current_point[1]),
                timestamp=current_time,
                pressure=1.0
            )
            
            self._trajectory_points.append(trajectory_point)
            self._prev_point = current_point
            self._prev_time = current_time
        
        status_text = "TRACKING" if self._is_tracking else "STANDBY"
        status_color = (0, 255, 0) if self._is_tracking else (0, 0, 255)
        
        cv2.putText(frame, f"Status: {status_text}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(frame, f"Points: {len(self._trajectory_points)}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return frame, trajectory_point
    
    def extract_from_image(self, image: np.ndarray) -> HandwritingTrajectory:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        
        points = []
        timestamp = 0.0
        
        for contour in contours:
            for pt in contour:
                x, y = pt[0]
                points.append(TrajectoryPoint(
                    x=float(x),
                    y=float(y),
                    timestamp=timestamp,
                    pressure=1.0
                ))
                timestamp += 0.01
        
        return HandwritingTrajectory(points)


try:
    import cv2
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False
    logger.warning("OpenCV not available. Real-time tracking disabled.")


class HandwritingVerifier:
    def __init__(self, threshold: float = 0.85):
        self.threshold = threshold
        self._templates: Dict[str, torch.Tensor] = {}
        self._model: Optional[HandwritingCNN] = None
        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def set_model(self, model: HandwritingCNN):
        self._model = model.to(self._device)
        self._model.eval()
    
    def _extract_embedding(self, image: torch.Tensor) -> torch.Tensor:
        if self._model is None:
            return torch.randn(128)
        
        with torch.no_grad():
            if image.dim() == 3:
                image = image.unsqueeze(0)
            image = image.to(self._device)
            output = self._model(image)
            return output['features'].cpu().squeeze(0)
    
    def register_user(self, user_id: str, sample_images: List[torch.Tensor]):
        embeddings = []
        for img in sample_images:
            embed = self._extract_embedding(img)
            embeddings.append(embed)
        
        if embeddings:
            self._templates[user_id] = torch.stack(embeddings).mean(dim=0)
            logger.info(f"User {user_id} registered with {len(sample_images)} samples")
    
    def verify(self, user_id: str, query_image: torch.Tensor) -> Tuple[bool, float]:
        if user_id not in self._templates:
            logger.warning(f"User {user_id} not registered")
            return False, 0.0
        
        query_embed = self._extract_embedding(query_image)
        template = self._templates[user_id]
        
        similarity = F.cosine_similarity(query_embed.unsqueeze(0), template.unsqueeze(0)).item()
        
        is_verified = similarity >= self.threshold
        
        logger.info(f"Verification for {user_id}: {'PASS' if is_verified else 'FAIL'} (similarity: {similarity:.4f})")
        
        return is_verified, similarity


class RealTimeCapture:
    def __init__(self, camera_index: int = 0, config: Optional[SystemConfig] = None):
        self.config = config or SystemConfig()
        self.camera_index = camera_index
        self._cap = None
        self._is_running = False
        self._thread: Optional[threading.Thread] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        
        if HAS_OPENCV:
            self.extractor = OpenCVTrajectoryExtractor(config)
        else:
            self.extractor = None
    
    def start(self):
        if not HAS_OPENCV:
            logger.error("OpenCV not available, cannot start real-time capture")
            return False
        
        self._cap = cv2.VideoCapture(self.camera_index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._cap.set(cv2.CAP_PROP_FPS, 30)
        
        if not self._cap.isOpened():
            logger.error(f"Could not open camera {self.camera_index}")
            return False
        
        self._is_running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        
        logger.info(f"Real-time capture started with camera {self.camera_index}")
        return True
    
    def stop(self):
        self._is_running = False
        
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        
        if self._cap is not None:
            self._cap.release()
        
        cv2.destroyAllWindows()
        logger.info("Real-time capture stopped")
    
    def _capture_loop(self):
        while self._is_running:
            ret, frame = self._cap.read()
            
            if not ret:
                time.sleep(0.01)
                continue
            
            if self.extractor is not None:
                frame, _ = self.extractor.process_frame(frame)
            
            with self._lock:
                self._latest_frame = frame.copy()
            
            cv2.imshow('Handwriting Capture', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                if self.extractor is not None:
                    if self.extractor._is_tracking:
                        trajectory = self.extractor.stop_tracking()
                        logger.info(f"Captured trajectory with {len(trajectory)} points")
                    else:
                        self.extractor.start_tracking()
                        logger.info("Started tracking...")
            elif key == ord('q'):
                self._is_running = False
                break
            
            time.sleep(0.001)
    
    def get_latest_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._latest_frame is not None:
                return self._latest_frame.copy()
        return None
    
    def is_running(self) -> bool:
        return self._is_running


class SimpleTrainer:
    def __init__(
        self,
        model: nn.Module,
        device: Optional[str] = None,
        learning_rate: float = 0.001
    ):
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=10)
        self.criterion = nn.CrossEntropyLoss()
        
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
    
    def train_epoch(self, dataloader: torch.utils.data.DataLoader) -> Tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch in dataloader:
            if len(batch) == 3:
                images, trajectories, labels = batch
                images = images.to(self.device)
                trajectories = trajectories.to(self.device)
                labels = labels.to(self.device)
                
                self.optimizer.zero_grad()
                
                if hasattr(self.model, 'forward') and 'image_input' in str(self.model.forward.__doc__):
                    outputs = self.model(image_input=images, trajectory_input=trajectories)
                else:
                    outputs = self.model(images)
            else:
                data, labels = batch
                data = data.to(self.device)
                labels = labels.to(self.device)
                
                self.optimizer.zero_grad()
                outputs = self.model(data)
            
            logits = outputs['logits'] if isinstance(outputs, dict) else outputs
            loss = self.criterion(logits, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        avg_loss = total_loss / len(dataloader)
        accuracy = correct / total if total > 0 else 0.0
        
        return avg_loss, accuracy
    
    def validate(self, dataloader: torch.utils.data.DataLoader) -> Tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in dataloader:
                if len(batch) == 3:
                    images, trajectories, labels = batch
                    images = images.to(self.device)
                    trajectories = trajectories.to(self.device)
                    labels = labels.to(self.device)
                    
                    if hasattr(self.model, 'forward') and 'image_input' in str(self.model.forward.__doc__):
                        outputs = self.model(image_input=images, trajectory_input=trajectories)
                    else:
                        outputs = self.model(images)
                else:
                    data, labels = batch
                    data = data.to(self.device)
                    labels = labels.to(self.device)
                    outputs = self.model(data)
                
                logits = outputs['logits'] if isinstance(outputs, dict) else outputs
                loss = self.criterion(logits, labels)
                
                total_loss += loss.item()
                
                _, predicted = torch.max(logits, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        avg_loss = total_loss / len(dataloader) if dataloader else 0.0
        accuracy = correct / total if total > 0 else 0.0
        
        return avg_loss, accuracy
    
    def train(
        self,
        train_loader: torch.utils.data.DataLoader,
        num_epochs: int = 10,
        val_loader: Optional[torch.utils.data.DataLoader] = None
    ) -> Dict[str, List[float]]:
        logger.info(f"Starting training for {num_epochs} epochs...")
        
        for epoch in range(num_epochs):
            train_loss, train_acc = self.train_epoch(train_loader)
            self.scheduler.step()
            
            val_loss = None
            val_acc = None
            
            if val_loader is not None:
                val_loss, val_acc = self.validate(val_loader)
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            if val_loss is not None:
                self.history['val_loss'].append(val_loss)
                self.history['val_acc'].append(val_acc)
            
            log_str = f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}"
            if val_loss is not None:
                log_str += f", Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
            logger.info(log_str)
        
        logger.info("Training complete!")
        return self.history
    
    def save_checkpoint(self, filepath: str):
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history
        }, filepath)
        logger.info(f"Checkpoint saved to: {filepath}")
    
    def load_checkpoint(self, filepath: str):
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint.get('history', self.history)
        logger.info(f"Checkpoint loaded from: {filepath}")


class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, num_samples: int = 1000, num_classes: int = 10, use_hybrid: bool = False):
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.use_hybrid = use_hybrid
        self._generate_data()
    
    def _generate_data(self):
        self.images = torch.randn(self.num_samples, 1, 128, 128)
        self.trajectories = torch.randn(self.num_samples, 100, 7)
        self.labels = torch.randint(0, self.num_classes, (self.num_samples,))
        
        for i in range(self.num_samples):
            label = self.labels[i].item()
            self.images[i] += label * 0.1
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        if self.use_hybrid:
            return self.images[idx], self.trajectories[idx], self.labels[idx]
        else:
            return self.images[idx], self.labels[idx]


class ModelOptimizer:
    def __init__(self, config: Optional[SystemConfig] = None):
        self.config = config or SystemConfig()
    
    def quantize_model(self, model: nn.Module) -> nn.Module:
        try:
            quantized_model = torch.quantization.quantize_dynamic(
                model,
                {nn.Linear, nn.LSTM, nn.Conv2d},
                dtype=torch.qint8
            )
            logger.info("Model quantized successfully")
            return quantized_model
        except Exception as e:
            logger.warning(f"Quantization failed: {e}, returning original model")
            return model
    
    def prune_model(self, model: nn.Module, amount: float = 0.5) -> nn.Module:
        try:
            import torch.nn.utils.prune as prune
            
            for name, module in model.named_modules():
                if isinstance(module, nn.Linear) or isinstance(module, nn.Conv2d):
                    prune.l1_unstructured(module, name='weight', amount=amount)
                    prune.remove(module, 'weight')
            
            logger.info(f"Model pruned with amount: {amount}")
            return model
        except Exception as e:
            logger.warning(f"Pruning failed: {e}, returning original model")
            return model
    
    def export_to_torchscript(self, model: nn.Module, filepath: str, example_input: Optional[torch.Tensor] = None):
        try:
            model.eval()
            
            if example_input is None:
                example_input = torch.randn(1, 1, 128, 128)
            
            traced_model = torch.jit.trace(model, example_input)
            
            os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
            traced_model.save(filepath)
            
            logger.info(f"Model exported to TorchScript: {filepath}")
            return filepath
        except Exception as e:
            logger.warning(f"TorchScript export failed: {e}")
            return None
    
    def get_model_stats(self, model: nn.Module) -> Dict[str, Any]:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        model_size_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        model_size_mb = model_size_bytes / (1024 * 1024)
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'model_size_mb': model_size_mb
        }


def demo_training():
    logger.info("\n" + "=" * 70)
    logger.info("演示: 模型训练")
    logger.info("=" * 70)
    
    config = SystemConfig()
    
    logger.info("\nCreating CNN model...")
    model = HandwritingCNN(config)
    
    stats = ModelOptimizer().get_model_stats(model)
    logger.info(f"Model stats: {stats}")
    
    logger.info("\nCreating dummy dataset...")
    train_dataset = SimpleDataset(num_samples=500, num_classes=10)
    val_dataset = SimpleDataset(num_samples=100, num_classes=10)
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    logger.info("\nStarting training...")
    trainer = SimpleTrainer(model, learning_rate=config.learning_rate)
    history = trainer.train(train_loader, num_epochs=3, val_loader=val_loader)
    
    trainer.save_checkpoint('./models/checkpoint.pt')
    
    return model, trainer


def demo_verification():
    logger.info("\n" + "=" * 70)
    logger.info("演示: 笔迹验证")
    logger.info("=" * 70)
    
    verifier = HandwritingVerifier(threshold=0.85)
    
    logger.info("\nCreating dummy model for verification...")
    model = HandwritingCNN()
    verifier.set_model(model)
    
    logger.info("\nRegistering users...")
    
    user1_samples = [torch.randn(1, 128, 128) for _ in range(5)]
    verifier.register_user('user_001', user1_samples)
    logger.info("User 'user_001' registered")
    
    user2_samples = [torch.randn(1, 128, 128) for _ in range(3)]
    verifier.register_user('user_002', user2_samples)
    logger.info("User 'user_002' registered")
    
    logger.info("\nTesting verification...")
    
    query1 = torch.randn(1, 128, 128)
    is_verified, similarity = verifier.verify('user_001', query1)
    logger.info(f"User 'user_001' verification: {'PASS' if is_verified else 'FAIL'} (similarity: {similarity:.4f})")
    
    return verifier


def demo_optimization():
    logger.info("\n" + "=" * 70)
    logger.info("演示: 模型优化 (量化/剪枝)")
    logger.info("=" * 70)
    
    optimizer = ModelOptimizer()
    
    logger.info("\nCreating original model...")
    model = HandwritingCNN()
    original_stats = optimizer.get_model_stats(model)
    logger.info(f"Original model: {original_stats}")
    
    logger.info("\nPruning model...")
    pruned_model = optimizer.prune_model(copy.deepcopy(model), amount=0.5)
    pruned_stats = optimizer.get_model_stats(pruned_model)
    logger.info(f"Pruned model: {pruned_stats}")
    
    logger.info("\nQuantizing model...")
    quantized_model = optimizer.quantize_model(copy.deepcopy(model))
    quantized_stats = optimizer.get_model_stats(quantized_model)
    logger.info(f"Quantized model: {quantized_stats}")
    
    logger.info("\nExporting to TorchScript...")
    optimizer.export_to_torchscript(quantized_model, './deploy/optimized_model.pt')
    
    return optimizer


def demo_realtime_capture():
    logger.info("\n" + "=" * 70)
    logger.info("演示: 实时轨迹采集")
    logger.info("=" * 70)
    
    if not HAS_OPENCV:
        logger.warning("OpenCV not available. Skipping real-time demo.")
        logger.info("To enable real-time capture, install OpenCV: pip install opencv-python")
        return None
    
    logger.info("\nInstructions:")
    logger.info("  - Press 's' to start/stop tracking")
    logger.info("  - Press 'q' to quit")
    
    capture = RealTimeCapture(camera_index=0)
    
    if not capture.start():
        logger.error("Failed to start camera. Please check your camera connection.")
        return None
    
    try:
        logger.info("\nRunning real-time capture. Press 'q' to quit...")
        while capture.is_running():
            time.sleep(0.1)
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user")
    finally:
        capture.stop()
    
    return capture


def main():
    parser = argparse.ArgumentParser(
        description='基于联邦学习的边缘端个性化手写笔迹识别系统',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--mode', type=str, default='demo',
        choices=['train', 'verify', 'optimize', 'realtime', 'demo', 'full'],
        help='运行模式'
    )
    
    parser.add_argument(
        '--epochs', type=int, default=10,
        help='训练轮数'
    )
    
    parser.add_argument(
        '--lr', type=float, default=0.001,
        help='学习率'
    )
    
    parser.add_argument(
        '--batch_size', type=int, default=32,
        help='批次大小'
    )
    
    parser.add_argument(
        '--threshold', type=float, default=0.85,
        help='验证阈值'
    )
    
    parser.add_argument(
        '--camera', type=int, default=0,
        help='摄像头索引'
    )
    
    parser.add_argument(
        '--model_path', type=str, default=None,
        help='模型路径'
    )
    
    parser.add_argument(
        '--save_path', type=str, default='./models/model.pt',
        help='保存路径'
    )
    
    parser.add_argument(
        '--quantize', action='store_true',
        help='启用量化'
    )
    
    parser.add_argument(
        '--prune', action='store_true',
        help='启用剪枝'
    )
    
    args = parser.parse_args()
    
    print("\n" + "=" * 70)
    print("基于联邦学习的边缘端个性化手写笔迹识别系统")
    print("=" * 70)
    print(f"\n运行模式: {args.mode}")
    print(f"设备: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"OpenCV 可用: {'是' if HAS_OPENCV else '否'}")
    
    try:
        if args.mode == 'train':
            config = SystemConfig(
                learning_rate=args.lr,
                batch_size=args.batch_size,
                epochs=args.epochs
            )
            
            model = HandwritingCNN(config)
            
            train_dataset = SimpleDataset(num_samples=1000, num_classes=10)
            val_dataset = SimpleDataset(num_samples=200, num_classes=10)
            
            train_loader = torch.utils.data.DataLoader(
                train_dataset, batch_size=args.batch_size, shuffle=True
            )
            val_loader = torch.utils.data.DataLoader(
                val_dataset, batch_size=args.batch_size, shuffle=False
            )
            
            trainer = SimpleTrainer(model, learning_rate=args.lr)
            trainer.train(train_loader, num_epochs=args.epochs, val_loader=val_loader)
            trainer.save_checkpoint(args.save_path)
            
            if args.quantize or args.prune:
                optimizer = ModelOptimizer()
                
                if args.prune:
                    model = optimizer.prune_model(model, amount=0.5)
                
                if args.quantize:
                    model = optimizer.quantize_model(model)
                
                optimizer.export_to_torchscript(model, './deploy/optimized_model.pt')
        
        elif args.mode == 'verify':
            verifier = HandwritingVerifier(threshold=args.threshold)
            
            if args.model_path:
                model = HandwritingCNN()
                checkpoint = torch.load(args.model_path, map_location='cpu')
                model.load_state_dict(checkpoint['model_state_dict'])
                verifier.set_model(model)
            
            num_users = 3
            for i in range(num_users):
                samples = [torch.randn(1, 128, 128) for _ in range(5)]
                verifier.register_user(f'user_{i:03d}', samples)
            
            logger.info(f"\nRegistered {num_users} users")
            logger.info("Verification system ready")
        
        elif args.mode == 'optimize':
            model = HandwritingCNN()
            
            if args.model_path:
                checkpoint = torch.load(args.model_path, map_location='cpu')
                model.load_state_dict(checkpoint['model_state_dict'])
            
            optimizer = ModelOptimizer()
            
            logger.info("\nOriginal model:")
            logger.info(optimizer.get_model_stats(model))
            
            if args.prune:
                model = optimizer.prune_model(model, amount=0.5)
                logger.info("\nAfter pruning:")
                logger.info(optimizer.get_model_stats(model))
            
            if args.quantize:
                model = optimizer.quantize_model(model)
                logger.info("\nAfter quantization:")
                logger.info(optimizer.get_model_stats(model))
            
            optimizer.export_to_torchscript(model, './deploy/optimized_model.pt')
            logger.info("\nOptimized model saved to ./deploy/optimized_model.pt")
        
        elif args.mode == 'realtime':
            demo_realtime_capture()
        
        elif args.mode == 'demo':
            logger.info("\n" + "=" * 70)
            logger.info("运行演示模式")
            logger.info("=" * 70)
            
            model, trainer = demo_training()
            
            verifier = demo_verification()
            
            optimizer = demo_optimization()
            
            logger.info("\n" + "=" * 70)
            logger.info("演示完成！")
            logger.info("=" * 70)
            logger.info("\n可用命令:")
            logger.info("  python main.py --mode train --epochs 10")
            logger.info("  python main.py --mode verify")
            logger.info("  python main.py --mode optimize --quantize --prune")
            logger.info("  python main.py --mode realtime")
        
        elif args.mode == 'full':
            logger.info("\n" + "=" * 70)
            logger.info("运行完整流程")
            logger.info("=" * 70)
            
            model, trainer = demo_training()
            
            optimizer = ModelOptimizer()
            
            if args.prune:
                model = optimizer.prune_model(model, amount=0.5)
            
            if args.quantize:
                model = optimizer.quantize_model(model)
            
            optimizer.export_to_torchscript(model, './deploy/final_model.pt')
            
            logger.info("\n" + "=" * 70)
            logger.info("完整流程完成！")
            logger.info("=" * 70)
    
    except Exception as e:
        logger.error(f"Error during execution: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
