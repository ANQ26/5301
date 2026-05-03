import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.metrics import calculate_eer, calculate_far_frr
from utils.logger import get_logger


logger = get_logger(__name__)


@dataclass
class VerificationConfig:
    embedding_dim: int = 128
    threshold: float = 0.85
    use_dynamic_threshold: bool = True
    dynamic_threshold_window: int = 10
    similarity_method: str = 'cosine'
    use_multimodal: bool = True
    image_weight: float = 0.6
    trajectory_weight: float = 0.4


class VerificationResult:
    def __init__(
        self,
        is_verified: bool,
        similarity_score: float,
        threshold: float,
        confidence: Optional[float] = None,
        details: Optional[Dict[str, Any]] = None
    ):
        self.is_verified = is_verified
        self.similarity_score = similarity_score
        self.threshold = threshold
        self.confidence = confidence or 0.0
        self.details = details or {}
    
    def __repr__(self) -> str:
        return (
            f"VerificationResult(is_verified={self.is_verified}, "
            f"similarity={self.similarity_score:.4f}, "
            f"threshold={self.threshold:.4f}, "
            f"confidence={self.confidence:.4f})"
        )


class FeatureExtractor(nn.Module):
    def __init__(self, embedding_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.embedding_dim = embedding_dim
        
        self.image_encoder = self._build_image_encoder(dropout)
        self.trajectory_encoder = self._build_trajectory_encoder(dropout)
        
        self.image_proj = nn.Sequential(
            nn.Linear(256, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.trajectory_proj = nn.Sequential(
            nn.Linear(128, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self._initialize_weights()
    
    def _build_image_encoder(self, dropout: float) -> nn.Sequential:
        from models.lightweight_cnn import DepthwiseSeparableConv, SEBlock
        
        return nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            
            DepthwiseSeparableConv(32, 64, stride=1),
            DepthwiseSeparableConv(64, 128, stride=2),
            SEBlock(128),
            
            DepthwiseSeparableConv(128, 256, stride=2),
            SEBlock(256),
            
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout)
        )
    
    def _build_trajectory_encoder(self, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(7, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(
        self,
        image_input: Optional[torch.Tensor] = None,
        trajectory_input: Optional[torch.Tensor] = None
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        image_embed = None
        trajectory_embed = None
        
        if image_input is not None:
            image_features = self.image_encoder(image_input)
            image_embed = F.normalize(self.image_proj(image_features), p=2, dim=1)
        
        if trajectory_input is not None:
            if trajectory_input.dim() == 3:
                trajectory_input = trajectory_input.mean(dim=1)
            trajectory_features = self.trajectory_encoder(trajectory_input)
            trajectory_embed = F.normalize(self.trajectory_proj(trajectory_features), p=2, dim=1)
        
        return image_embed, trajectory_embed
    
    def get_embedding(
        self,
        image_input: Optional[torch.Tensor] = None,
        trajectory_input: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        image_embed, trajectory_embed = self.forward(image_input, trajectory_input)
        
        if image_embed is not None and trajectory_embed is not None:
            return (image_embed + trajectory_embed) / 2
        elif image_embed is not None:
            return image_embed
        else:
            return trajectory_embed


class HandwritingVerifier:
    def __init__(self, config: Optional[VerificationConfig] = None):
        self.config = config or VerificationConfig()
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        self.feature_extractor = FeatureExtractor(
            embedding_dim=self.config.embedding_dim
        ).to(self.device)
        
        self.user_templates: Dict[str, Dict[str, Any]] = {}
        
        self._score_history: List[float] = []
        self._threshold = self.config.threshold
    
    def load_model(self, model_path: str):
        checkpoint = torch.load(model_path, map_location=self.device)
        
        if 'feature_extractor' in checkpoint:
            self.feature_extractor.load_state_dict(checkpoint['feature_extractor'])
        else:
            self.feature_extractor.load_state_dict(checkpoint)
        
        logger.info(f"Model loaded from {model_path}")
    
    def save_model(self, model_path: str):
        torch.save({
            'feature_extractor': self.feature_extractor.state_dict(),
            'config': {
                'embedding_dim': self.config.embedding_dim,
                'threshold': self.config.threshold
            }
        }, model_path)
        logger.info(f"Model saved to {model_path}")
    
    def register_user(
        self,
        user_id: str,
        image_inputs: Optional[List[torch.Tensor]] = None,
        trajectory_inputs: Optional[List[torch.Tensor]] = None,
        labels: Optional[List[int]] = None
    ) -> bool:
        if image_inputs is None and trajectory_inputs is None:
            logger.error("Must provide at least one type of input (image or trajectory)")
            return False
        
        all_image_embeds = []
        all_trajectory_embeds = []
        
        self.feature_extractor.eval()
        with torch.no_grad():
            if image_inputs is not None:
                for img in image_inputs:
                    if img.dim() == 3:
                        img = img.unsqueeze(0)
                    img = img.to(self.device)
                    image_embed, _ = self.feature_extractor(image_input=img)
                    if image_embed is not None:
                        all_image_embeds.append(image_embed.cpu())
            
            if trajectory_inputs is not None:
                for traj in trajectory_inputs:
                    if traj.dim() == 2:
                        traj = traj.unsqueeze(0)
                    traj = traj.to(self.device)
                    _, trajectory_embed = self.feature_extractor(trajectory_input=traj)
                    if trajectory_embed is not None:
                        all_trajectory_embeds.append(trajectory_embed.cpu())
        
        user_template = {
            'user_id': user_id,
            'image_embeddings': torch.cat(all_image_embeds, dim=0) if all_image_embeds else None,
            'trajectory_embeddings': torch.cat(all_trajectory_embeds, dim=0) if all_trajectory_embeds else None,
            'num_samples': len(image_inputs) if image_inputs else len(trajectory_inputs),
            'labels': labels
        }
        
        self.user_templates[user_id] = user_template
        logger.info(f"User {user_id} registered with {user_template['num_samples']} samples")
        
        return True
    
    def verify(
        self,
        user_id: str,
        image_input: Optional[torch.Tensor] = None,
        trajectory_input: Optional[torch.Tensor] = None,
        return_details: bool = False
    ) -> VerificationResult:
        if user_id not in self.user_templates:
            logger.warning(f"User {user_id} not registered")
            return VerificationResult(
                is_verified=False,
                similarity_score=0.0,
                threshold=self._threshold,
                confidence=0.0,
                details={'error': 'User not registered'}
            )
        
        template = self.user_templates[user_id]
        
        self.feature_extractor.eval()
        with torch.no_grad():
            if image_input is not None and image_input.dim() == 3:
                image_input = image_input.unsqueeze(0)
            if trajectory_input is not None and trajectory_input.dim() == 2:
                trajectory_input = trajectory_input.unsqueeze(0)
            
            if image_input is not None:
                image_input = image_input.to(self.device)
            if trajectory_input is not None:
                trajectory_input = trajectory_input.to(self.device)
            
            query_image_embed, query_trajectory_embed = self.feature_extractor(
                image_input=image_input,
                trajectory_input=trajectory_input
            )
        
        similarities = []
        weights = []
        details = {}
        
        if query_image_embed is not None and template['image_embeddings'] is not None:
            image_sim = self._compute_similarity(
                query_image_embed.cpu(),
                template['image_embeddings']
            )
            similarities.append(image_sim)
            weights.append(self.config.image_weight)
            details['image_similarity'] = image_sim
        
        if query_trajectory_embed is not None and template['trajectory_embeddings'] is not None:
            trajectory_sim = self._compute_similarity(
                query_trajectory_embed.cpu(),
                template['trajectory_embeddings']
            )
            similarities.append(trajectory_sim)
            weights.append(self.config.trajectory_weight)
            details['trajectory_similarity'] = trajectory_sim
        
        if not similarities:
            logger.error("No valid features for verification")
            return VerificationResult(
                is_verified=False,
                similarity_score=0.0,
                threshold=self._threshold,
                confidence=0.0,
                details={'error': 'No valid features'}
            )
        
        total_weight = sum(weights)
        if total_weight > 0:
            weights = [w / total_weight for w in weights]
        
        similarity_score = sum(s * w for s, w in zip(similarities, weights))
        
        self._score_history.append(similarity_score)
        if len(self._score_history) > self.config.dynamic_threshold_window:
            self._score_history.pop(0)
        
        if self.config.use_dynamic_threshold:
            current_threshold = self._compute_dynamic_threshold()
        else:
            current_threshold = self._threshold
        
        is_verified = similarity_score >= current_threshold
        
        confidence = self._compute_confidence(similarity_score, current_threshold)
        
        details.update({
            'num_template_samples': template['num_samples'],
            'history_scores': self._score_history.copy()
        })
        
        result = VerificationResult(
            is_verified=is_verified,
            similarity_score=similarity_score,
            threshold=current_threshold,
            confidence=confidence,
            details=details if return_details else None
        )
        
        logger.info(f"Verification result: {result}")
        
        return result
    
    def _compute_similarity(
        self,
        query_embed: torch.Tensor,
        template_embeds: torch.Tensor
    ) -> float:
        if self.config.similarity_method == 'cosine':
            similarities = F.cosine_similarity(
                query_embed.unsqueeze(1),
                template_embeds.unsqueeze(0),
                dim=2
            )
        elif self.config.similarity_method == 'euclidean':
            distances = torch.cdist(query_embed, template_embeds)
            similarities = 1.0 / (1.0 + distances)
        else:
            similarities = F.cosine_similarity(
                query_embed.unsqueeze(1),
                template_embeds.unsqueeze(0),
                dim=2
            )
        
        max_similarity = similarities.max().item()
        
        return max_similarity
    
    def _compute_dynamic_threshold(self) -> float:
        if len(self._score_history) < 3:
            return self.config.threshold
        
        recent_scores = self._score_history[-self.config.dynamic_threshold_window:]
        mean_score = np.mean(recent_scores)
        std_score = np.std(recent_scores)
        
        dynamic_threshold = mean_score - 0.5 * std_score
        
        dynamic_threshold = max(
            self.config.threshold * 0.7,
            min(dynamic_threshold, self.config.threshold * 1.3)
        )
        
        return float(dynamic_threshold)
    
    def _compute_confidence(self, score: float, threshold: float) -> float:
        distance = abs(score - threshold)
        max_distance = max(1.0 - threshold, threshold)
        
        if max_distance > 0:
            confidence = min(1.0, distance / max_distance)
        else:
            confidence = 0.5
        
        if score >= threshold:
            return confidence
        else:
            return confidence
    
    def batch_verify(
        self,
        user_id: str,
        image_inputs: Optional[List[torch.Tensor]] = None,
        trajectory_inputs: Optional[List[torch.Tensor]] = None
    ) -> List[VerificationResult]:
        results = []
        
        num_samples = len(image_inputs) if image_inputs else len(trajectory_inputs)
        
        for i in range(num_samples):
            img = image_inputs[i] if image_inputs else None
            traj = trajectory_inputs[i] if trajectory_inputs else None
            
            result = self.verify(user_id, img, traj)
            results.append(result)
        
        return results
    
    def evaluate(
        self,
        genuine_pairs: List[Tuple[str, torch.Tensor, Optional[torch.Tensor]]],
        impostor_pairs: List[Tuple[str, torch.Tensor, Optional[torch.Tensor]]]
    ) -> Dict[str, float]:
        y_true = []
        y_scores = []
        
        for user_id, img, traj in genuine_pairs:
            result = self.verify(user_id, img, traj)
            y_true.append(1)
            y_scores.append(result.similarity_score)
        
        for user_id, img, traj in impostor_pairs:
            result = self.verify(user_id, img, traj)
            y_true.append(0)
            y_scores.append(result.similarity_score)
        
        y_true = np.array(y_true)
        y_scores = np.array(y_scores)
        
        eer = calculate_eer(y_true, y_scores)
        
        far_at_frr1, frr_at_frr1 = calculate_far_frr(y_true, y_scores, 0.01)
        far_at_frr01, frr_at_frr01 = calculate_far_frr(y_true, y_scores, 0.001)
        
        y_pred = (y_scores >= self.config.threshold).astype(int)
        
        tp = np.sum((y_true == 1) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        metrics = {
            'eer': eer,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'far_at_frr_0.01': far_at_frr1,
            'frr_at_frr_0.01': frr_at_frr1,
            'far_at_frr_0.001': far_at_frr01,
            'frr_at_frr_0.001': frr_at_frr01
        }
        
        logger.info(f"Evaluation metrics: {metrics}")
        
        return metrics
    
    def set_threshold(self, threshold: float):
        self._threshold = threshold
        logger.info(f"Threshold set to {threshold}")
    
    def get_registered_users(self) -> List[str]:
        return list(self.user_templates.keys())
    
    def remove_user(self, user_id: str) -> bool:
        if user_id in self.user_templates:
            del self.user_templates[user_id]
            logger.info(f"User {user_id} removed")
            return True
        return False
    
    def train(
        self,
        train_loader: torch.utils.data.DataLoader,
        num_epochs: int = 10,
        learning_rate: float = 1e-3,
        val_loader: Optional[torch.utils.data.DataLoader] = None
    ) -> Dict[str, List[float]]:
        optimizer = torch.optim.Adam(self.feature_extractor.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
        
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        for epoch in range(num_epochs):
            self.feature_extractor.train()
            train_losses = []
            train_correct = 0
            train_total = 0
            
            for batch in train_loader:
                if len(batch) == 3:
                    images, trajectories, labels = batch
                elif len(batch) == 2:
                    if batch[0].dim() == 4:
                        images, labels = batch
                        trajectories = None
                    else:
                        trajectories, labels = batch
                        images = None
                else:
                    continue
                
                if images is not None:
                    images = images.to(self.device)
                if trajectories is not None:
                    trajectories = trajectories.to(self.device)
                labels = labels.to(self.device)
                
                optimizer.zero_grad()
                
                image_embed, trajectory_embed = self.feature_extractor(
                    image_input=images,
                    trajectory_input=trajectories
                )
                
                if image_embed is not None and trajectory_embed is not None:
                    embeddings = (image_embed + trajectory_embed) / 2
                elif image_embed is not None:
                    embeddings = image_embed
                else:
                    embeddings = trajectory_embed
                
                loss = self._compute_contrastive_loss(embeddings, labels)
                
                loss.backward()
                optimizer.step()
                
                train_losses.append(loss.item())
                
                with torch.no_grad():
                    similarities = torch.matmul(embeddings, embeddings.t())
                    pred = similarities.argmax(dim=1)
                    train_correct += (pred == labels).sum().item()
                    train_total += labels.size(0)
            
            scheduler.step()
            
            avg_train_loss = np.mean(train_losses)
            train_acc = train_correct / train_total if train_total > 0 else 0.0
            
            history['train_loss'].append(avg_train_loss)
            history['train_acc'].append(train_acc)
            
            val_loss = None
            val_acc = None
            
            if val_loader is not None:
                val_loss, val_acc = self._validate(val_loader)
                history['val_loss'].append(val_loss)
                history['val_acc'].append(val_acc)
            
            logger.info(
                f"Epoch {epoch+1}/{num_epochs} - "
                f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}"
                + (f", Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}" if val_loss is not None else "")
            )
        
        return history
    
    def _compute_contrastive_loss(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        margin: float = 1.0
    ) -> torch.Tensor:
        batch_size = embeddings.size(0)
        
        similarities = torch.matmul(embeddings, embeddings.t())
        distances = 1.0 - similarities
        
        labels_expanded = labels.unsqueeze(1)
        mask_positive = (labels_expanded == labels_expanded.t()).float()
        mask_negative = 1.0 - mask_positive
        
        mask_positive = mask_positive * (1 - torch.eye(batch_size, device=embeddings.device))
        
        pos_distances = distances * mask_positive
        neg_distances = distances * mask_negative
        
        num_pos = mask_positive.sum(dim=1)
        num_neg = mask_negative.sum(dim=1)
        
        loss = torch.tensor(0.0, device=embeddings.device)
        valid_pairs = 0
        
        for i in range(batch_size):
            if num_pos[i] > 0 and num_neg[i] > 0:
                pos_d = pos_distances[i][mask_positive[i] > 0]
                neg_d = neg_distances[i][mask_negative[i] > 0]
                
                pos_loss = pos_d.mean()
                neg_loss = F.relu(margin - neg_d).mean()
                
                loss = loss + pos_loss + neg_loss
                valid_pairs += 1
        
        if valid_pairs > 0:
            loss = loss / valid_pairs
        
        return loss
    
    def _validate(
        self,
        val_loader: torch.utils.data.DataLoader
    ) -> Tuple[float, float]:
        self.feature_extractor.eval()
        val_losses = []
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                if len(batch) == 3:
                    images, trajectories, labels = batch
                elif len(batch) == 2:
                    if batch[0].dim() == 4:
                        images, labels = batch
                        trajectories = None
                    else:
                        trajectories, labels = batch
                        images = None
                else:
                    continue
                
                if images is not None:
                    images = images.to(self.device)
                if trajectories is not None:
                    trajectories = trajectories.to(self.device)
                labels = labels.to(self.device)
                
                image_embed, trajectory_embed = self.feature_extractor(
                    image_input=images,
                    trajectory_input=trajectories
                )
                
                if image_embed is not None and trajectory_embed is not None:
                    embeddings = (image_embed + trajectory_embed) / 2
                elif image_embed is not None:
                    embeddings = image_embed
                else:
                    embeddings = trajectory_embed
                
                loss = self._compute_contrastive_loss(embeddings, labels)
                val_losses.append(loss.item())
                
                similarities = torch.matmul(embeddings, embeddings.t())
                pred = similarities.argmax(dim=1)
                correct += (pred == labels).sum().item()
                total += labels.size(0)
        
        avg_loss = np.mean(val_losses) if val_losses else 0.0
        acc = correct / total if total > 0 else 0.0
        
        return avg_loss, acc
