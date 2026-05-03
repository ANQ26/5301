import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from typing import Dict, Any, Optional, List, Tuple, Callable
from dataclasses import dataclass
import copy
import random

from ..utils.logger import get_logger
from ..models.hybrid_model import SiameseNetwork, TripletNetwork


@dataclass
class FewShotConfig:
    k_shot: int = 5
    n_way: int = 5
    query_per_class: int = 5
    meta_lr: float = 0.001
    inner_lr: float = 0.01
    inner_steps: int = 5
    meta_steps: int = 100
    use_prototypical: bool = True


class PrototypicalNetwork(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        feature_dim: int
    ):
        super().__init__()
        self.encoder = encoder
        self.feature_dim = feature_dim
    
    def forward(
        self,
        support_images: torch.Tensor,
        query_images: torch.Tensor,
        support_labels: torch.Tensor
    ) -> torch.Tensor:
        support_features = self._encode(support_images)
        query_features = self._encode(query_images)
        
        prototypes = self._compute_prototypes(support_features, support_labels)
        
        distances = self._compute_distances(query_features, prototypes)
        
        return -distances
    
    def _encode(self, images: torch.Tensor) -> torch.Tensor:
        if hasattr(self.encoder, 'get_features'):
            return self.encoder.get_features(images)
        elif hasattr(self.encoder, 'forward_one'):
            return self.encoder.forward_one(images)
        else:
            output = self.encoder(images)
            if isinstance(output, dict):
                return output.get('features', output)
            else:
                return output
    
    def _compute_prototypes(
        self,
        features: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        unique_labels = torch.unique(labels)
        prototypes = []
        
        for label in unique_labels:
            class_indices = (labels == label).nonzero().squeeze(1)
            class_features = features[class_indices]
            prototype = class_features.mean(dim=0)
            prototypes.append(prototype)
        
        return torch.stack(prototypes)
    
    def _compute_distances(
        self,
        query_features: torch.Tensor,
        prototypes: torch.Tensor
    ) -> torch.Tensor:
        distances = torch.cdist(query_features, prototypes)
        return distances


class MAML(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        inner_lr: float = 0.01,
        inner_steps: int = 5
    ):
        super().__init__()
        self.model = model
        self.inner_lr = inner_lr
        self.inner_steps = inner_steps
    
    def adapt_and_predict(
        self,
        support_data: torch.Tensor,
        support_labels: torch.Tensor,
        query_data: torch.Tensor,
        criterion: Optional[nn.Module] = None
    ) -> Tuple[torch.Tensor, nn.Module]:
        if criterion is None:
            criterion = nn.CrossEntropyLoss()
        
        adapted_model = copy.deepcopy(self.model)
        
        params = list(adapted_model.parameters())
        
        for _ in range(self.inner_steps):
            output = adapted_model(support_data)
            if isinstance(output, dict):
                output = output.get('logits', output)
            
            loss = criterion(output, support_labels)
            
            grads = torch.autograd.grad(
                loss, params, create_graph=True, allow_unused=True
            )
            
            for param, grad in zip(params, grads):
                if grad is not None:
                    param.data = param.data - self.inner_lr * grad
        
        query_output = adapted_model(query_data)
        if isinstance(query_output, dict):
            query_output = query_output.get('logits', query_output)
        
        return query_output, adapted_model
    
    def forward(
        self,
        support_data: torch.Tensor,
        support_labels: torch.Tensor,
        query_data: torch.Tensor
    ) -> torch.Tensor:
        output, _ = self.adapt_and_predict(support_data, support_labels, query_data)
        return output


class FewShotLearner:
    def __init__(
        self,
        model: nn.Module,
        config: Optional[FewShotConfig] = None,
        device: str = 'cpu'
    ):
        self.model = model
        self.config = config or FewShotConfig()
        self.device = device
        self.logger = get_logger("FewShotLearning")
        
        self.proto_net = None
        self.maml = None
        self.siamese_net = None
        self.triplet_net = None
    
    def initialize_prototypical_network(self, feature_dim: int):
        self.proto_net = PrototypicalNetwork(self.model, feature_dim)
        self.proto_net = self.proto_net.to(self.device)
        self.logger.info("Initialized Prototypical Network")
    
    def initialize_maml(self):
        self.maml = MAML(
            self.model,
            inner_lr=self.config.inner_lr,
            inner_steps=self.config.inner_steps
        )
        self.maml = self.maml.to(self.device)
        self.logger.info("Initialized MAML")
    
    def initialize_siamese_network(self, embedding_dim: int = 128, num_classes: int = 10):
        self.siamese_net = SiameseNetwork(
            embedding_dim=embedding_dim,
            num_classes=num_classes
        )
        self.siamese_net = self.siamese_net.to(self.device)
        self.logger.info("Initialized Siamese Network")
    
    def initialize_triplet_network(self, embedding_dim: int = 128, margin: float = 1.0):
        self.triplet_net = TripletNetwork(
            embedding_dim=embedding_dim,
            margin=margin
        )
        self.triplet_net = self.triplet_net.to(self.device)
        self.logger.info("Initialized Triplet Network")
    
    def create_few_shot_episode(
        self,
        dataset: Dataset,
        n_way: Optional[int] = None,
        k_shot: Optional[int] = None,
        query_per_class: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_way = n_way or self.config.n_way
        k_shot = k_shot or self.config.k_shot
        query_per_class = query_per_class or self.config.query_per_class
        
        class_indices = {}
        for idx in range(len(dataset)):
            _, label = dataset[idx]
            if hasattr(label, 'item'):
                label = label.item()
            if label not in class_indices:
                class_indices[label] = []
            class_indices[label].append(idx)
        
        available_classes = [c for c, idxs in class_indices.items() 
                             if len(idxs) >= k_shot + query_per_class]
        
        if len(available_classes) < n_way:
            raise ValueError(f"Not enough classes with sufficient samples. Need {n_way}, have {len(available_classes)}")
        
        selected_classes = random.sample(available_classes, n_way)
        
        support_data = []
        support_labels = []
        query_data = []
        query_labels = []
        
        for label_idx, class_label in enumerate(selected_classes):
            class_samples = class_indices[class_label]
            random.shuffle(class_samples)
            
            support_indices = class_samples[:k_shot]
            query_indices = class_samples[k_shot:k_shot + query_per_class]
            
            for idx in support_indices:
                data, _ = dataset[idx]
                support_data.append(data)
                support_labels.append(label_idx)
            
            for idx in query_indices:
                data, _ = dataset[idx]
                query_data.append(data)
                query_labels.append(label_idx)
        
        support_data = torch.stack(support_data)
        support_labels = torch.tensor(support_labels, dtype=torch.long)
        query_data = torch.stack(query_data)
        query_labels = torch.tensor(query_labels, dtype=torch.long)
        
        return support_data, support_labels, query_data, query_labels
    
    def train_prototypical(
        self,
        train_dataset: Dataset,
        val_dataset: Optional[Dataset] = None,
        num_episodes: int = 100
    ) -> Dict[str, Any]:
        if self.proto_net is None:
            raise ValueError("Prototypical Network not initialized. Call initialize_prototypical_network first.")
        
        optimizer = optim.Adam(self.proto_net.parameters(), lr=self.config.meta_lr)
        criterion = nn.CrossEntropyLoss()
        
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        best_val_acc = 0.0
        best_state = None
        
        for episode in range(num_episodes):
            support_data, support_labels, query_data, query_labels = self.create_few_shot_episode(
                train_dataset
            )
            
            support_data = support_data.to(self.device)
            support_labels = support_labels.to(self.device)
            query_data = query_data.to(self.device)
            query_labels = query_labels.to(self.device)
            
            optimizer.zero_grad()
            
            logits = self.proto_net(support_data, query_data, support_labels)
            loss = criterion(logits, query_labels)
            
            loss.backward()
            optimizer.step()
            
            preds = logits.argmax(dim=1)
            acc = (preds == query_labels).float().mean().item()
            
            history['train_loss'].append(loss.item())
            history['train_acc'].append(acc)
            
            val_loss = 0.0
            val_acc = 0.0
            
            if val_dataset is not None and (episode + 1) % 10 == 0:
                val_loss, val_acc = self.evaluate_prototypical(val_dataset)
                history['val_loss'].append(val_loss)
                history['val_acc'].append(val_acc)
                
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_state = copy.deepcopy(self.proto_net.state_dict())
                
                self.logger.info(
                    f"Episode {episode+1}/{num_episodes} - "
                    f"Train Loss: {loss.item():.4f}, Train Acc: {acc:.4f}, "
                    f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
                )
            else:
                self.logger.info(
                    f"Episode {episode+1}/{num_episodes} - "
                    f"Train Loss: {loss.item():.4f}, Train Acc: {acc:.4f}"
                )
        
        if best_state is not None:
            self.proto_net.load_state_dict(best_state)
        
        return {
            'history': history,
            'best_val_acc': best_val_acc
        }
    
    def evaluate_prototypical(
        self,
        dataset: Dataset,
        num_episodes: int = 10
    ) -> Tuple[float, float]:
        if self.proto_net is None:
            raise ValueError("Prototypical Network not initialized.")
        
        self.proto_net.eval()
        criterion = nn.CrossEntropyLoss()
        
        total_loss = 0.0
        total_acc = 0.0
        
        with torch.no_grad():
            for _ in range(num_episodes):
                support_data, support_labels, query_data, query_labels = self.create_few_shot_episode(
                    dataset
                )
                
                support_data = support_data.to(self.device)
                support_labels = support_labels.to(self.device)
                query_data = query_data.to(self.device)
                query_labels = query_labels.to(self.device)
                
                logits = self.proto_net(support_data, query_data, support_labels)
                loss = criterion(logits, query_labels)
                
                preds = logits.argmax(dim=1)
                acc = (preds == query_labels).float().mean().item()
                
                total_loss += loss.item()
                total_acc += acc
        
        avg_loss = total_loss / num_episodes
        avg_acc = total_acc / num_episodes
        
        return avg_loss, avg_acc
    
    def train_siamese(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 20
    ) -> Dict[str, Any]:
        if self.siamese_net is None:
            raise ValueError("Siamese Network not initialized. Call initialize_siamese_network first.")
        
        optimizer = optim.Adam(self.siamese_net.parameters(), lr=self.config.meta_lr)
        criterion_bce = nn.BCELoss()
        criterion_ce = nn.CrossEntropyLoss()
        
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        best_val_acc = 0.0
        best_state = None
        
        for epoch in range(epochs):
            self.siamese_net.train()
            total_loss = 0.0
            total_correct = 0
            total_samples = 0
            
            for batch_idx, (data, labels) in enumerate(train_loader):
                batch_size = data.size(0)
                
                data = data.to(self.device)
                labels = labels.to(self.device)
                
                indices = torch.randperm(batch_size)
                
                x1 = data
                x2 = data[indices]
                target_similar = (labels == labels[indices]).float().unsqueeze(1)
                
                optimizer.zero_grad()
                
                output = self.siamese_net(x1, x2, return_embeddings=True)
                similarity = output['similarity']
                logits1 = output['logits1']
                logits2 = output['logits2']
                
                loss_similar = criterion_bce(similarity, target_similar)
                loss_ce1 = criterion_ce(logits1, labels)
                loss_ce2 = criterion_ce(logits2, labels[indices])
                
                loss = loss_similar + 0.5 * (loss_ce1 + loss_ce2)
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item() * batch_size
                
                preds = (similarity > 0.5).float()
                correct = (preds == target_similar).sum().item()
                total_correct += correct
                total_samples += batch_size
            
            avg_loss = total_loss / total_samples
            avg_acc = total_correct / total_samples
            
            history['train_loss'].append(avg_loss)
            history['train_acc'].append(avg_acc)
            
            val_loss = 0.0
            val_acc = 0.0
            
            if val_loader is not None:
                val_loss, val_acc = self.evaluate_siamese(val_loader)
                history['val_loss'].append(val_loss)
                history['val_acc'].append(val_acc)
                
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_state = copy.deepcopy(self.siamese_net.state_dict())
            
            self.logger.info(
                f"Epoch {epoch+1}/{epochs} - "
                f"Train Loss: {avg_loss:.4f}, Train Acc: {avg_acc:.4f}, "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
            )
        
        if best_state is not None:
            self.siamese_net.load_state_dict(best_state)
        
        return {
            'history': history,
            'best_val_acc': best_val_acc
        }
    
    def evaluate_siamese(
        self,
        data_loader: DataLoader
    ) -> Tuple[float, float]:
        if self.siamese_net is None:
            raise ValueError("Siamese Network not initialized.")
        
        self.siamese_net.eval()
        criterion_bce = nn.BCELoss()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for data, labels in data_loader:
                batch_size = data.size(0)
                
                data = data.to(self.device)
                labels = labels.to(self.device)
                
                indices = torch.randperm(batch_size)
                
                x1 = data
                x2 = data[indices]
                target_similar = (labels == labels[indices]).float().unsqueeze(1)
                
                output = self.siamese_net(x1, x2)
                similarity = output['similarity']
                
                loss = criterion_bce(similarity, target_similar)
                
                total_loss += loss.item() * batch_size
                
                preds = (similarity > 0.5).float()
                correct = (preds == target_similar).sum().item()
                total_correct += correct
                total_samples += batch_size
        
        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples
        
        return avg_loss, avg_acc
    
    def train_triplet(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 20
    ) -> Dict[str, Any]:
        if self.triplet_net is None:
            raise ValueError("Triplet Network not initialized. Call initialize_triplet_network first.")
        
        optimizer = optim.Adam(self.triplet_net.parameters(), lr=self.config.meta_lr)
        
        history = {'train_loss': [], 'val_loss': []}
        best_val_loss = float('inf')
        best_state = None
        
        for epoch in range(epochs):
            self.triplet_net.train()
            total_loss = 0.0
            total_batches = 0
            
            all_embeddings = []
            all_labels = []
            
            with torch.no_grad():
                for data, labels in train_loader:
                    data = data.to(self.device)
                    embeddings = self.triplet_net.get_embedding(data)
                    all_embeddings.append(embeddings.cpu())
                    all_labels.append(labels.cpu())
                
                all_embeddings = torch.cat(all_embeddings)
                all_labels = torch.cat(all_labels)
            
            for batch_idx, (data, labels) in enumerate(train_loader):
                batch_size = data.size(0)
                
                data = data.to(self.device)
                labels = labels.to(self.device)
                
                anchor_indices = []
                positive_indices = []
                negative_indices = []
                
                for i in range(batch_size):
                    anchor_indices.append(i)
                    
                    same_class = (labels == labels[i]).nonzero().squeeze(1)
                    same_class = same_class[same_class != i]
                    if len(same_class) > 0:
                        positive_indices.append(same_class[torch.randint(len(same_class), (1,))].item())
                    else:
                        positive_indices.append(i)
                    
                    diff_class = (labels != labels[i]).nonzero().squeeze(1)
                    if len(diff_class) > 0:
                        negative_indices.append(diff_class[torch.randint(len(diff_class), (1,))].item())
                    else:
                        negative_indices.append(i)
                
                anchor = data[anchor_indices]
                positive = data[positive_indices]
                negative = data[negative_indices]
                
                optimizer.zero_grad()
                
                anchor_embed, positive_embed, negative_embed = self.triplet_net(anchor, positive, negative)
                loss = self.triplet_net.compute_triplet_loss(anchor_embed, positive_embed, negative_embed)
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                total_batches += 1
            
            avg_loss = total_loss / total_batches
            history['train_loss'].append(avg_loss)
            
            val_loss = 0.0
            if val_loader is not None:
                val_loss = self.evaluate_triplet(val_loader)
                history['val_loss'].append(val_loss)
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = copy.deepcopy(self.triplet_net.state_dict())
            
            self.logger.info(
                f"Epoch {epoch+1}/{epochs} - "
                f"Train Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}"
            )
        
        if best_state is not None:
            self.triplet_net.load_state_dict(best_state)
        
        return {
            'history': history,
            'best_val_loss': best_val_loss
        }
    
    def evaluate_triplet(
        self,
        data_loader: DataLoader
    ) -> float:
        if self.triplet_net is None:
            raise ValueError("Triplet Network not initialized.")
        
        self.triplet_net.eval()
        
        total_loss = 0.0
        total_batches = 0
        
        with torch.no_grad():
            for data, labels in data_loader:
                batch_size = data.size(0)
                
                data = data.to(self.device)
                labels = labels.to(self.device)
                
                anchor_indices = []
                positive_indices = []
                negative_indices = []
                
                for i in range(batch_size):
                    anchor_indices.append(i)
                    
                    same_class = (labels == labels[i]).nonzero().squeeze(1)
                    same_class = same_class[same_class != i]
                    if len(same_class) > 0:
                        positive_indices.append(same_class[torch.randint(len(same_class), (1,))].item())
                    else:
                        positive_indices.append(i)
                    
                    diff_class = (labels != labels[i]).nonzero().squeeze(1)
                    if len(diff_class) > 0:
                        negative_indices.append(diff_class[torch.randint(len(diff_class), (1,))].item())
                    else:
                        negative_indices.append(i)
                
                anchor = data[anchor_indices]
                positive = data[positive_indices]
                negative = data[negative_indices]
                
                anchor_embed, positive_embed, negative_embed = self.triplet_net(anchor, positive, negative)
                loss = self.triplet_net.compute_triplet_loss(anchor_embed, positive_embed, negative_embed)
                
                total_loss += loss.item()
                total_batches += 1
        
        avg_loss = total_loss / total_batches
        return avg_loss
