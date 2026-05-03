import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass
import copy

from ..utils.logger import get_logger


@dataclass
class DomainAdaptationConfig:
    lambda_adapt: float = 0.5
    lambda_adv: float = 1.0
    learning_rate: float = 0.001
    epochs: int = 20
    warmup_epochs: int = 5


class GradientReversalLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_tensor, alpha=1.0):
        ctx.alpha = alpha
        return input_tensor.view_as(input_tensor)
    
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class DomainDiscriminator(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_domains: int = 2
    ):
        super().__init__()
        
        self.discriminator = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, num_domains)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        reversed_features = GradientReversalLayer.apply(x, alpha)
        return self.discriminator(reversed_features)


class CORALLoss(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(
        self,
        source_features: torch.Tensor,
        target_features: torch.Tensor
    ) -> torch.Tensor:
        source_cov = self._compute_covariance(source_features)
        target_cov = self._compute_covariance(target_features)
        
        loss = torch.norm(source_cov - target_cov, p='fro') ** 2
        
        d = source_features.size(1)
        loss = loss / (4 * d * d)
        
        return loss
    
    def _compute_covariance(self, features: torch.Tensor) -> torch.Tensor:
        n = features.size(0)
        mean = torch.mean(features, dim=0, keepdim=True)
        centered = features - mean
        cov = (centered.t() @ centered) / (n - 1)
        return cov


class MMDLoss(nn.Module):
    def __init__(self, kernel_type: str = 'rbf', kernel_mul: float = 2.0, kernel_num: int = 5):
        super().__init__()
        self.kernel_type = kernel_type
        self.kernel_mul = kernel_mul
        self.kernel_num = kernel_num
    
    def forward(
        self,
        source_features: torch.Tensor,
        target_features: torch.Tensor
    ) -> torch.Tensor:
        batch_size = source_features.size(0)
        
        kernels = self._guassian_kernel(
            source_features, target_features,
            kernel_mul=self.kernel_mul,
            kernel_num=self.kernel_num
        )
        
        XX = kernels[:batch_size, :batch_size]
        YY = kernels[batch_size:, batch_size:]
        XY = kernels[:batch_size, batch_size:]
        YX = kernels[batch_size:, :batch_size]
        
        loss = torch.mean(XX + YY - XY - YX)
        
        return loss
    
    def _guassian_kernel(
        self,
        source: torch.Tensor,
        target: torch.Tensor,
        kernel_mul: float = 2.0,
        kernel_num: int = 5
    ) -> torch.Tensor:
        n_samples = source.size(0) + target.size(0)
        total = torch.cat([source, target], dim=0)
        
        total0 = total.unsqueeze(0).expand(n_samples, n_samples, -1)
        total1 = total.unsqueeze(1).expand(n_samples, n_samples, -1)
        
        L2_distance = ((total0 - total1) ** 2).sum(2)
        
        bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)
        bandwidth /= kernel_mul ** (kernel_num // 2)
        
        bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
        
        kernel_val = [torch.exp(-L2_distance / bw) for bw in bandwidth_list]
        
        return sum(kernel_val)


class DomainAdapter:
    def __init__(
        self,
        model: nn.Module,
        config: Optional[DomainAdaptationConfig] = None,
        device: str = 'cpu'
    ):
        self.model = model
        self.config = config or DomainAdaptationConfig()
        self.device = device
        self.logger = get_logger("DomainAdaptation")
        
        self.discriminator = None
        self.coral_loss = CORALLoss()
        self.mmd_loss = MMDLoss()
        
        self.training_history: Dict[str, List[float]] = {
            'source_loss': [],
            'target_loss': [],
            'domain_loss': [],
            'total_loss': []
        }
    
    def initialize_discriminator(self, feature_dim: int, hidden_dim: int = 256, num_domains: int = 2):
        self.discriminator = DomainDiscriminator(
            input_dim=feature_dim,
            hidden_dim=hidden_dim,
            num_domains=num_domains
        ).to(self.device)
        self.logger.info(f"Initialized Domain Discriminator with input dim: {feature_dim}")
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, 'get_features'):
            return self.model.get_features(x)
        else:
            output = self.model(x)
            if isinstance(output, dict):
                return output.get('features', output)
            else:
                return output
    
    def get_logits(self, x: torch.Tensor) -> torch.Tensor:
        output = self.model(x)
        if isinstance(output, dict):
            return output.get('logits', output)
        else:
            return output
    
    def train_dann(
        self,
        source_loader: DataLoader,
        target_loader: DataLoader,
        val_source_loader: Optional[DataLoader] = None,
        criterion: Optional[nn.Module] = None
    ) -> Dict[str, Any]:
        if self.discriminator is None:
            raise ValueError("Discriminator not initialized. Call initialize_discriminator first.")
        
        if criterion is None:
            criterion = nn.CrossEntropyLoss()
        
        domain_criterion = nn.CrossEntropyLoss()
        
        optimizer = optim.Adam([
            {'params': self.model.parameters()},
            {'params': self.discriminator.parameters()}
        ], lr=self.config.learning_rate)
        
        best_val_acc = 0.0
        best_state = None
        
        for epoch in range(self.config.epochs):
            self.model.train()
            self.discriminator.train()
            
            total_source_loss = 0.0
            total_domain_loss = 0.0
            total_total_loss = 0.0
            total_samples = 0
            
            progress = epoch / self.config.epochs
            lambda_adv = self.config.lambda_adv * (2.0 / (1.0 + torch.exp(-10 * torch.tensor(progress))) - 1.0)
            
            source_iter = iter(source_loader)
            target_iter = iter(target_loader)
            
            num_batches = min(len(source_loader), len(target_loader))
            
            for batch_idx in range(num_batches):
                try:
                    source_data, source_labels = next(source_iter)
                    target_data, _ = next(target_iter)
                except StopIteration:
                    source_iter = iter(source_loader)
                    target_iter = iter(target_loader)
                    source_data, source_labels = next(source_iter)
                    target_data, _ = next(target_iter)
                
                batch_size = source_data.size(0)
                
                source_data = source_data.to(self.device)
                source_labels = source_labels.to(self.device)
                target_data = target_data.to(self.device)
                
                optimizer.zero_grad()
                
                source_features = self.get_features(source_data)
                source_logits = self.get_logits(source_data)
                
                target_features = self.get_features(target_data)
                
                source_loss = criterion(source_logits, source_labels)
                
                all_features = torch.cat([source_features, target_features], dim=0)
                domain_labels = torch.cat([
                    torch.zeros(batch_size, dtype=torch.long),
                    torch.ones(target_data.size(0), dtype=torch.long)
                ]).to(self.device)
                
                domain_logits = self.discriminator(all_features, alpha=lambda_adv)
                domain_loss = domain_criterion(domain_logits, domain_labels)
                
                total_loss = source_loss + self.config.lambda_adapt * domain_loss
                
                total_loss.backward()
                optimizer.step()
                
                total_source_loss += source_loss.item() * batch_size
                total_domain_loss += domain_loss.item() * batch_size
                total_total_loss += total_loss.item() * batch_size
                total_samples += batch_size
            
            avg_source_loss = total_source_loss / total_samples
            avg_domain_loss = total_domain_loss / total_samples
            avg_total_loss = total_total_loss / total_samples
            
            self.training_history['source_loss'].append(avg_source_loss)
            self.training_history['domain_loss'].append(avg_domain_loss)
            self.training_history['total_loss'].append(avg_total_loss)
            
            val_acc = 0.0
            if val_source_loader is not None:
                val_acc = self._evaluate(val_source_loader)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = copy.deepcopy({
                    'model': self.model.state_dict(),
                    'discriminator': self.discriminator.state_dict()
                })
            
            self.logger.info(
                f"Epoch {epoch+1}/{self.config.epochs} - "
                f"Source Loss: {avg_source_loss:.4f}, "
                f"Domain Loss: {avg_domain_loss:.4f}, "
                f"Total Loss: {avg_total_loss:.4f}, "
                f"Val Acc: {val_acc:.4f}"
            )
        
        if best_state is not None:
            self.model.load_state_dict(best_state['model'])
            self.discriminator.load_state_dict(best_state['discriminator'])
        
        return {
            'history': self.training_history,
            'best_val_acc': best_val_acc
        }
    
    def train_coral(
        self,
        source_loader: DataLoader,
        target_loader: DataLoader,
        val_source_loader: Optional[DataLoader] = None,
        criterion: Optional[nn.Module] = None
    ) -> Dict[str, Any]:
        if criterion is None:
            criterion = nn.CrossEntropyLoss()
        
        optimizer = optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        
        best_val_acc = 0.0
        best_state = None
        
        for epoch in range(self.config.epochs):
            self.model.train()
            
            total_source_loss = 0.0
            total_coral_loss = 0.0
            total_total_loss = 0.0
            total_samples = 0
            
            source_iter = iter(source_loader)
            target_iter = iter(target_loader)
            
            num_batches = min(len(source_loader), len(target_loader))
            
            for batch_idx in range(num_batches):
                try:
                    source_data, source_labels = next(source_iter)
                    target_data, _ = next(target_iter)
                except StopIteration:
                    source_iter = iter(source_loader)
                    target_iter = iter(target_loader)
                    source_data, source_labels = next(source_iter)
                    target_data, _ = next(target_iter)
                
                batch_size = source_data.size(0)
                
                source_data = source_data.to(self.device)
                source_labels = source_labels.to(self.device)
                target_data = target_data.to(self.device)
                
                optimizer.zero_grad()
                
                source_features = self.get_features(source_data)
                source_logits = self.get_logits(source_data)
                
                target_features = self.get_features(target_data)
                
                source_loss = criterion(source_logits, source_labels)
                
                coral_loss = self.coral_loss(source_features, target_features)
                
                total_loss = source_loss + self.config.lambda_adapt * coral_loss
                
                total_loss.backward()
                optimizer.step()
                
                total_source_loss += source_loss.item() * batch_size
                total_coral_loss += coral_loss.item() * batch_size
                total_total_loss += total_loss.item() * batch_size
                total_samples += batch_size
            
            avg_source_loss = total_source_loss / total_samples
            avg_coral_loss = total_coral_loss / total_samples
            avg_total_loss = total_total_loss / total_samples
            
            self.training_history['source_loss'].append(avg_source_loss)
            self.training_history['total_loss'].append(avg_total_loss)
            
            val_acc = 0.0
            if val_source_loader is not None:
                val_acc = self._evaluate(val_source_loader)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = copy.deepcopy(self.model.state_dict())
            
            self.logger.info(
                f"Epoch {epoch+1}/{self.config.epochs} - "
                f"Source Loss: {avg_source_loss:.4f}, "
                f"CORAL Loss: {avg_coral_loss:.4f}, "
                f"Total Loss: {avg_total_loss:.4f}, "
                f"Val Acc: {val_acc:.4f}"
            )
        
        if best_state is not None:
            self.model.load_state_dict(best_state)
        
        return {
            'history': self.training_history,
            'best_val_acc': best_val_acc
        }
    
    def train_mmd(
        self,
        source_loader: DataLoader,
        target_loader: DataLoader,
        val_source_loader: Optional[DataLoader] = None,
        criterion: Optional[nn.Module] = None
    ) -> Dict[str, Any]:
        if criterion is None:
            criterion = nn.CrossEntropyLoss()
        
        optimizer = optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        
        best_val_acc = 0.0
        best_state = None
        
        for epoch in range(self.config.epochs):
            self.model.train()
            
            total_source_loss = 0.0
            total_mmd_loss = 0.0
            total_total_loss = 0.0
            total_samples = 0
            
            source_iter = iter(source_loader)
            target_iter = iter(target_loader)
            
            num_batches = min(len(source_loader), len(target_loader))
            
            for batch_idx in range(num_batches):
                try:
                    source_data, source_labels = next(source_iter)
                    target_data, _ = next(target_iter)
                except StopIteration:
                    source_iter = iter(source_loader)
                    target_iter = iter(target_loader)
                    source_data, source_labels = next(source_iter)
                    target_data, _ = next(target_iter)
                
                batch_size = source_data.size(0)
                
                source_data = source_data.to(self.device)
                source_labels = source_labels.to(self.device)
                target_data = target_data.to(self.device)
                
                optimizer.zero_grad()
                
                source_features = self.get_features(source_data)
                source_logits = self.get_logits(source_data)
                
                target_features = self.get_features(target_data)
                
                source_loss = criterion(source_logits, source_labels)
                
                mmd_loss = self.mmd_loss(source_features, target_features)
                
                total_loss = source_loss + self.config.lambda_adapt * mmd_loss
                
                total_loss.backward()
                optimizer.step()
                
                total_source_loss += source_loss.item() * batch_size
                total_mmd_loss += mmd_loss.item() * batch_size
                total_total_loss += total_loss.item() * batch_size
                total_samples += batch_size
            
            avg_source_loss = total_source_loss / total_samples
            avg_mmd_loss = total_mmd_loss / total_samples
            avg_total_loss = total_total_loss / total_samples
            
            self.training_history['source_loss'].append(avg_source_loss)
            self.training_history['total_loss'].append(avg_total_loss)
            
            val_acc = 0.0
            if val_source_loader is not None:
                val_acc = self._evaluate(val_source_loader)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = copy.deepcopy(self.model.state_dict())
            
            self.logger.info(
                f"Epoch {epoch+1}/{self.config.epochs} - "
                f"Source Loss: {avg_source_loss:.4f}, "
                f"MMD Loss: {avg_mmd_loss:.4f}, "
                f"Total Loss: {avg_total_loss:.4f}, "
                f"Val Acc: {val_acc:.4f}"
            )
        
        if best_state is not None:
            self.model.load_state_dict(best_state)
        
        return {
            'history': self.training_history,
            'best_val_acc': best_val_acc
        }
    
    def _evaluate(self, data_loader: DataLoader) -> float:
        self.model.eval()
        
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for data, labels in data_loader:
                data = data.to(self.device)
                labels = labels.to(self.device)
                
                logits = self.get_logits(data)
                
                if logits.dim() > 1:
                    preds = logits.argmax(dim=1)
                else:
                    preds = (logits > 0.5).long()
                
                total_correct += (preds == labels).sum().item()
                total_samples += labels.size(0)
        
        accuracy = total_correct / total_samples
        return accuracy
    
    def get_model(self) -> nn.Module:
        return self.model
    
    def get_discriminator(self) -> Optional[nn.Module]:
        return self.discriminator


class ConditionalDomainAdversarialNetwork(nn.Module):
    def __init__(
        self,
        feature_extractor: nn.Module,
        classifier: nn.Module,
        discriminator: nn.Module,
        feature_dim: int,
        num_classes: int
    ):
        super().__init__()
        
        self.feature_extractor = feature_extractor
        self.classifier = classifier
        self.discriminator = discriminator
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        
        self.class_embedding = nn.Embedding(num_classes, feature_dim)
    
    def forward(
        self,
        x: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        alpha: float = 1.0,
        return_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        features = self.feature_extractor(x)
        logits = self.classifier(features)
        
        outputs = {'logits': logits}
        
        if labels is not None:
            class_embed = self.class_embedding(labels)
            weighted_features = features * class_embed
            
            domain_logits = self.discriminator(weighted_features, alpha=alpha)
            outputs['domain_logits'] = domain_logits
        
        if return_features:
            outputs['features'] = features
        
        return outputs
