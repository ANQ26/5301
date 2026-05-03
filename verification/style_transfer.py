import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import get_logger


logger = get_logger(__name__)


@dataclass
class StyleTransferConfig:
    content_weight: float = 1.0
    style_weight: float = 100000.0
    tv_weight: float = 1e-4
    style_layers: Tuple[int, ...] = (0, 5, 10, 19, 28)
    content_layer: int = 22
    num_steps: int = 300
    learning_rate: float = 0.01
    style_transfer_strength: float = 0.7
    use_adain: bool = True


class ContentLoss(nn.Module):
    def __init__(self, target: torch.Tensor, weight: float = 1.0):
        super().__init__()
        self.target = target.detach()
        self.weight = weight
        self.loss = torch.tensor(0.0)
    
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        self.loss = self.weight * F.mse_loss(input, self.target)
        return input


class StyleLoss(nn.Module):
    def __init__(self, target_feature: torch.Tensor, weight: float = 1.0):
        super().__init__()
        self.target = self._gram_matrix(target_feature).detach()
        self.weight = weight
        self.loss = torch.tensor(0.0)
    
    def _gram_matrix(self, x: torch.Tensor) -> torch.Tensor:
        a, b, c, d = x.size()
        features = x.view(a * b, c * d)
        G = torch.mm(features, features.t())
        return G.div(a * b * c * d)
    
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        G = self._gram_matrix(input)
        self.loss = self.weight * F.mse_loss(G, self.target)
        return input


class TotalVariationLoss(nn.Module):
    def __init__(self, weight: float = 1e-4):
        super().__init__()
        self.weight = weight
        self.loss = torch.tensor(0.0)
    
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = input.size()
        
        tv_h = torch.sum(torch.abs(input[:, :, 1:, :] - input[:, :, :-1, :]))
        tv_w = torch.sum(torch.abs(input[:, :, :, 1:] - input[:, :, :, :-1]))
        
        self.loss = self.weight * (tv_h + tv_w)
        return input


class Normalization(nn.Module):
    def __init__(
        self,
        mean: torch.Tensor = torch.tensor([0.485, 0.456, 0.406]),
        std: torch.Tensor = torch.tensor([0.229, 0.224, 0.225])
    ):
        super().__init__()
        self.mean = mean.view(-1, 1, 1)
        self.std = std.view(-1, 1, 1)
    
    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return (img - self.mean) / self.std


class AdaIN(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        mean_c = torch.mean(content, dim=(2, 3), keepdim=True)
        std_c = torch.std(content, dim=(2, 3), keepdim=True) + 1e-8
        
        mean_s = torch.mean(style, dim=(2, 3), keepdim=True)
        std_s = torch.std(style, dim=(2, 3), keepdim=True) + 1e-8
        
        normalized = (content - mean_c) / std_c
        stylized = std_s * normalized + mean_s
        
        return stylized


class StyleEncoder(nn.Module):
    def __init__(self, embedding_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(32),
            
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(256),
            
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        
        self.style_embedding = nn.Sequential(
            nn.Linear(256, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim)
        )
        
        self._initialize_weights()
    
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
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        embedding = self.style_embedding(features)
        return F.normalize(embedding, p=2, dim=1)


class StyleDecoder(nn.Module):
    def __init__(self, embedding_dim: int = 128):
        super().__init__()
        
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 128 * 128),
            nn.Sigmoid()
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, style_embedding: torch.Tensor) -> torch.Tensor:
        output = self.decoder(style_embedding)
        return output.view(-1, 1, 128, 128)


class ConditionalStyleTransfer(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 128,
        dropout: float = 0.2
    ):
        super().__init__()
        
        self.style_encoder = StyleEncoder(embedding_dim, dropout)
        self.content_encoder = StyleEncoder(embedding_dim, dropout)
        self.decoder = StyleDecoder(embedding_dim * 2)
        
        self.adain = AdaIN()
    
    def forward(
        self,
        content: torch.Tensor,
        style: torch.Tensor,
        alpha: float = 0.7
    ) -> torch.Tensor:
        content_embed = self.content_encoder(content)
        style_embed = self.style_encoder(style)
        
        fused_embed = torch.cat([
            content_embed * (1 - alpha),
            style_embed * alpha
        ], dim=1)
        
        output = self.decoder(fused_embed)
        
        return output
    
    def get_style_embedding(self, style_image: torch.Tensor) -> torch.Tensor:
        return self.style_encoder(style_image)
    
    def transfer_with_embedding(
        self,
        content: torch.Tensor,
        style_embedding: torch.Tensor,
        alpha: float = 0.7
    ) -> torch.Tensor:
        content_embed = self.content_encoder(content)
        
        fused_embed = torch.cat([
            content_embed * (1 - alpha),
            style_embedding * alpha
        ], dim=1)
        
        output = self.decoder(fused_embed)
        
        return output


class StyleTransfer:
    def __init__(self, config: Optional[StyleTransferConfig] = None):
        self.config = config or StyleTransferConfig()
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        self.conditional_model = ConditionalStyleTransfer().to(self.device)
        
        self.style_templates: Dict[str, torch.Tensor] = {}
        
        self.vgg = None
    
    def _load_vgg(self):
        if self.vgg is None:
            try:
                from torchvision import models
                vgg = models.vgg19(pretrained=True).features.eval()
                vgg = vgg.to(self.device)
                self.vgg = vgg
                logger.info("VGG19 model loaded for style transfer")
            except Exception as e:
                logger.warning(f"Could not load VGG19: {e}. Using conditional model only.")
    
    def load_model(self, model_path: str):
        checkpoint = torch.load(model_path, map_location=self.device)
        
        if 'conditional_model' in checkpoint:
            self.conditional_model.load_state_dict(checkpoint['conditional_model'])
        elif 'style_encoder' in checkpoint:
            self.conditional_model.style_encoder.load_state_dict(checkpoint['style_encoder'])
            if 'content_encoder' in checkpoint:
                self.conditional_model.content_encoder.load_state_dict(checkpoint['content_encoder'])
            if 'decoder' in checkpoint:
                self.conditional_model.decoder.load_state_dict(checkpoint['decoder'])
        
        logger.info(f"Style transfer model loaded from {model_path}")
    
    def save_model(self, model_path: str):
        torch.save({
            'conditional_model': self.conditional_model.state_dict(),
            'config': {
                'content_weight': self.config.content_weight,
                'style_weight': self.config.style_weight,
                'style_transfer_strength': self.config.style_transfer_strength
            }
        }, model_path)
        logger.info(f"Style transfer model saved to {model_path}")
    
    def register_style(self, style_id: str, style_images: List[torch.Tensor]) -> bool:
        if not style_images:
            logger.error("No style images provided")
            return False
        
        self.conditional_model.eval()
        with torch.no_grad():
            all_embeddings = []
            for img in style_images:
                if img.dim() == 3:
                    img = img.unsqueeze(0)
                if img.size(1) == 3:
                    img = img.mean(dim=1, keepdim=True)
                img = img.to(self.device)
                embedding = self.conditional_model.get_style_embedding(img)
                all_embeddings.append(embedding.cpu())
            
            avg_embedding = torch.cat(all_embeddings, dim=0).mean(dim=0, keepdim=True)
            self.style_templates[style_id] = avg_embedding
        
        logger.info(f"Style '{style_id}' registered with {len(style_images)} samples")
        return True
    
    def transfer_style(
        self,
        content_image: torch.Tensor,
        style_id: Optional[str] = None,
        style_image: Optional[torch.Tensor] = None,
        style_embedding: Optional[torch.Tensor] = None,
        alpha: Optional[float] = None,
        method: str = 'conditional'
    ) -> torch.Tensor:
        alpha = alpha if alpha is not None else self.config.style_transfer_strength
        
        if content_image.dim() == 3:
            content_image = content_image.unsqueeze(0)
        if content_image.size(1) == 3:
            content_image = content_image.mean(dim=1, keepdim=True)
        content_image = content_image.to(self.device)
        
        if style_id is not None:
            if style_id not in self.style_templates:
                logger.error(f"Style '{style_id}' not registered")
                return content_image
            style_embedding = self.style_templates[style_id].to(self.device)
        elif style_image is not None:
            if style_image.dim() == 3:
                style_image = style_image.unsqueeze(0)
            if style_image.size(1) == 3:
                style_image = style_image.mean(dim=1, keepdim=True)
            style_image = style_image.to(self.device)
            
            self.conditional_model.eval()
            with torch.no_grad():
                style_embedding = self.conditional_model.get_style_embedding(style_image)
        elif style_embedding is None:
            logger.error("Must provide style_id, style_image, or style_embedding")
            return content_image
        
        if method == 'conditional' or self.vgg is None:
            self.conditional_model.eval()
            with torch.no_grad():
                stylized = self.conditional_model.transfer_with_embedding(
                    content_image, style_embedding, alpha
                )
        else:
            stylized = self._transfer_with_vgg(content_image, style_image, alpha)
        
        return stylized
    
    def _transfer_with_vgg(
        self,
        content_image: torch.Tensor,
        style_image: torch.Tensor,
        alpha: float
    ) -> torch.Tensor:
        if self.vgg is None:
            self._load_vgg()
            if self.vgg is None:
                logger.error("VGG model not available")
                return content_image
        
        if content_image.size(1) == 1:
            content_image = content_image.repeat(1, 3, 1, 1)
        if style_image.size(1) == 1:
            style_image = style_image.repeat(1, 3, 1, 1)
        
        normalization = Normalization().to(self.device)
        
        content_losses = []
        style_losses = []
        
        model = nn.Sequential(normalization)
        
        i = 0
        for layer in self.vgg.children():
            if isinstance(layer, nn.Conv2d):
                i += 1
                name = f'conv_{i}'
            elif isinstance(layer, nn.ReLU):
                name = f'relu_{i}'
                layer = nn.ReLU(inplace=False)
            elif isinstance(layer, nn.MaxPool2d):
                name = f'pool_{i}'
            elif isinstance(layer, nn.BatchNorm2d):
                name = f'bn_{i}'
            else:
                continue
            
            model.add_module(name, layer)
            
            if i == self.config.content_layer:
                target = model(content_image).detach()
                content_loss = ContentLoss(target, self.config.content_weight)
                model.add_module(f'content_loss_{i}', content_loss)
                content_losses.append(content_loss)
            
            if i in self.config.style_layers:
                target_feature = model(style_image).detach()
                style_loss = StyleLoss(target_feature, self.config.style_weight)
                model.add_module(f'style_loss_{i}', style_loss)
                style_losses.append(style_loss)
        
        for i in range(len(model) - 1, -1, -1):
            if isinstance(model[i], ContentLoss) or isinstance(model[i], StyleLoss):
                break
        model = model[:(i + 1)]
        
        input_image = content_image.clone()
        input_image.requires_grad_(True)
        
        optimizer = torch.optim.LBFGS([input_image])
        
        run = [0]
        while run[0] < self.config.num_steps:
            def closure():
                input_image.data.clamp_(0, 1)
                
                optimizer.zero_grad()
                model(input_image)
                
                style_score = 0
                content_score = 0
                
                for sl in style_losses:
                    style_score += sl.loss
                for cl in content_losses:
                    content_score += cl.loss
                
                loss = style_score + content_score
                loss.backward()
                
                run[0] += 1
                
                return style_score + content_score
            
            optimizer.step(closure)
        
        input_image.data.clamp_(0, 1)
        
        if input_image.size(1) == 3:
            input_image = input_image.mean(dim=1, keepdim=True)
        
        if alpha < 1.0:
            input_image = alpha * input_image + (1 - alpha) * content_image
        
        return input_image.detach()
    
    def batch_transfer(
        self,
        content_images: List[torch.Tensor],
        style_id: Optional[str] = None,
        style_images: Optional[List[torch.Tensor]] = None,
        alpha: Optional[float] = None
    ) -> List[torch.Tensor]:
        results = []
        
        for i, content in enumerate(content_images):
            if style_images and i < len(style_images):
                result = self.transfer_style(
                    content,
                    style_image=style_images[i],
                    alpha=alpha
                )
            else:
                result = self.transfer_style(
                    content,
                    style_id=style_id,
                    alpha=alpha
                )
            results.append(result)
        
        return results
    
    def blend_styles(
        self,
        content_image: torch.Tensor,
        style_ids: List[str],
        weights: Optional[List[float]] = None,
        alpha: Optional[float] = None
    ) -> torch.Tensor:
        alpha = alpha if alpha is not None else self.config.style_transfer_strength
        
        if weights is None:
            weights = [1.0 / len(style_ids)] * len(style_ids)
        else:
            total_weight = sum(weights)
            weights = [w / total_weight for w in weights]
        
        blended_embedding = None
        
        for style_id, weight in zip(style_ids, weights):
            if style_id not in self.style_templates:
                logger.warning(f"Style '{style_id}' not found, skipping")
                continue
            
            embedding = self.style_templates[style_id]
            if blended_embedding is None:
                blended_embedding = weight * embedding
            else:
                blended_embedding = blended_embedding + weight * embedding
        
        if blended_embedding is None:
            logger.error("No valid styles to blend")
            return content_image
        
        return self.transfer_style(
            content_image,
            style_embedding=blended_embedding,
            alpha=alpha
        )
    
    def interpolate_styles(
        self,
        content_image: torch.Tensor,
        style_id_1: str,
        style_id_2: str,
        num_steps: int = 5,
        alpha: Optional[float] = None
    ) -> List[torch.Tensor]:
        if style_id_1 not in self.style_templates:
            logger.error(f"Style '{style_id_1}' not registered")
            return []
        if style_id_2 not in self.style_templates:
            logger.error(f"Style '{style_id_2}' not registered")
            return []
        
        embed1 = self.style_templates[style_id_1]
        embed2 = self.style_templates[style_id_2]
        
        results = []
        
        for i in range(num_steps):
            t = i / (num_steps - 1)
            interpolated_embed = (1 - t) * embed1 + t * embed2
            
            stylized = self.transfer_style(
                content_image,
                style_embedding=interpolated_embed,
                alpha=alpha
            )
            results.append(stylized)
        
        return results
    
    def get_style_embedding(self, style_image: torch.Tensor) -> torch.Tensor:
        if style_image.dim() == 3:
            style_image = style_image.unsqueeze(0)
        if style_image.size(1) == 3:
            style_image = style_image.mean(dim=1, keepdim=True)
        style_image = style_image.to(self.device)
        
        self.conditional_model.eval()
        with torch.no_grad():
            embedding = self.conditional_model.get_style_embedding(style_image)
        
        return embedding.cpu()
    
    def train(
        self,
        train_loader: torch.utils.data.DataLoader,
        num_epochs: int = 10,
        learning_rate: float = 1e-3,
        val_loader: Optional[torch.utils.data.DataLoader] = None
    ) -> Dict[str, List[float]]:
        optimizer = torch.optim.Adam(self.conditional_model.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
        
        criterion = nn.MSELoss()
        
        history = {
            'train_loss': [],
            'val_loss': []
        }
        
        for epoch in range(num_epochs):
            self.conditional_model.train()
            train_losses = []
            
            for batch in train_loader:
                if len(batch) == 3:
                    content, style, target = batch
                elif len(batch) == 2:
                    content, style = batch
                    target = content
                else:
                    continue
                
                content = content.to(self.device)
                style = style.to(self.device)
                target = target.to(self.device)
                
                optimizer.zero_grad()
                
                output = self.conditional_model(content, style, alpha=self.config.style_transfer_strength)
                
                loss = criterion(output, target)
                
                loss.backward()
                optimizer.step()
                
                train_losses.append(loss.item())
            
            scheduler.step()
            
            avg_train_loss = np.mean(train_losses)
            history['train_loss'].append(avg_train_loss)
            
            val_loss = None
            
            if val_loader is not None:
                val_loss = self._validate(val_loader, criterion)
                history['val_loss'].append(val_loss)
            
            logger.info(
                f"Epoch {epoch+1}/{num_epochs} - "
                f"Train Loss: {avg_train_loss:.6f}"
                + (f", Val Loss: {val_loss:.6f}" if val_loss is not None else "")
            )
        
        return history
    
    def _validate(
        self,
        val_loader: torch.utils.data.DataLoader,
        criterion: nn.Module
    ) -> float:
        self.conditional_model.eval()
        val_losses = []
        
        with torch.no_grad():
            for batch in val_loader:
                if len(batch) == 3:
                    content, style, target = batch
                elif len(batch) == 2:
                    content, style = batch
                    target = content
                else:
                    continue
                
                content = content.to(self.device)
                style = style.to(self.device)
                target = target.to(self.device)
                
                output = self.conditional_model(content, style, alpha=self.config.style_transfer_strength)
                loss = criterion(output, target)
                
                val_losses.append(loss.item())
        
        return np.mean(val_losses) if val_losses else 0.0
    
    def get_registered_styles(self) -> List[str]:
        return list(self.style_templates.keys())
    
    def remove_style(self, style_id: str) -> bool:
        if style_id in self.style_templates:
            del self.style_templates[style_id]
            logger.info(f"Style '{style_id}' removed")
            return True
        return False
