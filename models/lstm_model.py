import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any, List
from dataclasses import dataclass


@dataclass
class LSTMConfig:
    input_size: int = 7
    hidden_size: int = 64
    num_layers: int = 2
    num_classes: int = 10
    dropout: float = 0.2
    bidirectional: bool = False
    use_attention: bool = True


class AttentionLayer(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        
        self.attention_weights = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.attention_weights(x)
        weights = F.softmax(weights, dim=1)
        
        weighted_sum = torch.sum(x * weights, dim=1)
        
        return weighted_sum


class LSTMModel(nn.Module):
    def __init__(self, config: Optional[LSTMConfig] = None):
        super().__init__()
        
        self.config = config or LSTMConfig()
        
        self.hidden_size = self.config.hidden_size
        self.num_layers = self.config.num_layers
        self.bidirectional = self.config.bidirectional
        
        self.num_directions = 2 if self.bidirectional else 1
        
        self.lstm = nn.LSTM(
            input_size=self.config.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.config.dropout if self.num_layers > 1 else 0,
            bidirectional=self.bidirectional
        )
        
        self.use_attention = self.config.use_attention
        if self.use_attention:
            self.attention = AttentionLayer(self.hidden_size * self.num_directions)
        
        self.dropout = nn.Dropout(self.config.dropout)
        
        lstm_output_size = self.hidden_size * self.num_directions
        self.classifier = nn.Sequential(
            nn.Linear(lstm_output_size, lstm_output_size // 2),
            nn.ReLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(lstm_output_size // 2, self.config.num_classes)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
        
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def _init_hidden(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        h0 = torch.zeros(
            self.num_layers * self.num_directions,
            batch_size, self.hidden_size,
            device=device
        )
        c0 = torch.zeros(
            self.num_layers * self.num_directions,
            batch_size, self.hidden_size,
            device=device
        )
        return (h0, c0)
    
    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
        return_all_states: bool = False
    ) -> torch.Tensor:
        batch_size = x.size(0)
        hidden = self._init_hidden(batch_size, x.device)
        
        lstm_out, (h_n, c_n) = self.lstm(x, hidden)
        
        if self.use_attention:
            features = self.attention(lstm_out)
        else:
            if self.bidirectional:
                features = torch.cat((h_n[-2], h_n[-1]), dim=1)
            else:
                features = h_n[-1]
        
        features = self.dropout(features)
        logits = self.classifier(features)
        
        if return_all_states:
            return {'logits': logits, 'features': features, 'lstm_states': lstm_out}
        elif return_features:
            return {'logits': logits, 'features': features}
        else:
            return logits
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        hidden = self._init_hidden(batch_size, x.device)
        
        lstm_out, (h_n, c_n) = self.lstm(x, hidden)
        
        if self.use_attention:
            features = self.attention(lstm_out)
        else:
            if self.bidirectional:
                features = torch.cat((h_n[-2], h_n[-1]), dim=1)
            else:
                features = h_n[-1]
        
        return features


class GRUModel(nn.Module):
    def __init__(
        self,
        input_size: int = 7,
        hidden_size: int = 64,
        num_layers: int = 2,
        num_classes: int = 10,
        dropout: float = 0.2,
        bidirectional: bool = False,
        use_attention: bool = True
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.use_attention = use_attention
        
        self.num_directions = 2 if bidirectional else 1
        
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        if self.use_attention:
            self.attention = AttentionLayer(hidden_size * self.num_directions)
        
        self.dropout = nn.Dropout(dropout)
        
        gru_output_size = hidden_size * self.num_directions
        self.classifier = nn.Sequential(
            nn.Linear(gru_output_size, gru_output_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(gru_output_size // 2, num_classes)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
        
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def _init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(
            self.num_layers * self.num_directions,
            batch_size, self.hidden_size,
            device=device
        )
    
    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False
    ) -> torch.Tensor:
        batch_size = x.size(0)
        hidden = self._init_hidden(batch_size, x.device)
        
        gru_out, h_n = self.gru(x, hidden)
        
        if self.use_attention:
            features = self.attention(gru_out)
        else:
            if self.bidirectional:
                features = torch.cat((h_n[-2], h_n[-1]), dim=1)
            else:
                features = h_n[-1]
        
        features = self.dropout(features)
        logits = self.classifier(features)
        
        if return_features:
            return {'logits': logits, 'features': features}
        else:
            return logits


class BiLSTMWithCRF(nn.Module):
    def __init__(
        self,
        input_size: int = 7,
        hidden_size: int = 64,
        num_layers: int = 2,
        num_tags: int = 10,
        dropout: float = 0.2
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_tags = num_tags
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.hidden2tag = nn.Linear(hidden_size * 2, num_tags)
        
        self.transitions = nn.Parameter(
            torch.randn(num_tags, num_tags)
        )
        self.start_transitions = nn.Parameter(torch.randn(num_tags))
        self.end_transitions = nn.Parameter(torch.randn(num_tags))
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
        
        nn.init.xavier_uniform_(self.hidden2tag.weight)
        nn.init.zeros_(self.hidden2tag.bias)
    
    def _get_lstm_features(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        emissions = self.hidden2tag(lstm_out)
        return emissions
    
    def _forward_alg(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_length, num_tags = emissions.shape
        
        alpha = self.start_transitions + emissions[:, 0]
        
        for i in range(1, seq_length):
            mask_i = mask[:, i].unsqueeze(1)
            
            emit_score = emissions[:, i].unsqueeze(2)
            trans_score = self.transitions.unsqueeze(0)
            
            alpha_t = alpha.unsqueeze(2) + trans_score + emit_score
            alpha_t = torch.logsumexp(alpha_t, dim=1)
            
            alpha = torch.where(mask_i.bool(), alpha_t, alpha)
        
        alpha = alpha + self.end_transitions
        return torch.logsumexp(alpha, dim=1)
    
    def _score_sentence(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        batch_size, seq_length, num_tags = emissions.shape
        
        score = self.start_transitions[tags[:, 0]]
        score += emissions[:, 0].gather(1, tags[:, 0].unsqueeze(1)).squeeze(1)
        
        for i in range(1, seq_length):
            mask_i = mask[:, i]
            
            trans_score = self.transitions[tags[:, i-1], tags[:, i]]
            emit_score = emissions[:, i].gather(1, tags[:, i].unsqueeze(1)).squeeze(1)
            
            score += mask_i * (trans_score + emit_score)
        
        last_valid_indices = mask.long().sum(dim=1) - 1
        last_tags = tags.gather(1, last_valid_indices.unsqueeze(1)).squeeze(1)
        score += self.end_transitions[last_tags]
        
        return score
    
    def _viterbi_decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_length, num_tags = emissions.shape
        
        backpointers = []
        
        viterbi = self.start_transitions + emissions[:, 0]
        
        backpointers.append(torch.zeros(batch_size, num_tags, dtype=torch.long))
        
        for i in range(1, seq_length):
            mask_i = mask[:, i].unsqueeze(1)
            
            viterbi_t = viterbi.unsqueeze(2) + self.transitions.unsqueeze(0)
            viterbi_t, best_tag_ids = viterbi_t.max(dim=1)
            viterbi_t += emissions[:, i]
            
            backpointers.append(best_tag_ids)
            
            viterbi = torch.where(mask_i.bool(), viterbi_t, viterbi)
        
        viterbi += self.end_transitions
        best_score, best_tag = viterbi.max(dim=1)
        
        best_paths = []
        last_valid_indices = mask.long().sum(dim=1) - 1
        
        for b in range(batch_size):
            best_path_b = [best_tag[b].item()]
            
            for i in range(last_valid_indices[b].item(), 0, -1):
                bp = backpointers[i][b, best_path_b[-1]]
                best_path_b.append(bp.item())
            
            best_path_b.reverse()
            best_paths.append(best_path_b)
        
        return best_score, best_paths
    
    def neg_log_likelihood(
        self,
        x: torch.Tensor,
        tags: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if mask is None:
            mask = torch.ones(x.shape[:2], dtype=torch.float, device=x.device)
        
        emissions = self._get_lstm_features(x)
        forward_score = self._forward_alg(emissions, mask)
        gold_score = self._score_sentence(emissions, tags, mask)
        
        return (forward_score - gold_score).mean()
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, List[List[int]]]:
        if mask is None:
            mask = torch.ones(x.shape[:2], dtype=torch.float, device=x.device)
        
        emissions = self._get_lstm_features(x)
        best_score, best_paths = self._viterbi_decode(emissions, mask)
        
        return best_score, best_paths
