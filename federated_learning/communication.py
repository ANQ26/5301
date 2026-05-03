import torch
import torch.nn as nn
import pickle
import zlib
import json
from typing import Dict, Any, Optional, List, Tuple
from abc import ABC, abstractmethod
import io
import struct
from dataclasses import dataclass, asdict


@dataclass
class CommunicationMessage:
    sender_id: int
    receiver_id: int
    message_type: str
    payload: Any
    timestamp: float
    round_number: int = -1
    compressed: bool = False
    
    def to_bytes(self, compress: bool = True) -> bytes:
        data = {
            'sender_id': self.sender_id,
            'receiver_id': self.receiver_id,
            'message_type': self.message_type,
            'payload': self._serialize_payload(self.payload),
            'timestamp': self.timestamp,
            'round_number': self.round_number,
            'compressed': compress
        }
        
        serialized = pickle.dumps(data)
        
        if compress:
            compressed = zlib.compress(serialized, level=6)
            return compressed
        else:
            return serialized
    
    @classmethod
    def from_bytes(cls, data: bytes) -> 'CommunicationMessage':
        try:
            decompressed = zlib.decompress(data)
            message_dict = pickle.loads(decompressed)
            message_dict['compressed'] = True
        except Exception:
            message_dict = pickle.loads(data)
            message_dict['compressed'] = False
        
        message_dict['payload'] = cls._deserialize_payload(message_dict['payload'])
        
        return cls(**message_dict)
    
    @staticmethod
    def _serialize_payload(payload: Any) -> Any:
        if isinstance(payload, nn.Module):
            return {'type': 'state_dict', 'data': payload.state_dict()}
        elif isinstance(payload, dict):
            new_payload = {}
            for k, v in payload.items():
                if isinstance(v, nn.Module):
                    new_payload[k] = {'type': 'state_dict', 'data': v.state_dict()}
                elif isinstance(v, torch.Tensor):
                    new_payload[k] = {'type': 'tensor', 'data': v.cpu().numpy()}
                else:
                    new_payload[k] = v
            return new_payload
        elif isinstance(payload, torch.Tensor):
            return {'type': 'tensor', 'data': payload.cpu().numpy()}
        return payload
    
    @staticmethod
    def _deserialize_payload(payload: Any) -> Any:
        if isinstance(payload, dict) and 'type' in payload:
            if payload['type'] == 'state_dict':
                return payload['data']
            elif payload['type'] == 'tensor':
                return torch.tensor(payload['data'])
        elif isinstance(payload, dict):
            new_payload = {}
            for k, v in payload.items():
                if isinstance(v, dict) and 'type' in v:
                    if v['type'] == 'state_dict':
                        new_payload[k] = v['data']
                    elif v['type'] == 'tensor':
                        new_payload[k] = torch.tensor(v['data'])
                else:
                    new_payload[k] = v
            return new_payload
        return payload


class CommunicationManager:
    def __init__(
        self,
        compression: bool = True,
        encryption: bool = False,
        timeout: float = 300.0
    ):
        self.compression = compression
        self.encryption = encryption
        self.timeout = timeout
        
        self.message_queue: Dict[int, List[CommunicationMessage]] = {}
        self.message_history: List[CommunicationMessage] = []
        
        self.stats = {
            'messages_sent': 0,
            'messages_received': 0,
            'bytes_sent': 0,
            'bytes_received': 0,
            'avg_message_size': 0.0
        }
    
    def send_message(
        self,
        sender_id: int,
        receiver_id: int,
        message_type: str,
        payload: Any,
        round_number: int = -1
    ) -> bytes:
        import time
        
        message = CommunicationMessage(
            sender_id=sender_id,
            receiver_id=receiver_id,
            message_type=message_type,
            payload=payload,
            timestamp=time.time(),
            round_number=round_number,
            compressed=self.compression
        )
        
        serialized = message.to_bytes(compress=self.compression)
        
        if receiver_id not in self.message_queue:
            self.message_queue[receiver_id] = []
        
        self.message_queue[receiver_id].append(message)
        
        self.message_history.append(message)
        
        self.stats['messages_sent'] += 1
        self.stats['bytes_sent'] += len(serialized)
        
        total_size = self.stats['bytes_sent']
        total_messages = self.stats['messages_sent']
        self.stats['avg_message_size'] = total_size / total_messages if total_messages > 0 else 0.0
        
        return serialized
    
    def receive_messages(
        self,
        receiver_id: int,
        clear: bool = True
    ) -> List[CommunicationMessage]:
        if receiver_id not in self.message_queue:
            return []
        
        messages = self.message_queue[receiver_id].copy()
        
        if clear:
            self.message_queue[receiver_id] = []
        
        self.stats['messages_received'] += len(messages)
        
        for msg in messages:
            self.stats['bytes_received'] += len(msg.to_bytes(compress=msg.compressed))
        
        return messages
    
    def peek_messages(self, receiver_id: int) -> List[CommunicationMessage]:
        return self.receive_messages(receiver_id, clear=False)
    
    def has_messages(self, receiver_id: int) -> bool:
        return receiver_id in self.message_queue and len(self.message_queue[receiver_id]) > 0
    
    def get_stats(self) -> Dict[str, Any]:
        return self.stats.copy()
    
    def reset_stats(self):
        self.stats = {
            'messages_sent': 0,
            'messages_received': 0,
            'bytes_sent': 0,
            'bytes_received': 0,
            'avg_message_size': 0.0
        }
    
    def clear_history(self):
        self.message_history = []
    
    def get_message_history(self, round_number: Optional[int] = None) -> List[CommunicationMessage]:
        if round_number is None:
            return self.message_history.copy()
        
        return [msg for msg in self.message_history if msg.round_number == round_number]
    
    def send_model(
        self,
        sender_id: int,
        receiver_id: int,
        model: nn.Module,
        round_number: int = -1
    ) -> bytes:
        return self.send_message(
            sender_id=sender_id,
            receiver_id=receiver_id,
            message_type='model_update',
            payload=model.state_dict(),
            round_number=round_number
        )
    
    def send_metrics(
        self,
        sender_id: int,
        receiver_id: int,
        metrics: Dict[str, float],
        round_number: int = -1
    ) -> bytes:
        return self.send_message(
            sender_id=sender_id,
            receiver_id=receiver_id,
            message_type='metrics',
            payload=metrics,
            round_number=round_number
        )
    
    def wait_for_message(
        self,
        receiver_id: int,
        message_type: Optional[str] = None,
        timeout: Optional[float] = None
    ) -> Optional[CommunicationMessage]:
        import time
        
        timeout = timeout or self.timeout
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            messages = self.peek_messages(receiver_id)
            
            if message_type:
                messages = [m for m in messages if m.message_type == message_type]
            
            if messages:
                message = messages[0]
                
                if receiver_id in self.message_queue:
                    idx = self.message_queue[receiver_id].index(message)
                    self.message_queue[receiver_id].pop(idx)
                
                return message
            
            time.sleep(0.1)
        
        return None
    
    def broadcast(
        self,
        sender_id: int,
        receiver_ids: List[int],
        message_type: str,
        payload: Any,
        round_number: int = -1
    ) -> Dict[int, bytes]:
        results = {}
        for receiver_id in receiver_ids:
            serialized = self.send_message(
                sender_id=sender_id,
                receiver_id=receiver_id,
                message_type=message_type,
                payload=payload,
                round_number=round_number
            )
            results[receiver_id] = serialized
        
        return results
