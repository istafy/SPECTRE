import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        x: [B, seq_len, d_model]
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return x

class EpochEncoderCNN(nn.Module):
    def __init__(self, in_channels=3, d_model=256):
        super().__init__()
        # Input shape: [Batch * win_len, in_channels, samples]
        # samples is e.g. 128 for 1 second at 128Hz
        
        self.conv_blocks = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, stride=2, padding=3), # 128 -> 64
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2), # 64 -> 32
            
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2), # 32 -> 16
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2), # 16 -> 8
            
            nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1), # 8 -> 8
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1) # 8 -> 1
        )
        
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, d_model),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

    def forward(self, x):
        """
        x: [B*W, C, L]
        """
        x = self.conv_blocks(x)
        x = self.fc(x)
        return x

class SeizureClassifier(nn.Module):
    def __init__(self, in_channels=3, samples_per_epoch=128, d_model=256, nhead=8, num_layers=4, num_classes=2, dropout=0.1):
        super().__init__()
        
        self.epoch_encoder = EpochEncoderCNN(in_channels=in_channels, d_model=d_model)
        
        self.pos_encoder = PositionalEncoding(d_model=d_model, max_len=2000) # Support up to ~33 mins 
        
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=d_model*4, 
            dropout=dropout, 
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        """
        x: [B, W, C, L]
        where B is batch size, W is sequence length (in epochs), C is channels, L is samples per epoch.
        """
        B, W, C, L = x.shape
        x = x.reshape(B * W, C, L)
        
        # 1. Encode each epoch
        encoded_epochs = self.epoch_encoder(x) # [B*W, d_model]
        
        # 2. Reshape back to sequence
        encoded_seq = encoded_epochs.reshape(B, W, -1) # [B, W, d_model]
        
        # 3. Add positional encoding
        encoded_seq = self.pos_encoder(encoded_seq)
        
        # 4. Transformer Encoder
        transformer_out = self.transformer_encoder(encoded_seq) # [B, W, d_model]
        
        # 5. Classify every step in the sequence
        logits = self.classifier(transformer_out) # [B, W, num_classes]
        
        return logits
