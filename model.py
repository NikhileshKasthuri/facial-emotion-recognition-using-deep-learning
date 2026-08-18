import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import os
import torch.optim as optim

# DropPath (Stochastic Depth)
class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob
    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output

# Initial Conv Block
class InitialConvBlock(nn.Module):
    def __init__(self, in_channels=1, out_channels=64):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=7, stride=2, padding=3)
        self.norm = nn.LayerNorm(out_channels)
        self.act = nn.GELU()
    def forward(self, x):
        x = self.conv(x)
        x = x.permute(0, 2, 3, 1)  # (B, C, H, W) -> (B, H, W, C)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)  # (B, H, W, C) -> (B, C, H, W)
        x = self.act(x)
        return x

# ConvNeXt Block (with Layer Scale and Drop Path)
class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, layer_scale_init_value=1e-6, drop_path_prob=0.0):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pwconv1 = nn.Conv2d(dim, 4*dim, kernel_size=1)  # 4x channel expansion
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(4*dim, dim, kernel_size=1)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)
        self.drop_path = DropPath(drop_path_prob)
    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # (B, C, H, W) -> (B, H, W, C)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)  # (B, H, W, C) -> (B, C, H, W)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = self.gamma.view(1, -1, 1, 1) * x
        x = self.drop_path(x)
        return x + residual

# Squeeze-and-Excite Block with Channel Attention
class SqueezeExcite(nn.Module):
    def __init__(self, dim, reduction=4):
        super().__init__()
        self.fc1 = nn.Conv2d(dim, dim // reduction, 1)
        self.fc2 = nn.Conv2d(dim // reduction, dim, 1)
        # Channel attention
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, dim, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        # Spatial attention
        s = F.adaptive_avg_pool2d(x, 1)
        s = F.relu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s))
        # Channel attention
        c = self.channel_attention(x)
        return x * s * c

# Self-Attention Module (Multi-head)
class SelfAttention(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        assert self.head_dim * heads == dim, "dim must be divisible by heads"
        
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.attention_maps = None
        
    def forward(self, x):
        B, C, H, W = x.shape
        x_flat = x.view(B, C, -1).transpose(1, 2)  # (B, HW, C)
        
        # Generate Q, K, V
        qkv = self.qkv(x_flat)  # (B, HW, 3*C)
        qkv = qkv.reshape(B, H*W, 3, self.heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, heads, HW, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]  # Each is (B, heads, HW, head_dim)
        
        # Scaled dot-product attention
        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale  # (B, heads, HW, HW)
        attn = attn.softmax(dim=-1)
        
        # Store attention maps for auxiliary loss
        self.attention_maps = attn.mean(dim=1)  # Average over heads
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, H*W, C)  # (B, HW, C)
        x = self.proj(x)
        
        # Reshape back to original dimensions
        x = x.transpose(1, 2).view(B, C, H, W)
        return x
        
    def get_attention_maps(self):
        return self.attention_maps

# Dual Pooling
class DualGlobalPool(nn.Module):
    def forward(self, x):
        avg = F.adaptive_avg_pool2d(x, 1)
        maxp = F.adaptive_max_pool2d(x, 1)
        return torch.cat([avg, maxp], dim=1)

# Emotion-Specific Attention
class EmotionAttention(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
    def forward(self, x):
        attn = torch.sigmoid(self.fc(x))
        return x * attn

# Spatial Transformer Network
class SpatialTransformer(nn.Module):
    def __init__(self, in_channels=1):
        super().__init__()
        # Localization network
        self.localization = nn.Sequential(
            nn.Conv2d(in_channels, 8, kernel_size=7),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True),
            nn.Conv2d(8, 10, kernel_size=5),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True)
        )
        
        # Regressor for the 3 * 2 affine matrix
        self.fc_loc = nn.Sequential(
            nn.Linear(10 * 8 * 8, 32),
            nn.ReLU(True),
            nn.Linear(32, 6)
        )
        
        # Initialize the weights/bias with identity transformation
        self.fc_loc[2].weight.data.zero_()
        self.fc_loc[2].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))
        
    def forward(self, x):
        # Spatial transformer network forward function
        xs = self.localization(x)
        xs = xs.view(-1, 10 * 8 * 8)
        theta = self.fc_loc(xs)
        theta = theta.view(-1, 2, 3)
        
        grid = F.affine_grid(theta, x.size(), align_corners=True)
        x = F.grid_sample(x, grid, align_corners=True)
        return x

# Auxiliary Attention Loss
class AuxiliaryAttentionLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        
    def forward(self, attention_maps):
        """
        Compute auxiliary attention loss to encourage diverse and focused attention patterns
        Args:
            attention_maps: List of attention maps from different stages [B, H*W, H*W]
        """
        total_loss = 0.0
        
        for attn_map in attention_maps:
            # Normalize attention maps
            attn_map = F.normalize(attn_map, dim=-1)
            
            # Compute similarity matrix
            similarity = torch.matmul(attn_map, attn_map.transpose(-2, -1)) / self.temperature
            
            # Remove self-similarity
            mask = torch.eye(similarity.size(-1), device=similarity.device)
            similarity = similarity * (1 - mask)
            
            # Compute entropy loss to encourage diverse attention
            probs = F.softmax(similarity, dim=-1)
            entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
            entropy_loss = -torch.mean(entropy)  # Negative because we want to maximize entropy
            
            # Compute sparsity loss to encourage focused attention
            sparsity_loss = torch.mean(torch.sum(probs * (1 - probs), dim=-1))
            
            # Combine losses
            stage_loss = entropy_loss + sparsity_loss
            total_loss += stage_loss
            
        return total_loss / len(attention_maps)

# Main Model
class HybridFERModel(nn.Module):
    def __init__(self, num_classes=7, layer_scale_init_value=1e-6, drop_path_prob=0.1):
        super().__init__()
        # Input Enrichment is handled in data.py with HistogramEqualization
        
        # Spatial Transformer Network
        self.stn = SpatialTransformer(in_channels=1)
        
        # Initial Conv Block
        self.init_conv = InitialConvBlock(1, 64)
        
        # Stage 1
        self.stage1_blocks = nn.Sequential(*[ConvNeXtBlock(64, layer_scale_init_value, drop_path_prob) for _ in range(2)])
        self.se1 = SqueezeExcite(64)
        self.attn1 = SelfAttention(64)
        self.down1 = nn.Conv2d(64, 128, 2, stride=2)
        
        # Stage 2
        self.norm2 = nn.LayerNorm(128)
        self.stage2_blocks = nn.Sequential(*[ConvNeXtBlock(128, layer_scale_init_value, drop_path_prob) for _ in range(3)])
        self.attn2 = SelfAttention(128)
        self.se2 = SqueezeExcite(128)
        self.down2 = nn.Conv2d(128, 256, 2, stride=2)
        
        # Stage 3
        self.norm3 = nn.LayerNorm(256)
        self.stage3_blocks = nn.Sequential(*[ConvNeXtBlock(256, layer_scale_init_value, drop_path_prob) for _ in range(4)])
        self.attn3 = SelfAttention(256)
        self.se3 = SqueezeExcite(256)
        
        # Global Feature Processing
        self.pool = DualGlobalPool()
        
        # Feature Processing & Classification
        self.attn_final = EmotionAttention(512, 512)  # 512 because of dual pooling (256*2)
        self.classifier = nn.Linear(512, num_classes)
        
        # Auxiliary Attention Loss
        self.aux_loss = AuxiliaryAttentionLoss(temperature=0.07)
        
    def forward(self, x):
        # Apply Spatial Transformer Network
        x = self.stn(x)
        
        # Initial Conv
        x = self.init_conv(x)
        
        # Stage 1
        skip1 = x
        x = self.stage1_blocks(x)
        x = self.se1(x)
        x = self.attn1(x)
        x = x + skip1
        x = self.down1(x)
        
        # Stage 2
        x = x.permute(0, 2, 3, 1)
        x = self.norm2(x)
        x = x.permute(0, 3, 1, 2)
        skip2 = x
        x = self.stage2_blocks(x)
        x = self.attn2(x)
        x = self.se2(x)
        x = x + skip2
        x = self.down2(x)
        
        # Stage 3
        x = x.permute(0, 2, 3, 1)
        x = self.norm3(x)
        x = x.permute(0, 3, 1, 2)
        skip3 = x
        x = self.stage3_blocks(x)
        x = self.attn3(x)
        x = self.se3(x)
        x = x + skip3
        
        # Global Feature Processing
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        
        # Feature Processing & Classification
        x = self.attn_final(x)
        out = self.classifier(x)
        
        # Get attention maps from all stages
        attention_maps = []
        for attn_module in [self.attn1, self.attn2, self.attn3]:
            attn_maps = attn_module.get_attention_maps()
            if attn_maps is not None:
                attention_maps.append(attn_maps)
        
        # Compute auxiliary loss if we have attention maps
        aux_loss = self.aux_loss(attention_maps) if attention_maps else torch.tensor(0.0, device=x.device)
        
        return out, aux_loss
