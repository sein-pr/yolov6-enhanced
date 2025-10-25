#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
Convolutional Block Attention Module (CBAM)
Implementation based on "CBAM: Convolutional Block Attention Module" paper
Reference: https://arxiv.org/abs/1807.06521
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """
    Channel Attention Module
    Applies attention across the channel dimension using both average and max pooling.
    """
    def __init__(self, in_channels, reduction_ratio=16):
        """
        Args:
            in_channels (int): Number of input channels
            reduction_ratio (int): Reduction ratio for the MLP hidden layer
        """
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # Shared MLP (3-layer as per specification)
        hidden_channels = max(in_channels // reduction_ratio, 1)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, in_channels, 1, bias=False)
        )
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        """
        Forward pass for Channel Attention
        M_c(F) = σ(MLP(AvgPool(F)) + MLP(MaxPool(F)))
        
        Args:
            x (torch.Tensor): Input feature map [B, C, H, W]
            
        Returns:
            torch.Tensor: Channel attention map [B, C, 1, 1]
        """
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        attention = self.sigmoid(avg_out + max_out)
        return attention


class SpatialAttention(nn.Module):
    """
    Spatial Attention Module
    Applies attention across the spatial dimension using pooling along the channel axis.
    """
    def __init__(self, kernel_size=7):
        """
        Args:
            kernel_size (int): Size of the convolution kernel (default: 7x7)
        """
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'Kernel size must be 3 or 7'
        padding = (kernel_size - 1) // 2
        
        # 7x7 convolution as per specification
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        """
        Forward pass for Spatial Attention
        M_s(F') = σ(conv_7x7([AvgPool(F'); MaxPool(F')]))
        
        Args:
            x (torch.Tensor): Input feature map [B, C, H, W]
            
        Returns:
            torch.Tensor: Spatial attention map [B, 1, H, W]
        """
        # Apply average and max pooling along channel dimension
        avg_out = torch.mean(x, dim=1, keepdim=True)  # [B, 1, H, W]
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # [B, 1, H, W]
        
        # Concatenate along channel dimension
        concat = torch.cat([avg_out, max_out], dim=1)  # [B, 2, H, W]
        
        # Apply convolution and sigmoid
        attention = self.sigmoid(self.conv(concat))  # [B, 1, H, W]
        return attention


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module (CBAM)
    
    Sequentially applies channel attention and spatial attention to refine feature maps.
    This implementation follows the specification for tomato leaf disease detection:
    - Channel Attention: Uses 3-layer MLP with global average and max pooling
    - Spatial Attention: Uses 7x7 convolution after channel-wise pooling
    
    Reference: Wang et al. (2024) - Tomato Leaf Disease Detection
    """
    def __init__(self, in_channels, reduction_ratio=16, kernel_size=7):
        """
        Args:
            in_channels (int): Number of input channels
            reduction_ratio (int): Reduction ratio for channel attention MLP
            kernel_size (int): Kernel size for spatial attention convolution
        """
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def forward(self, x):
        """
        Forward pass of CBAM
        
        Process:
        1. Apply channel attention: F' = M_c(F) ⊗ F
        2. Apply spatial attention: F'' = M_s(F') ⊗ F'
        
        Args:
            x (torch.Tensor): Input feature map [B, C, H, W]
            
        Returns:
            torch.Tensor: Refined feature map [B, C, H, W]
        """
        # Channel attention
        x = x * self.channel_attention(x)
        
        # Spatial attention
        x = x * self.spatial_attention(x)
        
        return x

