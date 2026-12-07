"""Particle Transformer model for pre-training on particle physics data."""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class EmbeddingType(Enum):
    """Type of particle embedding strategy."""
    CONCAT = "concat"  # Independent projections, then concatenate
    JOINT = "joint"    # Joint MLP over all features


class MaskContinuous(Enum):
    """How masked particles' continuous features (pt, eta, phi) are corrupted."""
    NOISE = "noise"  # Add Gaussian noise with std ``mask_continuous_std``
    CONSTANT = "constant"  # Replace with ``mask_{pt,eta,phi}_value``


class PhiEncoding(Enum):
    """How to encode the phi (azimuthal angle) feature."""
    RAW = "raw"        # Use phi directly (normalized to [-1, 1])
    SINCOS = "sincos"  # Use sin(phi) and cos(phi) separately
    NONE = "none"      # phi excluded from embedding; used with AttentionBiasTransformer


@dataclass
class ParticleConfig:
    """Configuration for the Particle Transformer model."""
    
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 1024
    dropout: float = 0.1
    max_particles: int = 100
    n_particle_types: int = 16  # 0-14 for particles, 15 for unknown/padding
    mask_prob: float = 0.15
    mask_continuous: MaskContinuous = MaskContinuous.NOISE
    mask_continuous_std: float = 0.1  # Noise std (raw units) when mask_continuous=NOISE
    # Replacement values (raw units) when mask_continuous=CONSTANT
    mask_pt_value: float = 0.0
    mask_eta_value: float = 0.0
    mask_phi_value: float = 0.0
    pt_range: Tuple[float, float] = (0.0, 1000.0)  # pt is always positive
    eta_range: Tuple[float, float] = (-5.0, 5.0)   # eta can be +/-
    phi_range: Tuple[float, float] = (-3.14159, 3.14159)  # phi in [-π, π] (normalized to [-1, 1])
    # Embedding configuration
    embedding_type: EmbeddingType = EmbeddingType.JOINT
    phi_encoding: PhiEncoding = PhiEncoding.RAW  # How to encode phi: "raw", "sincos", or "none"
    id_embed_dim: int = 32  # Dimension for particle ID embedding (used in JOINT mode)
    embed_hidden_dim: int = 128  # Hidden dimension for embedding MLP (used in JOINT mode)
    angular_attention_bias: bool = False  # Use AttentionBiasTransformer with pairwise angular bias
    bias_hidden_dim: int = 32  # Hidden dim for angular attention bias MLP
    # Event label prediction (0 = disabled)
    n_event_types: int = 0
    event_label_mask_prob: float = 0.15


class ConcatEmbedding(nn.Module):
    """
    Embed particle features by projecting each feature independently, then concatenating.
    
    Each feature (pt, eta, phi, id) is projected to d_model/4 dimensions independently,
    then concatenated to form the final d_model-dimensional embedding.
    
    Architecture (RAW phi):
        pt  → Linear(1, d_model//4)  ─┐
        eta → Linear(1, d_model//4)  ─┼─→ concat → (d_model,)
        phi → Linear(1, d_model//4)  ─┤
        id  → Embedding(d_model//4)  ─┘
    
    Architecture (SINCOS phi):
        pt      → Linear(1, d_model//4)  ─┐
        eta     → Linear(1, d_model//4)  ─┼─→ concat → (d_model,)
        sin/cos → Linear(2, d_model//4)  ─┤
        id      → Embedding(d_model//4)  ─┘
    """
    
    def __init__(self, config: ParticleConfig) -> None:
        super().__init__()
        self.config = config

        if config.phi_encoding == PhiEncoding.NONE:
            # Three projections: pt, eta, particle_id
            feature_dim = config.d_model // 3
            self.pt_proj = nn.Linear(1, feature_dim)
            self.eta_proj = nn.Linear(1, feature_dim)
            # particle_id embedding absorbs rounding remainder
            id_dim = config.d_model - 2 * feature_dim
            self.particle_id_embedding = nn.Embedding(config.n_particle_types, id_dim)
        else:
            feature_dim = config.d_model // 4
            self.pt_proj = nn.Linear(1, feature_dim)
            self.eta_proj = nn.Linear(1, feature_dim)
            # Phi projection depends on encoding type
            if config.phi_encoding == PhiEncoding.SINCOS:
                self.phi_proj = nn.Linear(2, feature_dim)  # sin(phi), cos(phi)
            else:
                self.phi_proj = nn.Linear(1, feature_dim)  # raw phi
            self.particle_id_embedding = nn.Embedding(config.n_particle_types, feature_dim)
    
    def forward(
        self, pt_norm: Tensor, eta_norm: Tensor, phi_processed: Tensor, particle_id: Tensor
    ) -> Tensor:
        """
        Embed particles by projecting features independently and concatenating.
        
        Args:
            pt_norm: Normalized pT in [0, 1] (batch, seq)
            eta_norm: Normalized eta in [-1, 1] (batch, seq)
            phi_processed: For RAW encoding: normalized phi in [-1, 1].
                          For SINCOS encoding: raw phi in radians.
            particle_id: Particle type IDs (batch, seq)
        
        Returns:
            Particle embeddings of shape (batch, seq, d_model)
        """
        pt_emb = self.pt_proj(pt_norm.unsqueeze(-1))
        eta_emb = self.eta_proj(eta_norm.unsqueeze(-1))
        pid_emb = self.particle_id_embedding(particle_id)

        if self.config.phi_encoding == PhiEncoding.NONE:
            return torch.cat([pt_emb, eta_emb, pid_emb], dim=-1)

        # Encode phi based on config
        if self.config.phi_encoding == PhiEncoding.SINCOS:
            # Compute sin(phi) and cos(phi) from raw phi
            sin_phi = torch.sin(phi_processed)
            cos_phi = torch.cos(phi_processed)
            phi_features = torch.stack([sin_phi, cos_phi], dim=-1)  # (batch, seq, 2)
            phi_emb = self.phi_proj(phi_features)
        else:
            # phi_processed is already normalized to [-1, 1]
            phi_emb = self.phi_proj(phi_processed.unsqueeze(-1))

        return torch.cat([pt_emb, eta_emb, phi_emb, pid_emb], dim=-1)


class JointEmbedding(nn.Module):
    """
    Embed particle features jointly through an MLP (Particle Transformer style).
    
    All features are fed together into an MLP, allowing the network to learn
    cross-feature interactions during the embedding stage.
    
    Architecture (RAW phi):
        [pt, eta, phi, id_emb] → Linear → GELU → Linear → (d_model,)
        Input dim: 3 + id_embed_dim
    
    Architecture (SINCOS phi):
        [pt, eta, sin(phi), cos(phi), id_emb] → Linear → GELU → Linear → (d_model,)
        Input dim: 4 + id_embed_dim
    
    Reference:
        Qu & Gouskos, "Particle Transformer for Jet Tagging" (2022)
    """
    
    def __init__(self, config: ParticleConfig) -> None:
        super().__init__()
        self.config = config
        
        self.particle_id_embedding = nn.Embedding(
            config.n_particle_types, config.id_embed_dim
        )
        
        # Input dimension depends on phi encoding
        # RAW: pt, eta, phi (3 features)
        # SINCOS: pt, eta, sin(phi), cos(phi) (4 features)
        # NONE: pt, eta (2 features)
        if config.phi_encoding == PhiEncoding.SINCOS:
            n_continuous = 4  # pt, eta, sin(phi), cos(phi)
        elif config.phi_encoding == PhiEncoding.NONE:
            n_continuous = 2  # pt, eta only
        else:
            n_continuous = 3  # pt, eta, phi
        
        input_dim = n_continuous + config.id_embed_dim
        
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, config.embed_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.embed_hidden_dim, config.d_model),
            nn.Dropout(config.dropout),
        )
    
    def forward(
        self, pt_norm: Tensor, eta_norm: Tensor, phi_processed: Tensor, particle_id: Tensor
    ) -> Tensor:
        """
        Embed particles by jointly processing all features through an MLP.
        
        Args:
            pt_norm: Normalized pT in [0, 1] (batch, seq)
            eta_norm: Normalized eta in [-1, 1] (batch, seq)
            phi_processed: For RAW encoding: normalized phi in [-1, 1].
                          For SINCOS encoding: raw phi in radians.
            particle_id: Particle type IDs (batch, seq)
        
        Returns:
            Particle embeddings of shape (batch, seq, d_model)
        """
        # Build continuous features based on phi encoding
        if self.config.phi_encoding == PhiEncoding.SINCOS:
            # Compute sin(phi) and cos(phi) from raw phi
            sin_phi = torch.sin(phi_processed)
            cos_phi = torch.cos(phi_processed)
            continuous = torch.stack([pt_norm, eta_norm, sin_phi, cos_phi], dim=-1)
        elif self.config.phi_encoding == PhiEncoding.NONE:
            # phi excluded from embedding
            continuous = torch.stack([pt_norm, eta_norm], dim=-1)
        else:
            # phi_processed is already normalized to [-1, 1]
            continuous = torch.stack([pt_norm, eta_norm, phi_processed], dim=-1)
        
        # Get particle ID embedding: (batch, seq, id_embed_dim)
        id_emb = self.particle_id_embedding(particle_id)
        
        # Concatenate and project: (batch, seq, d_model)
        x = torch.cat([continuous, id_emb], dim=-1)
        out: Tensor = self.mlp(x)
        return out

class AngularAttentionBias(nn.Module):
    """Compute pairwise angular attention bias from eta/phi coordinates.

    Produces a learned (batch, n_heads, seq, seq) bias tensor from the
    pairwise delta_eta, delta_phi, delta_R features via a shallow MLP.
    The output layer is initialized near zero so the bias starts negligible.
    """

    def __init__(self, n_heads: int, bias_hidden_dim: int = 32) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(4, bias_hidden_dim),  # delta_eta, sin_dphi, cos_dphi, delta_R
            nn.GELU(),
            nn.Linear(bias_hidden_dim, n_heads),
        )
        # Small initialization so bias starts near zero
        out_layer = self.mlp[-1]
        assert isinstance(out_layer, nn.Linear)
        nn.init.normal_(out_layer.weight, std=0.01)
        nn.init.zeros_(out_layer.bias)

    def forward(self, eta: Tensor, phi: Tensor) -> Tensor:
        """
        Args:
            eta: Physical pseudorapidity (batch, seq)
            phi: Azimuthal angle in radians, wrapped to [-π, π] (batch, seq)

        Returns:
            Attention bias of shape (batch, n_heads, seq, seq)
        """
        sin_phi = torch.sin(phi)
        cos_phi = torch.cos(phi)
        delta_eta = eta.unsqueeze(2) - eta.unsqueeze(1)
        # Angle-subtraction identities — exact, no modular arithmetic
        sin_dphi = (sin_phi.unsqueeze(2) * cos_phi.unsqueeze(1)
                    - cos_phi.unsqueeze(2) * sin_phi.unsqueeze(1))
        cos_dphi = (cos_phi.unsqueeze(2) * cos_phi.unsqueeze(1)
                    + sin_phi.unsqueeze(2) * sin_phi.unsqueeze(1))
        delta_phi = torch.atan2(sin_dphi, cos_dphi)              # exact Δφ in (-π, π]
        delta_R = torch.sqrt(delta_eta ** 2 + delta_phi ** 2 + 1e-8)
        features = torch.stack([delta_eta, sin_dphi, cos_dphi, delta_R], dim=-1)
        bias: Tensor = self.mlp(features)                          # (batch, seq, seq, n_heads)
        return bias.permute(0, 3, 1, 2)                           # (batch, n_heads, seq, seq)


class _BiasedTransformerEncoderLayer(nn.TransformerEncoderLayer):
    """TransformerEncoderLayer that accepts an additive attention bias."""

    # The second positional argument is an additive attention bias rather than
    # the parent's src_mask, so the signature deliberately differs.
    def forward(  # type: ignore[override]
        self,
        src: Tensor,
        attn_bias: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        **kwargs: Any,
    ) -> Tensor:
        """
        Args:
            src: (batch, seq, d_model)
            attn_bias: (batch, n_heads, seq, seq) or None
            src_key_padding_mask: (batch, seq) bool mask (True = padding)
        """
        batch, seq, _ = src.shape

        # Reshape bias to (batch*n_heads, seq, seq) for MultiheadAttention
        attn_mask = None
        if attn_bias is not None:
            n_heads = attn_bias.shape[1]
            attn_mask = attn_bias.reshape(batch * n_heads, seq, seq)

        # Self-attention sub-block (manually mirrors TransformerEncoderLayer internals)
        if self.norm_first:
            x = src
            x = x + self._sa_block(self.norm1(x), attn_mask, src_key_padding_mask)
            x = x + self._ff_block(self.norm2(x))
        else:
            x = self.norm1(src + self._sa_block(src, attn_mask, src_key_padding_mask))
            x = self.norm2(x + self._ff_block(x))
        return x

    def _sa_block(
        self,
        x: Tensor,
        attn_mask: Optional[Tensor],
        key_padding_mask: Optional[Tensor],
        is_causal: bool = False,
    ) -> Tensor:
        # Convert bool padding mask to additive float mask to match attn_mask type
        # and avoid the PyTorch type-mismatch deprecation warning.
        float_key_padding_mask: Optional[Tensor] = None
        if key_padding_mask is not None:
            float_key_padding_mask = torch.zeros_like(key_padding_mask, dtype=x.dtype)
            float_key_padding_mask = float_key_padding_mask.masked_fill(
                key_padding_mask, float('-inf')
            )
        x, _ = self.self_attn(
            x, x, x,
            attn_mask=attn_mask,
            key_padding_mask=float_key_padding_mask,
            need_weights=False,
        )
        out: Tensor = self.dropout1(x)
        return out


class _BiasedTransformerEncoder(nn.Module):
    """Stack of _BiasedTransformerEncoderLayer that threads an attention bias through."""

    def __init__(self, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers

    def forward(
        self,
        src: Tensor,
        attn_bias: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        x = src
        for layer in self.layers:
            x = layer(x, attn_bias=attn_bias, src_key_padding_mask=src_key_padding_mask)
        return x


class ParticleTransformer(nn.Module):
    """Transformer model for particle physics pre-training."""
    
    def __init__(self, config: ParticleConfig) -> None:
        super().__init__()
        self.config = config
        
        # Select embedding strategy
        self.embedding: nn.Module
        if config.embedding_type == EmbeddingType.CONCAT:
            self.embedding = ConcatEmbedding(config)
        else:  # JOINT (default)
            self.embedding = JointEmbedding(config)
        
        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_ff,
            dropout=config.dropout,
            batch_first=True
        )
        self.transformer: nn.Module = nn.TransformerEncoder(
            encoder_layer, num_layers=config.n_layers
        )
        
        # Prediction heads
        self.pt_head = nn.Linear(config.d_model, 1)
        self.eta_head = nn.Linear(config.d_model, 1)
        self.phi_head = nn.Linear(config.d_model, 1)
        self.particle_id_head = nn.Linear(config.d_model, config.n_particle_types)

        # Event-level label head (optional)
        if config.n_event_types > 0:
            self.event_label_head: Optional[nn.Linear] = nn.Linear(
                config.d_model, config.n_event_types
            )
        else:
            self.event_label_head = None
    
    def _normalize_features(
        self, pt: Tensor, eta: Tensor, phi: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Normalize continuous features to standard ranges.
        
        Args:
            pt: Raw pT values (batch, seq)
            eta: Raw eta values (batch, seq)  
            phi: Raw phi values in radians (batch, seq)
        
        Returns:
            Tuple of (pt_norm, eta_norm, phi_processed):
            - pt_norm: pT normalized to [0, 1]
            - eta_norm: eta normalized to [-1, 1]
            - phi_processed: For RAW encoding, phi normalized to [-1, 1].
                            For SINCOS encoding, raw phi (embedding computes sin/cos).
        """
        import math
        
        pt_norm = (pt - self.config.pt_range[0]) / (self.config.pt_range[1] - self.config.pt_range[0])
        eta_norm = 2 * (eta - self.config.eta_range[0]) / (self.config.eta_range[1] - self.config.eta_range[0]) - 1
        
        # Wrap phi to [-π, π] to handle values outside the standard range
        # This ensures phi and phi + 2πn produce the same result for both encodings
        phi_wrapped = torch.remainder(phi + math.pi, 2 * math.pi) - math.pi
        
        if self.config.phi_encoding == PhiEncoding.RAW:
            # Normalize wrapped phi to [-1, 1] for RAW encoding
            phi_processed = 2 * (phi_wrapped - self.config.phi_range[0]) / (self.config.phi_range[1] - self.config.phi_range[0]) - 1
        elif self.config.phi_encoding == PhiEncoding.SINCOS:
            # For SINCOS, pass wrapped phi - embedding layer computes sin/cos
            phi_processed = phi_wrapped
        else:  # NONE
            # Pass raw wrapped radians; embedding ignores phi, bias uses it
            phi_processed = phi_wrapped
        
        return pt_norm, eta_norm, phi_processed
    
    def forward(
        self, 
        pt: Tensor, 
        eta: Tensor, 
        phi: Tensor, 
        particle_id: Tensor,
        padding_mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """
        Forward pass of the model.
        
        Args:
            pt: Transverse momentum (batch, seq)
            eta: Pseudorapidity (batch, seq)
            phi: Azimuthal angle (batch, seq)
            particle_id: Particle type IDs (batch, seq)
            padding_mask: Boolean mask where True indicates padding (batch, seq).
                         If None, no masking is applied.
        
        Returns:
            Dictionary with predictions and hidden states.
        """
        # Normalize features
        pt_norm, eta_norm, phi_norm = self._normalize_features(pt, eta, phi)
        
        # Create embeddings
        embeddings = self.embedding(pt_norm, eta_norm, phi_norm, particle_id)
        
        # Apply transformer with optional padding mask
        # PyTorch transformer expects src_key_padding_mask where True = ignore
        hidden_states = self.transformer(embeddings, src_key_padding_mask=padding_mask)
        
        # Generate predictions
        predictions: Dict[str, Tensor] = {
            'pt': self.pt_head(hidden_states).squeeze(-1),
            'eta': self.eta_head(hidden_states).squeeze(-1),
            'phi': self.phi_head(hidden_states).squeeze(-1),
            'particle_id': self.particle_id_head(hidden_states),
            'hidden_states': hidden_states,
        }

        # Event-level label prediction via mean-pooling over real particles
        if self.event_label_head is not None:
            # real_mask: True for real particles (invert padding_mask)
            if padding_mask is not None:
                real_mask = ~padding_mask  # (batch, seq), True = real
            else:
                real_mask = torch.ones(
                    hidden_states.shape[:2], dtype=torch.bool, device=hidden_states.device
                )
            # Mean-pool: sum over real positions, divide by count
            real_mask_f = real_mask.unsqueeze(-1).float()  # (batch, seq, 1)
            event_emb = (hidden_states * real_mask_f).sum(dim=1) / real_mask_f.sum(dim=1).clamp(min=1)
            predictions['event_label'] = self.event_label_head(event_emb)  # (batch, n_event_types)

        return predictions
    
    @staticmethod
    def _draw_mask_randoms(
        batch_size: int,
        seq_len: int,
        device: torch.device,
        event_index: Optional[Tensor] = None,
        mask_seed: int = 0,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Draw the random numbers used for masking.

        Args:
            batch_size: Number of events in the batch.
            seq_len: Number of particle slots per event.
            device: Device for the returned tensors.
            event_index: Optional (batch,) global event indices. If given, each
                event's values come from a generator seeded by
                ``(mask_seed, event_index)``, so an event always gets the same
                values regardless of epoch or batch composition. If None, values
                come from the global torch RNG.
            mask_seed: Base seed for the per-event generators.

        Returns:
            Tuple of ``u_particle`` (batch, seq) uniforms for particle masking,
            ``noise`` (3, batch, seq) standard normals for pt/eta/phi, and
            ``u_event`` (batch,) uniforms for event label masking.
        """
        if event_index is None:
            return (
                torch.rand(batch_size, seq_len, device=device),
                torch.randn(3, batch_size, seq_len, device=device),
                torch.rand(batch_size, device=device),
            )

        u_particle = torch.empty(batch_size, seq_len)
        noise = torch.empty(3, batch_size, seq_len)
        u_event = torch.empty(batch_size)
        for i, idx in enumerate(event_index.detach().cpu().tolist()):
            gen = torch.Generator().manual_seed(int(mask_seed) * 1_000_003 + int(idx))
            u_particle[i] = torch.rand(seq_len, generator=gen)
            noise[:, i] = torch.randn(3, seq_len, generator=gen)
            u_event[i] = torch.rand(1, generator=gen)
        return u_particle.to(device), noise.to(device), u_event.to(device)

    def create_masks(
        self,
        pt: Tensor,
        eta: Tensor,
        phi: Tensor,
        particle_id: Tensor,
        padding_mask: Optional[Tensor] = None,
        mask_prob: Optional[float] = None,
        event_label: Optional[Tensor] = None,
        event_label_mask_prob: Optional[float] = None,
        event_index: Optional[Tensor] = None,
        mask_seed: int = 0,
    ) -> Tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        """
        Create masks for pre-training.

        Only real particles (non-padding) are masked. Padded positions are never
        masked and never contribute to the loss.

        Args:
            pt, eta, phi, particle_id: Input tensors (batch, seq)
            padding_mask: Boolean mask where True indicates padding positions.
                         If None, all positions are treated as real particles.
            mask_prob: Probability of masking each real particle.
            event_label: Optional (batch,) event labels for event label masking.
            event_label_mask_prob: Probability of masking each event label.
            event_index: Optional (batch,) global event indices. If given, masks
                and noise are deterministic per event (see ``_draw_mask_randoms``).
            mask_seed: Base seed for deterministic masks.

        Returns:
            Tuple of (masked_inputs, mask_targets) dictionaries.
        """
        if mask_prob is None:
            mask_prob = self.config.mask_prob

        batch_size, seq_len = pt.shape
        device = pt.device

        u_particle, noise, u_event = self._draw_mask_randoms(
            batch_size, seq_len, device, event_index=event_index, mask_seed=mask_seed
        )

        # Mask only real particles, never padding (padding_mask: True = padding)
        prediction_mask = u_particle < mask_prob
        if padding_mask is not None:
            prediction_mask = prediction_mask & (~padding_mask)

        # Corrupt continuous features (add noise or set to constants) and replace
        # IDs with the mask token (last ID) at masked positions
        if self.config.mask_continuous == MaskContinuous.CONSTANT:
            corrupted_pt = torch.full_like(pt, self.config.mask_pt_value)
            corrupted_eta = torch.full_like(eta, self.config.mask_eta_value)
            corrupted_phi = torch.full_like(phi, self.config.mask_phi_value)
        else:
            std = self.config.mask_continuous_std
            corrupted_pt = pt + std * noise[0]
            corrupted_eta = eta + std * noise[1]
            corrupted_phi = phi + std * noise[2]
        masked_pt = torch.where(prediction_mask, corrupted_pt, pt)
        masked_eta = torch.where(prediction_mask, corrupted_eta, eta)
        masked_phi = torch.where(prediction_mask, corrupted_phi, phi)
        masked_particle_id = torch.where(
            prediction_mask,
            torch.full_like(particle_id, self.config.n_particle_types - 1),
            particle_id,
        )

        masked_inputs = {
            'pt': masked_pt,
            'eta': masked_eta,
            'phi': masked_phi,
            'particle_id': masked_particle_id,
        }

        mask_targets: Dict[str, Tensor] = {
            'pt': pt,
            'eta': eta,
            'phi': phi,
            'particle_id': particle_id,
            'mask': prediction_mask,  # Only True for real particles that are masked
        }

        # Event label masking (event-level)
        if event_label is not None and self.event_label_head is not None:
            if event_label_mask_prob is None:
                event_label_mask_prob = self.config.event_label_mask_prob
            # Randomly select events to mask; exclude events with unknown label (-1)
            random_event_mask = u_event < event_label_mask_prob
            event_label_prediction_mask = random_event_mask & (event_label != -1)
            mask_targets['event_label'] = event_label
            mask_targets['event_label_mask'] = event_label_prediction_mask

        return masked_inputs, mask_targets
    
    def compute_loss(
        self, 
        predictions: Dict[str, Tensor], 
        targets: Dict[str, Tensor]
    ) -> Dict[str, Tensor]:
        """
        Compute pre-training loss.
        
        Loss is only computed on masked positions (real particles that were masked).
        Continuous targets (pt, eta, phi) are normalized to match the scale of 
        model predictions, ensuring balanced loss contributions.
        
        Args:
            predictions: Model predictions dictionary.
            targets: Target values dictionary with 'mask' indicating positions to predict.
        
        Returns:
            Dictionary of loss values, plus the non-differentiable metric
            ``particle_id_acc`` (ID accuracy on masked particles). Only the
            ``*_loss`` terms contribute to ``total_loss``.
        """
        mask = targets['mask']
        device = predictions['pt'].device
        
        if mask.sum() > 0:
            # Normalize targets to match prediction scale
            pt_norm, eta_norm, phi_norm = self._normalize_features(
                targets['pt'], targets['eta'], targets['phi']
            )
            
            pt_loss = F.mse_loss(predictions['pt'][mask], pt_norm[mask])
            eta_loss = F.mse_loss(predictions['eta'][mask], eta_norm[mask])
            phi_loss = F.mse_loss(predictions['phi'][mask], phi_norm[mask])
            particle_id_loss = F.cross_entropy(
                predictions['particle_id'][mask], 
                targets['particle_id'][mask]
            )
            with torch.no_grad():
                particle_id_acc = (
                    predictions['particle_id'][mask].argmax(dim=-1)
                    == targets['particle_id'][mask]
                ).float().mean()
        else:
            pt_loss = torch.tensor(0.0, device=device)
            eta_loss = torch.tensor(0.0, device=device)
            phi_loss = torch.tensor(0.0, device=device)
            particle_id_loss = torch.tensor(0.0, device=device)
            particle_id_acc = torch.tensor(0.0, device=device)

        total_loss = pt_loss + eta_loss + phi_loss + particle_id_loss

        losses = {
            'total_loss': total_loss,
            'pt_loss': pt_loss,
            'eta_loss': eta_loss,
            'phi_loss': phi_loss,
            'particle_id_loss': particle_id_loss,
            'particle_id_acc': particle_id_acc,
        }

        # Event label loss (event-level cross-entropy on masked events)
        if 'event_label' in predictions and 'event_label' in targets and 'event_label_mask' in targets:
            event_label_mask = targets['event_label_mask']  # (batch,)
            if event_label_mask.sum() > 0:
                event_label_loss = F.cross_entropy(
                    predictions['event_label'][event_label_mask],
                    targets['event_label'][event_label_mask],
                )
            else:
                event_label_loss = torch.tensor(0.0, device=device)
            losses['event_label_loss'] = event_label_loss
            losses['total_loss'] = total_loss + event_label_loss

        return losses


class AttentionBiasTransformer(ParticleTransformer):
    """ParticleTransformer variant with phi-translation-invariant attention bias.

    Removes phi from the particle embedding (requires ``phi_encoding=NONE``) and
    instead injects a pairwise angular bias computed from (delta_eta, delta_phi,
    delta_R) into every attention layer.  The embedding + bias combination is
    phi-translation invariant: shifting all phis by a constant leaves the hidden
    states unchanged.
    """

    def __init__(self, config: ParticleConfig) -> None:
        if config.phi_encoding != PhiEncoding.NONE:
            raise ValueError(
                f"AttentionBiasTransformer requires phi_encoding=NONE to enforce "
                f"phi-translation invariance, got {config.phi_encoding}"
            )
        super().__init__(config)  # builds phi-free embedding when phi_encoding=NONE

        # Replace the standard transformer with the bias-aware version
        biased_layers = nn.ModuleList([
            _BiasedTransformerEncoderLayer(
                d_model=config.d_model,
                nhead=config.n_heads,
                dim_feedforward=config.d_ff,
                dropout=config.dropout,
                batch_first=True,
            )
            for _ in range(config.n_layers)
        ])
        self.transformer = _BiasedTransformerEncoder(biased_layers)

        self.angular_bias = AngularAttentionBias(config.n_heads, config.bias_hidden_dim)

    def forward(
        self,
        pt: Tensor,
        eta: Tensor,
        phi: Tensor,
        particle_id: Tensor,
        padding_mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        # Normalize features; phi_processed = wrapped radians (embedding ignores it)
        pt_norm, eta_norm, phi_processed = self._normalize_features(pt, eta, phi)

        # Build embeddings (phi excluded when phi_encoding=NONE)
        embeddings = self.embedding(pt_norm, eta_norm, phi_processed, particle_id)

        # Compute pairwise angular bias from physical eta and wrapped phi
        attn_bias = self.angular_bias(eta, phi_processed)

        # Run biased transformer
        hidden_states = self.transformer(
            embeddings,
            attn_bias=attn_bias,
            src_key_padding_mask=padding_mask,
        )

        return {
            'pt': self.pt_head(hidden_states).squeeze(-1),
            'eta': self.eta_head(hidden_states).squeeze(-1),
            'phi': self.phi_head(hidden_states).squeeze(-1),
            'particle_id': self.particle_id_head(hidden_states),
            'hidden_states': hidden_states,
        }
