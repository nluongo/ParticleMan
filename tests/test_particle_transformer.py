"""Test the Particle Transformer model."""

import tempfile
from pathlib import Path

import torch
import pytest

from particleman.models.particle_transformer import (
    ParticleTransformer,
    ParticleConfig,
    EmbeddingType,
    MaskContinuous,
    PhiEncoding,
    ConcatEmbedding,
    JointEmbedding,
)
from particleman.training.trainer import ParticleTrainer


class TestParticleConfig:
    """Test the ParticleConfig dataclass."""
    
    def test_default_config(self) -> None:
        """Test default configuration values."""
        config = ParticleConfig()
        
        assert config.d_model == 256
        assert config.n_heads == 8
        assert config.n_layers == 6
        assert config.d_ff == 1024
        assert config.dropout == 0.1
        assert config.max_particles == 100
        assert config.n_particle_types == 16
        assert config.mask_prob == 0.15
        assert config.mask_continuous_std == 0.1
        assert config.pt_range == (0.0, 1000.0)
        assert config.eta_range == (-5.0, 5.0)
        assert config.phi_range == (-3.14159, 3.14159)
        assert config.embedding_type == EmbeddingType.JOINT
    
    def test_custom_config(self) -> None:
        """Test custom configuration values."""
        config = ParticleConfig(
            d_model=128,
            n_heads=4,
            n_layers=3,
            max_particles=50
        )
        
        assert config.d_model == 128
        assert config.n_heads == 4
        assert config.n_layers == 3
        assert config.max_particles == 50
        # Check that other values remain default
        assert config.dropout == 0.1
        assert config.n_particle_types == 16

    def test_concat_embedding_config(self) -> None:
        """Test configuration with concat embedding."""
        config = ParticleConfig(
            embedding_type=EmbeddingType.CONCAT
        )
        assert config.embedding_type == EmbeddingType.CONCAT
    
    def test_joint_embedding_config(self) -> None:
        """Test configuration with joint embedding."""
        config = ParticleConfig(
            embedding_type=EmbeddingType.JOINT,
            id_embed_dim=64,
            embed_hidden_dim=256,
        )
        assert config.embedding_type == EmbeddingType.JOINT
        assert config.id_embed_dim == 64
        assert config.embed_hidden_dim == 256
    
    def test_phi_encoding_config(self) -> None:
        """Test configuration with different phi encodings."""
        # Default is RAW
        config_raw = ParticleConfig()
        assert config_raw.phi_encoding == PhiEncoding.RAW
        
        # SINCOS encoding
        config_sincos = ParticleConfig(phi_encoding=PhiEncoding.SINCOS)
        assert config_sincos.phi_encoding == PhiEncoding.SINCOS


class TestParticleTransformer:
    """Test the ParticleTransformer model."""
    
    @pytest.fixture
    def config(self) -> ParticleConfig:
        """Create a test configuration with joint embedding (default)."""
        return ParticleConfig(
            d_model=64,  # Small model for testing
            n_heads=4,
            n_layers=2,
            d_ff=128,
            max_particles=20,
            n_particle_types=5,
            embedding_type=EmbeddingType.JOINT,
        )
    
    @pytest.fixture
    def concat_config(self) -> ParticleConfig:
        """Create a test configuration with concat embedding."""
        return ParticleConfig(
            d_model=64,
            n_heads=4,
            n_layers=2,
            d_ff=128,
            max_particles=20,
            n_particle_types=5,
            embedding_type=EmbeddingType.CONCAT,
        )
    
    @pytest.fixture
    def model(self, config: ParticleConfig) -> ParticleTransformer:
        """Create a test model with joint embedding."""
        return ParticleTransformer(config)
    
    @pytest.fixture
    def concat_model(self, concat_config: ParticleConfig) -> ParticleTransformer:
        """Create a test model with concat embedding."""
        return ParticleTransformer(concat_config)
    
    @pytest.fixture
    def sample_data(self, config: ParticleConfig) -> dict:
        """Create sample particle data."""
        batch_size = 32
        seq_len = config.max_particles
        
        return {
            'pt': torch.rand(batch_size, seq_len) * 100,  # 0-100 GeV
            'eta': torch.randn(batch_size, seq_len) * 2,   # -4 to 4
            'phi': torch.rand(batch_size, seq_len) * 2 * 3.14159 - 3.14159,  # -pi to pi
            'particle_id': torch.randint(0, config.n_particle_types - 1, (batch_size, seq_len))
        }
    
    def test_model_initialization_joint(self, model: ParticleTransformer) -> None:
        """Test that the model with joint embedding initializes correctly."""
        assert isinstance(model, ParticleTransformer)
        assert hasattr(model, 'config')
        assert hasattr(model, 'embedding')
        assert isinstance(model.embedding, JointEmbedding)
        assert hasattr(model, 'transformer')
        assert hasattr(model, 'pt_head')
        assert hasattr(model, 'eta_head')
        assert hasattr(model, 'phi_head')
        assert hasattr(model, 'particle_id_head')
    
    def test_model_initialization_concat(self, concat_model: ParticleTransformer) -> None:
        """Test that the model with concat embedding initializes correctly."""
        assert isinstance(concat_model, ParticleTransformer)
        assert hasattr(concat_model, 'embedding')
        assert isinstance(concat_model.embedding, ConcatEmbedding)
    
    def test_forward_pass(self, model: ParticleTransformer, sample_data: dict) -> None:
        """Test the forward pass with joint embedding."""
        pt = sample_data['pt']
        eta = sample_data['eta']
        phi = sample_data['phi']
        particle_id = sample_data['particle_id']
        
        with torch.no_grad():
            predictions = model(pt, eta, phi, particle_id)
        
        # Check output structure
        assert isinstance(predictions, dict)
        assert 'pt' in predictions
        assert 'eta' in predictions
        assert 'phi' in predictions
        assert 'particle_id' in predictions
        assert 'hidden_states' in predictions
        
        # Check output shapes
        batch_size, seq_len = pt.shape
        assert predictions['pt'].shape == (batch_size, seq_len)
        assert predictions['eta'].shape == (batch_size, seq_len)
        assert predictions['phi'].shape == (batch_size, seq_len)
        assert predictions['particle_id'].shape == (batch_size, seq_len, model.config.n_particle_types)
        assert predictions['hidden_states'].shape == (batch_size, seq_len, model.config.d_model)
    
    def test_forward_pass_with_padding_mask(self, model: ParticleTransformer, sample_data: dict) -> None:
        """Test the forward pass with padding mask."""
        pt = sample_data['pt']
        eta = sample_data['eta']
        phi = sample_data['phi']
        particle_id = sample_data['particle_id']
        
        # Create padding mask
        batch_size, seq_len = pt.shape
        padding_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
        padding_mask[:, -5:] = True  # Last 5 positions are padding
        
        with torch.no_grad():
            predictions = model(pt, eta, phi, particle_id, padding_mask=padding_mask)
        
        # Check output shapes are unchanged
        assert predictions['pt'].shape == (batch_size, seq_len)
        assert predictions['hidden_states'].shape == (batch_size, seq_len, model.config.d_model)
    
    def test_forward_pass_sincos_phi(self, sample_data: dict) -> None:
        """Test the forward pass with sincos phi encoding."""
        # Create model with SINCOS phi encoding
        config = ParticleConfig(
            d_model=64,
            n_heads=4,
            n_layers=2,
            d_ff=128,
            max_particles=20,
            n_particle_types=5,
            phi_encoding=PhiEncoding.SINCOS,
        )
        model = ParticleTransformer(config)
        
        pt = sample_data['pt']
        eta = sample_data['eta']
        phi = sample_data['phi']
        particle_id = sample_data['particle_id']
        
        with torch.no_grad():
            predictions = model(pt, eta, phi, particle_id)
        
        # Check output shapes
        batch_size, seq_len = pt.shape
        assert predictions['pt'].shape == (batch_size, seq_len)
        assert predictions['hidden_states'].shape == (batch_size, seq_len, config.d_model)
    
    def test_sincos_handles_phi_wraparound(self) -> None:
        """Test that sincos encoding handles phi wraparound correctly."""
        config = ParticleConfig(
            d_model=64,
            n_heads=4,
            n_layers=2,
            n_particle_types=5,
            phi_encoding=PhiEncoding.SINCOS,
        )
        model = ParticleTransformer(config)
        model.eval()
        
        # Create two inputs where phi differs by 2*pi (should be equivalent)
        pt = torch.tensor([[10.0]])
        eta = torch.tensor([[0.0]])
        phi1 = torch.tensor([[0.1]])
        phi2 = torch.tensor([[0.1 + 2 * 3.14159]])  # Same physical angle
        particle_id = torch.tensor([[0]])
        
        with torch.no_grad():
            out1 = model(pt, eta, phi1, particle_id)
            out2 = model(pt, eta, phi2, particle_id)
        
        # Hidden states should be very similar (sin/cos are periodic)
        assert torch.allclose(out1['hidden_states'], out2['hidden_states'], atol=1e-5)
    
    def test_forward_pass_concat(self, concat_model: ParticleTransformer, sample_data: dict) -> None:
        """Test the forward pass with concat embedding."""
        pt = sample_data['pt']
        eta = sample_data['eta']
        phi = sample_data['phi']
        particle_id = sample_data['particle_id']
        
        with torch.no_grad():
            predictions = concat_model(pt, eta, phi, particle_id)
        
        # Check output shapes
        batch_size, seq_len = pt.shape
        assert predictions['pt'].shape == (batch_size, seq_len)
        assert predictions['hidden_states'].shape == (batch_size, seq_len, concat_model.config.d_model)
    
    def test_both_embeddings_produce_same_output_shape(self, model: ParticleTransformer, concat_model: ParticleTransformer, sample_data: dict) -> None:
        """Test that both embedding types produce the same output shapes."""
        pt = sample_data['pt']
        eta = sample_data['eta']
        phi = sample_data['phi']
        particle_id = sample_data['particle_id']
        
        with torch.no_grad():
            joint_out = model(pt, eta, phi, particle_id)
            concat_out = concat_model(pt, eta, phi, particle_id)
        
        for key in ['pt', 'eta', 'phi', 'particle_id', 'hidden_states']:
            assert joint_out[key].shape == concat_out[key].shape, f"Shape mismatch for {key}"
    
    def test_create_masks(self, model: ParticleTransformer, sample_data: dict) -> None:
        """Test the mask creation functionality."""
        pt = sample_data['pt']
        eta = sample_data['eta']
        phi = sample_data['phi']
        particle_id = sample_data['particle_id']
        
        masked_inputs, mask_targets = model.create_masks(pt, eta, phi, particle_id, mask_prob=0.2)
        
        # Check output structure
        assert isinstance(masked_inputs, dict)
        assert isinstance(mask_targets, dict)
        
        # Check masked inputs
        assert 'pt' in masked_inputs
        assert 'eta' in masked_inputs
        assert 'phi' in masked_inputs
        assert 'particle_id' in masked_inputs
        
        # Check mask targets
        assert 'pt' in mask_targets
        assert 'eta' in mask_targets
        assert 'phi' in mask_targets
        assert 'particle_id' in mask_targets
        assert 'mask' in mask_targets
        
        # Check shapes
        batch_size, seq_len = pt.shape
        for key in ['pt', 'eta', 'phi', 'particle_id']:
            assert masked_inputs[key].shape == (batch_size, seq_len)
            assert mask_targets[key].shape == (batch_size, seq_len)
        
        assert mask_targets['mask'].shape == (batch_size, seq_len)
        assert mask_targets['mask'].dtype == torch.bool
        
        # Check that approximately 20% of positions are masked
        mask_ratio = mask_targets['mask'].float().mean()
        assert 0.1 < mask_ratio < 0.3  # Allow some variance due to randomness
    
    def test_fixed_masks_are_deterministic(self, model: ParticleTransformer, sample_data: dict) -> None:
        """Same event_index gives identical masks and noise; different indices differ."""
        args = (sample_data['pt'], sample_data['eta'], sample_data['phi'], sample_data['particle_id'])
        idx = torch.arange(sample_data['pt'].shape[0])
        in1, tg1 = model.create_masks(*args, event_index=idx, mask_seed=3)
        in2, tg2 = model.create_masks(*args, event_index=idx, mask_seed=3)
        assert torch.equal(tg1['mask'], tg2['mask'])
        for k in ('pt', 'eta', 'phi', 'particle_id'):
            assert torch.equal(in1[k], in2[k])
        _, tg3 = model.create_masks(*args, event_index=idx + 1000, mask_seed=3)
        assert not torch.equal(tg1['mask'], tg3['mask'])
        _, tg4 = model.create_masks(*args, event_index=idx, mask_seed=4)
        assert not torch.equal(tg1['mask'], tg4['mask'])

    def test_fixed_masks_independent_of_batch(self, model: ParticleTransformer, sample_data: dict) -> None:
        """An event's fixed mask doesn't depend on which other events share its batch."""
        args = [sample_data[k] for k in ('pt', 'eta', 'phi', 'particle_id')]
        idx = torch.arange(100, 100 + args[0].shape[0])
        inp_full, tg_full = model.create_masks(*args, event_index=idx)
        inp_one, tg_one = model.create_masks(*[a[7:8] for a in args], event_index=idx[7:8])
        assert torch.equal(tg_full['mask'][7:8], tg_one['mask'])
        assert torch.equal(inp_full['eta'][7:8], inp_one['eta'])

    def test_fixed_masks_skip_padding(self, model: ParticleTransformer, sample_data: dict) -> None:
        """Padding is never masked with fixed masks."""
        args = [sample_data[k] for k in ('pt', 'eta', 'phi', 'particle_id')]
        padding = torch.zeros_like(args[0], dtype=torch.bool)
        padding[:, args[0].shape[1] // 2:] = True
        idx = torch.arange(args[0].shape[0])
        _, tg = model.create_masks(*args, padding_mask=padding, mask_prob=0.9, event_index=idx)
        assert not (tg['mask'] & padding).any()
        assert tg['mask'].any()

    def test_create_masks_with_padding(self, model: ParticleTransformer, sample_data: dict) -> None:
        """Test that masking respects padding."""
        pt = sample_data['pt']
        eta = sample_data['eta']
        phi = sample_data['phi']
        particle_id = sample_data['particle_id']
        
        # Create a padding mask: last 5 positions are padding
        batch_size, seq_len = pt.shape
        padding_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
        padding_mask[:, -5:] = True  # Last 5 are padding
        
        masked_inputs, mask_targets = model.create_masks(
            pt, eta, phi, particle_id, 
            padding_mask=padding_mask,
            mask_prob=0.5  # High prob to make test reliable
        )
        
        # Check that padding positions are never in the prediction mask
        prediction_mask = mask_targets['mask']
        assert not prediction_mask[:, -5:].any(), "Padding positions should not be masked for prediction"
    
    def test_compute_loss(self, model: ParticleTransformer, sample_data: dict) -> None:
        """Test the loss computation."""
        pt = sample_data['pt']
        eta = sample_data['eta']
        phi = sample_data['phi']
        particle_id = sample_data['particle_id']
        
        # Create masks and predictions
        masked_inputs, mask_targets = model.create_masks(pt, eta, phi, particle_id)
        
        with torch.no_grad():
            predictions = model(
                masked_inputs['pt'],
                masked_inputs['eta'],
                masked_inputs['phi'],
                masked_inputs['particle_id']
            )
        
        losses = model.compute_loss(predictions, mask_targets)
        
        # Check loss structure
        assert isinstance(losses, dict)
        assert 'total_loss' in losses
        assert 'pt_loss' in losses
        assert 'eta_loss' in losses
        assert 'phi_loss' in losses
        assert 'particle_id_loss' in losses
        assert 'particle_id_acc' in losses

        # Check that losses are tensors
        for loss_name, loss_value in losses.items():
            assert isinstance(loss_value, torch.Tensor)
            assert loss_value.dim() == 0  # Scalar tensor
            assert loss_value.item() >= 0  # Losses should be non-negative

        acc = losses['particle_id_acc']
        assert 0.0 <= acc.item() <= 1.0
        assert not acc.requires_grad

    def test_particle_id_accuracy_perfect(
        self, model: ParticleTransformer, sample_data: dict
    ) -> None:
        """Accuracy is 1 when ID logits peak at the true IDs."""
        pt = sample_data['pt']
        eta = sample_data['eta']
        phi = sample_data['phi']
        particle_id = sample_data['particle_id']
        masked_inputs, mask_targets = model.create_masks(pt, eta, phi, particle_id)
        with torch.no_grad():
            predictions = model(
                masked_inputs['pt'],
                masked_inputs['eta'],
                masked_inputs['phi'],
                masked_inputs['particle_id'],
            )
        n_ids = predictions['particle_id'].shape[-1]
        predictions['particle_id'] = (
            torch.nn.functional.one_hot(mask_targets['particle_id'], n_ids).float()
            * 10.0
        )
        mask_targets['mask'] = torch.ones_like(mask_targets['mask'])
        losses = model.compute_loss(predictions, mask_targets)
        assert losses['particle_id_acc'].item() == pytest.approx(1.0)

    def test_zero_mask_loss(self, model: ParticleTransformer, sample_data: dict) -> None:
        """Test loss computation when no positions are masked."""
        pt = sample_data['pt']
        eta = sample_data['eta']
        phi = sample_data['phi']
        particle_id = sample_data['particle_id']
        
        # Create targets with no masked positions
        mask_targets = {
            'pt': pt,
            'eta': eta,
            'phi': phi,
            'particle_id': particle_id,
            'mask': torch.zeros_like(pt, dtype=torch.bool)
        }
        
        with torch.no_grad():
            predictions = model(pt, eta, phi, particle_id)
        
        losses = model.compute_loss(predictions, mask_targets)
        
        # All losses should be zero when no positions are masked
        for loss_name, loss_value in losses.items():
            assert loss_value.item() == 0.0
    
    def test_model_parameters_require_grad(self, model: ParticleTransformer) -> None:
        """Test that model parameters require gradients."""
        for name, param in model.named_parameters():
            assert param.requires_grad, f"Parameter {name} does not require gradients"
    
    def test_model_training_mode(self, model: ParticleTransformer) -> None:
        """Test that model can switch between training and evaluation modes."""
        # Test training mode
        model.train()
        assert model.training
        
        # Test evaluation mode
        model.eval()
        assert not model.training
    
    def test_different_mask_probabilities(self, model: ParticleTransformer, sample_data: dict) -> None:
        """Test masking with different probabilities."""
        pt = sample_data['pt']
        eta = sample_data['eta']
        phi = sample_data['phi']
        particle_id = sample_data['particle_id']
        
        # Test different mask probabilities
        mask_probs = [0.1, 0.5, 0.9]
        
        for mask_prob in mask_probs:
            masked_inputs, mask_targets = model.create_masks(pt, eta, phi, particle_id, mask_prob=mask_prob)
            actual_mask_ratio = mask_targets['mask'].float().mean().item()
            
            # Allow 10% tolerance for randomness
            assert abs(actual_mask_ratio - mask_prob) < 0.1, f"Expected ~{mask_prob}, got {actual_mask_ratio}"


    @pytest.mark.parametrize("std", [0.0, 0.5, 2.0])
    def test_mask_noise_std(self, config: ParticleConfig, sample_data: dict, std: float) -> None:
        """Masked continuous features get noise with std mask_continuous_std."""
        config.mask_continuous_std = std
        model = ParticleTransformer(config)
        masked, targets = model.create_masks(
            sample_data['pt'], sample_data['eta'], sample_data['phi'],
            sample_data['particle_id'], mask_prob=0.5,
        )
        m = targets['mask']
        for key in ('pt', 'eta', 'phi'):
            diff = masked[key] - sample_data[key]
            assert torch.equal(masked[key][~m], sample_data[key][~m])
            assert abs(diff[m].std().item() - std) < 0.1 * max(std, 1.0)

    @pytest.mark.parametrize("values", [(0.0, 0.0, 0.0), (5.0, -1.0, 2.0)])
    def test_mask_constant(
        self, config: ParticleConfig, sample_data: dict, values: tuple
    ) -> None:
        """mask_continuous=CONSTANT sets masked pt/eta/phi to the configured values."""
        config.mask_continuous = MaskContinuous.CONSTANT
        config.mask_pt_value, config.mask_eta_value, config.mask_phi_value = values
        model = ParticleTransformer(config)
        masked, targets = model.create_masks(
            sample_data['pt'], sample_data['eta'], sample_data['phi'],
            sample_data['particle_id'], mask_prob=0.5,
        )
        m = targets['mask']
        assert m.any()
        for key, value in zip(('pt', 'eta', 'phi'), values):
            assert torch.all(masked[key][m] == value)
            assert torch.equal(masked[key][~m], sample_data[key][~m])
            assert torch.equal(targets[key], sample_data[key])
        assert torch.all(masked['particle_id'][m] == config.n_particle_types - 1)


class TestEmbeddingModules:
    """Test the embedding modules directly."""
    
    @pytest.fixture
    def config(self) -> ParticleConfig:
        """Create a test configuration."""
        return ParticleConfig(
            d_model=64,
            n_particle_types=5,
            id_embed_dim=16,
            embed_hidden_dim=32,
        )
    
    @pytest.fixture
    def sample_normalized_data(self, config: ParticleConfig) -> dict:
        """Create sample normalized particle data."""
        batch_size = 2
        seq_len = 10
        
        return {
            'pt_norm': torch.rand(batch_size, seq_len),  # [0, 1]
            'eta_norm': torch.rand(batch_size, seq_len) * 2 - 1,  # [-1, 1]
            'phi_norm': torch.rand(batch_size, seq_len) * 2 - 1,  # [-1, 1]
            'particle_id': torch.randint(0, config.n_particle_types, (batch_size, seq_len))
        }
    
    def test_concat_embedding_output_shape(self, config: ParticleConfig, sample_normalized_data: dict) -> None:
        """Test ConcatEmbedding output shape."""
        embed = ConcatEmbedding(config)
        
        output = embed(
            sample_normalized_data['pt_norm'],
            sample_normalized_data['eta_norm'],
            sample_normalized_data['phi_norm'],
            sample_normalized_data['particle_id']
        )
        
        batch_size, seq_len = sample_normalized_data['pt_norm'].shape
        assert output.shape == (batch_size, seq_len, config.d_model)
    
    def test_joint_embedding_output_shape(self, config: ParticleConfig, sample_normalized_data: dict) -> None:
        """Test JointEmbedding output shape."""
        embed = JointEmbedding(config)
        
        output = embed(
            sample_normalized_data['pt_norm'],
            sample_normalized_data['eta_norm'],
            sample_normalized_data['phi_norm'],
            sample_normalized_data['particle_id']
        )
        
        batch_size, seq_len = sample_normalized_data['pt_norm'].shape
        assert output.shape == (batch_size, seq_len, config.d_model)
    
    def test_joint_embedding_learns_interactions(self, config: ParticleConfig) -> None:
        """Test that JointEmbedding can learn feature interactions.

        The joint embedding should produce different outputs for different
        combinations of features, even if individual features are the same.
        """
        embed = JointEmbedding(config)

        # Two particles with same pt but different eta
        pt1 = torch.tensor([[0.5]])
        eta1 = torch.tensor([[0.0]])
        phi1 = torch.tensor([[0.0]])
        pid1 = torch.tensor([[0]])

        pt2 = torch.tensor([[0.5]])  # Same pt
        eta2 = torch.tensor([[1.0]])  # Different eta
        phi2 = torch.tensor([[0.0]])
        pid2 = torch.tensor([[0]])

        out1 = embed(pt1, eta1, phi1, pid1)
        out2 = embed(pt2, eta2, phi2, pid2)

        # Outputs should be different
        assert not torch.allclose(out1, out2)


# ---------------------------------------------------------------------------
# Trainer tests
# ---------------------------------------------------------------------------

def _make_dataloader(batch_size: int = 2, seq_len: int = 10, n_event_types: int = 3):
    """Build a minimal DataLoader with event labels."""
    from torch.utils.data import DataLoader, TensorDataset

    B, S = 4, seq_len
    ds = TensorDataset(
        torch.rand(B, S),
        torch.rand(B, S),
        torch.rand(B, S),
        torch.randint(0, 14, (B, S)),
        torch.ones(B, S, dtype=torch.bool),
        torch.randint(0, n_event_types, (B,)),
        torch.arange(B),
    )

    def collate(items):
        pt, eta, phi, pid, mask, lbl, idx = zip(*items)
        return {
            'pt': torch.stack(pt),
            'eta': torch.stack(eta),
            'phi': torch.stack(phi),
            'particle_id': torch.stack(pid),
            'mask': torch.stack(mask),
            'event_label': torch.stack(lbl),
            'event_index': torch.stack(idx),
        }

    return DataLoader(ds, batch_size=batch_size, collate_fn=collate)


class TestParticleTrainer:
    """Test ParticleTrainer checkpoint and fine-tuning functionality."""

    @pytest.fixture
    def small_config(self) -> ParticleConfig:
        return ParticleConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, n_event_types=3)

    @pytest.fixture
    def pretrained_checkpoint(self, small_config: ParticleConfig, tmp_path: Path) -> Path:
        """Save a minimal checkpoint and return its path."""
        model = ParticleTransformer(small_config)
        ckpt_path = tmp_path / "pretrained.pt"
        torch.save(
            {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': {},
                'scheduler_state_dict': {},
                'step': 999,
                'epoch': 42,
                'config': small_config,
                'world_size': 1,
            },
            ckpt_path,
        )
        return ckpt_path

    def test_load_pretrained_weights_restores_model(
        self, small_config: ParticleConfig, pretrained_checkpoint: Path
    ) -> None:
        """Weights loaded from checkpoint match the saved model's state dict."""
        saved_state = torch.load(pretrained_checkpoint, map_location='cpu', weights_only=False)['model_state_dict']

        dl = _make_dataloader()
        fresh_model = ParticleTransformer(small_config)
        trainer = ParticleTrainer(fresh_model, dl, device='cpu', num_epochs=1)
        trainer.load_pretrained_weights(pretrained_checkpoint)

        loaded_state = trainer._get_model_for_inference().state_dict()
        for key in saved_state:
            assert torch.equal(saved_state[key], loaded_state[key]), f"Mismatch for {key}"

    def test_pretrained_checkpoint_constructor_loads_weights(
        self, small_config: ParticleConfig, pretrained_checkpoint: Path
    ) -> None:
        """Passing pretrained_checkpoint to the constructor loads weights."""
        saved_state = torch.load(pretrained_checkpoint, map_location='cpu', weights_only=False)['model_state_dict']

        dl = _make_dataloader()
        fresh_model = ParticleTransformer(small_config)
        trainer = ParticleTrainer(
            fresh_model, dl, device='cpu', num_epochs=1,
            pretrained_checkpoint=pretrained_checkpoint,
        )

        loaded_state = trainer._get_model_for_inference().state_dict()
        for key in saved_state:
            assert torch.equal(saved_state[key], loaded_state[key]), f"Mismatch for {key}"

    def test_pretrained_checkpoint_leaves_optimizer_fresh(
        self, small_config: ParticleConfig, pretrained_checkpoint: Path
    ) -> None:
        """step and epoch stay at 0 after loading pretrained weights."""
        dl = _make_dataloader()
        fresh_model = ParticleTransformer(small_config)
        trainer = ParticleTrainer(
            fresh_model, dl, device='cpu', num_epochs=1,
            pretrained_checkpoint=pretrained_checkpoint,
        )
        assert trainer.step == 0
        assert trainer.epoch == 0

    def test_classify_mode_with_pretrained_checkpoint(
        self, small_config: ParticleConfig, pretrained_checkpoint: Path
    ) -> None:
        """Classify mode from a pretrained checkpoint produces a non-zero event label loss."""
        dl = _make_dataloader()
        fresh_model = ParticleTransformer(small_config)
        trainer = ParticleTrainer(
            fresh_model, dl, device='cpu', num_epochs=1,
            mode='classify',
            pretrained_checkpoint=pretrained_checkpoint,
        )
        batch = next(iter(dl))
        losses = trainer.train_step(batch)
        assert losses is not None
        assert losses['event_label_loss'] > 0.0
        assert losses['pt_loss'] == 0.0      # no particle masking in classify mode

    def test_invalid_mode_raises(self, small_config: ParticleConfig) -> None:
        """An unknown mode raises ValueError."""
        dl = _make_dataloader()
        with pytest.raises(ValueError, match="mode must be"):
            ParticleTrainer(ParticleTransformer(small_config), dl, device='cpu', mode='bad')

    def test_invalid_lr_schedule_raises(self, small_config: ParticleConfig) -> None:
        """An unknown lr_schedule raises ValueError."""
        dl = _make_dataloader()
        with pytest.raises(ValueError, match="lr_schedule must be"):
            ParticleTrainer(ParticleTransformer(small_config), dl, device='cpu', lr_schedule='bad')

    def test_invalid_mask_mode_raises(self, small_config: ParticleConfig) -> None:
        """An unknown mask_mode raises ValueError."""
        dl = _make_dataloader()
        with pytest.raises(ValueError, match="mask_mode must be"):
            ParticleTrainer(ParticleTransformer(small_config), dl, device='cpu', mask_mode='bad')

    def test_constant_lr_schedule(self, small_config: ParticleConfig) -> None:
        """With lr_schedule='constant' the LR stays at its initial value."""
        dl = _make_dataloader()
        trainer = ParticleTrainer(
            ParticleTransformer(small_config), dl, device='cpu', num_epochs=1,
            lr=1e-3, lr_schedule='constant',
        )
        for _ in range(5):
            trainer.optimizer.step()
            trainer.scheduler.step()
        assert trainer.scheduler.get_last_lr()[0] == pytest.approx(1e-3)

    def test_cosine_lr_schedule_decays(self, small_config: ParticleConfig) -> None:
        """The default cosine schedule decays the LR."""
        dl = _make_dataloader()
        trainer = ParticleTrainer(
            ParticleTransformer(small_config), dl, device='cpu', num_epochs=1, lr=1e-3,
        )
        trainer.optimizer.step()
        trainer.scheduler.step()
        assert trainer.scheduler.get_last_lr()[0] < 1e-3

    def test_fixed_mask_mode_gives_deterministic_eval(self, small_config: ParticleConfig) -> None:
        """mask_mode='fixed_eval' makes evaluation loss reproducible."""
        dl = _make_dataloader()
        trainer = ParticleTrainer(
            ParticleTransformer(small_config), dl, val_dataloader=dl, device='cpu',
            num_epochs=1, mask_mode='fixed_eval',
        )
        assert trainer.evaluate(dl) == trainer.evaluate(dl)
        batch = next(iter(dl))
        assert trainer._event_index_for_masks(batch, train=True) is None
        assert trainer._event_index_for_masks(batch, train=False) is not None

    def test_fixed_mask_mode_requires_event_index(self, small_config: ParticleConfig) -> None:
        """Fixed masks without 'event_index' in the batch raise a clear error."""
        dl = _make_dataloader()
        trainer = ParticleTrainer(
            ParticleTransformer(small_config), dl, device='cpu', num_epochs=1, mask_mode='fixed',
        )
        batch = next(iter(dl))
        del batch['event_index']
        with pytest.raises(KeyError, match="event_index"):
            trainer.train_step(batch)
