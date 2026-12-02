"""
Trainer for particle physics pre-training.

This module provides a unified trainer class for pre-training particle transformer
models using masked prediction. Supports both single-GPU and distributed multi-GPU
training.
"""

import json
import logging
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union, cast

import torch
from torch.optim import AdamW
from torch.profiler import ProfilerActivity
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..models.particle_transformer import ParticleTransformer, ParticleConfig
from ..loggers.base import BaseLogger, NoOpLogger
from .distributed import (
    is_main_process,
    wrap_model_ddp,
    reduce_tensor,
    sync_across_processes,
)

logger = logging.getLogger(__name__)


class ParticleTrainer:
    """
    Unified trainer for particle transformer pre-training.
    
    Supports both single-GPU and distributed multi-GPU training. When world_size > 1,
    the model is wrapped with DistributedDataParallel and gradient synchronization
    is performed automatically.
    """
    
    def __init__(
        self,
        model: ParticleTransformer,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        num_epochs: int = 10,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        device: Optional[Union[str, torch.device]] = None,
        rank: int = 0,
        world_size: int = 1,
        log_interval: int = 100,
        save_dir: Optional[Path] = None,
        experiment_logger: Optional[BaseLogger] = None,
        gradient_accumulation_steps: int = 1,
        max_mask_attempts: int = 5,
        profile: bool = False,
        profile_dir: Optional[Path] = None,
        mode: str = 'pretrain',
        pretrained_checkpoint: Optional[Path] = None,
        timing_path: Optional[Path] = None,
        lr_schedule: str = 'cosine',
        mask_mode: str = 'random',
        mask_seed: int = 0,
    ) -> None:
        """
        Initialize the trainer.

        Args:
            model: The particle transformer model
            train_dataloader: Training data loader
            val_dataloader: Validation data loader (optional)
            num_epochs: Number of epochs to train (used for learning rate scheduler)
            lr: Learning rate
            weight_decay: Weight decay for optimizer
            device: Device to train on (auto-detect if None)
            rank: Process rank for distributed training (0 = main process)
            world_size: Total number of processes (1 = single GPU)
            log_interval: How often to log training stats
            save_dir: Directory to save checkpoints
            experiment_logger: Logger for experiment tracking (MLflow, Comet, etc.)
            gradient_accumulation_steps: Number of steps to accumulate gradients
            max_mask_attempts: Maximum attempts to create a non-empty mask before skipping batch
            profile: Enable torch.profiler to trace the training loop
            profile_dir: Directory to save profiler trace output (defaults to save_dir/profiler)
            mode: Training mode — 'pretrain' for masked particle prediction, 'classify'
                  for supervised event label classification (no particle masking).
            pretrained_checkpoint: Path to a checkpoint file from which to load model
                weights only. Optimizer and scheduler are left freshly initialized,
                making this suitable for both fine-tuning and continued pre-training
                with a new schedule.
            timing_path: JSON file for training throughput and timing (start time,
                elapsed time, per-epoch it/s and samples/s). Rewritten after every
                epoch on the main process, so it survives interrupted runs.
            lr_schedule: 'cosine' (cosine decay to 0 over the run) or 'constant'.
            mask_mode: Pretrain masking. 'random' draws new masks every step,
                'fixed' gives each event the same masked particles and noise in
                train and eval, 'fixed_eval' is random in train and fixed in eval.
                Fixed modes need 'event_index' in the batch.
            mask_seed: Base seed for fixed masks.
        """
        if mode not in ('pretrain', 'classify'):
            raise ValueError(f"mode must be 'pretrain' or 'classify', got {mode!r}")
        self.mode = mode
        if lr_schedule not in ('cosine', 'constant'):
            raise ValueError(
                f"lr_schedule must be 'cosine' or 'constant', got {lr_schedule!r}"
            )
        if mask_mode not in ('random', 'fixed', 'fixed_eval'):
            raise ValueError(
                "mask_mode must be 'random', 'fixed' or 'fixed_eval', "
                f"got {mask_mode!r}"
            )
        self.lr_schedule = lr_schedule
        self.mask_mode = mask_mode
        self.mask_seed = mask_seed
        self.num_epochs = num_epochs
        self.rank = rank
        self.world_size = world_size
        self.is_main = is_main_process(rank)
        self.is_distributed = world_size > 1
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_mask_attempts = max_mask_attempts
        
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.log_interval = log_interval
        self.save_dir = Path(save_dir) if save_dir else None
        self.experiment_logger = experiment_logger or NoOpLogger()
        
        # Set device
        if device is None:
            if torch.cuda.is_available():
                if self.is_distributed:
                    local_rank = rank % torch.cuda.device_count()
                    self.device = torch.device(f"cuda:{local_rank}")
                else:
                    self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device) if isinstance(device, str) else device
        
        # Store raw model reference and optionally wrap with DDP
        self.raw_model = model
        if self.is_distributed:
            self.model = wrap_model_ddp(model, self.device, find_unused_parameters=(self.mode == 'classify'))
        else:
            self.model = model.to(self.device)
        
        # Setup optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        
        # Setup scheduler using actual num_epochs
        self.scheduler: torch.optim.lr_scheduler.LRScheduler
        if lr_schedule == 'constant':
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer, lr_lambda=lambda _: 1.0
            )
        else:
            total_steps = len(train_dataloader) * num_epochs
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=total_steps
            )
        
        # Training state
        self.step = 0
        self.epoch = 0
        self.best_val_loss = float('inf')

        # Throughput/timing record (see _record_epoch_timing)
        self.timing_path = Path(timing_path) if timing_path else None
        self.timing: Dict[str, Any] = {}

        # Profiling
        self.profile = profile
        if profile_dir is not None:
            self.profile_dir = Path(profile_dir)
        elif self.save_dir is not None:
            self.profile_dir = self.save_dir / "profiler"
        else:
            self.profile_dir = Path("profiler_output")

        # Create save directory (only on main process)
        if self.save_dir and self.is_main:
            self.save_dir.mkdir(parents=True, exist_ok=True)

        # Load pretrained weights if provided (weights only; optimizer/scheduler stay fresh)
        if pretrained_checkpoint is not None:
            self.load_pretrained_weights(pretrained_checkpoint)
    
    def _get_model_for_inference(self) -> ParticleTransformer:
        """Get the underlying model (unwrapped from DDP if necessary)."""
        if hasattr(self.model, 'module'):
            return cast(ParticleTransformer, self.model.module)
        return cast(ParticleTransformer, self.model)
    
    def _create_masks_with_retry(
        self,
        pt: torch.Tensor,
        eta: torch.Tensor,
        phi: torch.Tensor,
        particle_id: torch.Tensor,
        padding_mask: torch.Tensor,
        event_label: Optional[torch.Tensor] = None,
        event_index: Optional[torch.Tensor] = None,
    ) -> Optional[tuple]:
        """
        Create masks for prediction with retry logic for empty masks.

        Args:
            pt, eta, phi, particle_id: Particle features on device
            padding_mask: Boolean mask where True = padding
            event_label: Optional event class labels; forwarded to create_masks so
                the event label classification loss is included when n_event_types > 0.
            event_index: Optional global event indices. If given, masks are
                deterministic per event (seeded by ``self.mask_seed``), so only one
                attempt is made.

        Returns:
            Tuple of (masked_inputs, mask_targets) if successful, None if all attempts failed
        """
        raw_model = self._get_model_for_inference()

        attempts = 1 if event_index is not None else self.max_mask_attempts
        for _ in range(attempts):
            masked_inputs, mask_targets = raw_model.create_masks(
                pt, eta, phi, particle_id,
                padding_mask=padding_mask,
                event_label=event_label,
                event_index=event_index,
                mask_seed=self.mask_seed,
            )
            if mask_targets['mask'].sum() > 0:
                return masked_inputs, mask_targets

        return None
    
    def _event_index_for_masks(
        self, batch: Dict[str, torch.Tensor], train: bool
    ) -> Optional[torch.Tensor]:
        """
        Return the batch's event indices if masks should be fixed, else None.

        Args:
            batch: Batch dictionary from the dataloader.
            train: True for a training step, False for evaluation.

        Returns:
            The 'event_index' tensor when ``mask_mode`` asks for fixed masks in
            this phase, otherwise None (random masks).
        """
        fixed = self.mask_mode == 'fixed' or (
            self.mask_mode == 'fixed_eval' and not train
        )
        if not fixed:
            return None
        if 'event_index' not in batch:
            raise KeyError(
                f"mask_mode={self.mask_mode!r} needs 'event_index' in the batch"
            )
        return batch['event_index']

    def _classify_step(self, batch: Dict[str, torch.Tensor]) -> Optional[Dict[str, float]]:
        """
        Perform a single classification step: supervised event label classification.

        No particle masking is applied. Loss is computed on all events that have a
        valid label (event_label != -1). Requires the model to have n_event_types > 0.
        Works with both randomly initialized and pretrained model weights.
        """
        self.model.train()

        pt = batch['pt'].to(self.device)
        eta = batch['eta'].to(self.device)
        phi = batch['phi'].to(self.device)
        particle_id = batch['particle_id'].to(self.device)
        real_particle_mask = batch['mask'].to(self.device)
        padding_mask = ~real_particle_mask
        event_label = batch['event_label'].to(self.device)

        labeled_mask = event_label != -1
        if labeled_mask.sum() == 0:
            logger.warning("Skipping batch: no labeled events")
            return None

        predictions = self.model(pt, eta, phi, particle_id, padding_mask=padding_mask)

        targets = {
            'pt': pt,
            'eta': eta,
            'phi': phi,
            'particle_id': particle_id,
            'mask': torch.zeros_like(real_particle_mask),  # no particle masking
            'event_label': event_label,
            'event_label_mask': labeled_mask,
        }

        raw_model = self._get_model_for_inference()
        losses = raw_model.compute_loss(predictions, targets)

        loss = losses['total_loss'] / self.gradient_accumulation_steps

        if loss.item() == 0.0:
            logger.warning("Skipping backward pass: loss is zero")
            return {k: v.item() for k, v in losses.items()}

        loss.backward()
        return {k: v.item() for k, v in losses.items()}

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Optional[Dict[str, float]]:
        """
        Perform a single training step.

        In 'pretrain' mode: applies random particle masking and trains on masked
        particle reconstruction (pt, eta, phi, particle_id).

        In 'classify' mode: delegates to _classify_step for supervised event label
        classification with no particle masking.

        Args:
            batch: Batch of particle data with keys:
                - pt, eta, phi, particle_id: Particle features
                - mask: Boolean mask where True = real particle, False = padding
                - event_label: Integer event class label (-1 if unknown)

        Returns:
            Dictionary of loss values, or None if batch was skipped
        """
        if self.mode == 'classify':
            return self._classify_step(batch)

        self.model.train()
        
        # Move batch to device
        pt = batch['pt'].to(self.device)
        eta = batch['eta'].to(self.device)
        phi = batch['phi'].to(self.device)
        particle_id = batch['particle_id'].to(self.device)

        # Get padding mask from batch
        # batch['mask'] is True for real particles, we need True for padding
        real_particle_mask = batch['mask'].to(self.device)
        padding_mask = ~real_particle_mask  # Invert: True = padding

        event_label = batch['event_label'].to(self.device) if 'event_label' in batch else None

        # Create masks for prediction with retry logic for empty masks
        event_index = self._event_index_for_masks(batch, train=True)
        mask_result = self._create_masks_with_retry(
            pt, eta, phi, particle_id, padding_mask,
            event_label=event_label, event_index=event_index,
        )
        
        # Skip batch if no valid mask could be created
        if mask_result is None:
            logger.warning(
                f"Skipping batch: no particles masked after {self.max_mask_attempts} attempts. "
                f"Real particles in batch: {real_particle_mask.sum().item()}"
            )
            return None
        
        masked_inputs, mask_targets = mask_result
        
        # Forward pass with masked inputs and padding mask
        predictions = self.model(
            masked_inputs['pt'],
            masked_inputs['eta'],
            masked_inputs['phi'],
            masked_inputs['particle_id'],
            padding_mask=padding_mask,
        )
        
        # Compute loss (only on masked real particles)
        raw_model = self._get_model_for_inference()
        losses = raw_model.compute_loss(predictions, mask_targets)
        
        # Scale loss for gradient accumulation
        loss = losses['total_loss'] / self.gradient_accumulation_steps
        
        # Skip backward pass if loss is zero (shouldn't happen after mask check, but guard anyway)
        if loss.item() == 0.0:
            logger.warning("Skipping backward pass: loss is zero")
            return {k: v.item() for k, v in losses.items()}
        
        # Backward pass
        loss.backward()
        
        # Convert to float for logging
        return {k: v.item() for k, v in losses.items()}
    
    def evaluate(self, dataloader: Optional[DataLoader]) -> Dict[str, float]:
        """
        Evaluate the model on a given dataloader.
        
        Args:
            dataloader: DataLoader to evaluate on (None returns an empty dict)
            
        Returns:
            Dictionary of loss values (averaged across processes if distributed)
        """
        if dataloader is None:
            return {}
        
        self.model.eval()
        raw_model = self._get_model_for_inference()

        total_losses: Dict[str, float] = {}
        num_batches = 0
        skipped_batches = 0

        with torch.no_grad():
            for batch in dataloader:
                pt = batch['pt'].to(self.device)
                eta = batch['eta'].to(self.device)
                phi = batch['phi'].to(self.device)
                particle_id = batch['particle_id'].to(self.device)
                real_particle_mask = batch['mask'].to(self.device)
                padding_mask = ~real_particle_mask

                if self.mode == 'classify':
                    event_label = batch['event_label'].to(self.device)
                    labeled_mask = event_label != -1
                    if labeled_mask.sum() == 0:
                        skipped_batches += 1
                        continue

                    predictions = self.model(pt, eta, phi, particle_id, padding_mask=padding_mask)
                    targets = {
                        'pt': pt,
                        'eta': eta,
                        'phi': phi,
                        'particle_id': particle_id,
                        'mask': torch.zeros_like(real_particle_mask),
                        'event_label': event_label,
                        'event_label_mask': labeled_mask,
                    }
                    losses = raw_model.compute_loss(predictions, targets)
                else:
                    event_label = batch['event_label'].to(self.device) if 'event_label' in batch else None
                    event_index = self._event_index_for_masks(batch, train=False)
                    mask_result = self._create_masks_with_retry(
                        pt, eta, phi, particle_id, padding_mask,
                        event_label=event_label, event_index=event_index,
                    )
                    if mask_result is None:
                        skipped_batches += 1
                        continue

                    masked_inputs, mask_targets = mask_result
                    predictions = self.model(
                        masked_inputs['pt'],
                        masked_inputs['eta'],
                        masked_inputs['phi'],
                        masked_inputs['particle_id'],
                        padding_mask=padding_mask,
                    )
                    losses = raw_model.compute_loss(predictions, mask_targets)

                for k, v in losses.items():
                    total_losses[k] = total_losses.get(k, 0.0) + v.item()

                num_batches += 1
        
        if skipped_batches > 0:
            logger.warning(f"Skipped {skipped_batches} batches during evaluation")
        
        # Average losses locally
        if num_batches > 0:
            for k in total_losses:
                total_losses[k] /= num_batches
        
        # Reduce across all processes if distributed
        if self.is_distributed:
            for k in total_losses:
                tensor = torch.tensor(total_losses[k], device=self.device)
                total_losses[k] = reduce_tensor(tensor, self.world_size).item()
        
        return total_losses

    def validate(self) -> Dict[str, float]:
        """Perform validation on the validation set."""
        return self.evaluate(self.val_dataloader)

    def save_checkpoint(self, filename: str) -> None:
        """Save model checkpoint (only on main process)."""
        if not self.is_main:
            return
            
        if self.save_dir is None:
            logger.warning("No save directory specified, skipping checkpoint save")
            return
        
        # Save the unwrapped model
        raw_model = self._get_model_for_inference()
        
        checkpoint = {
            'model_state_dict': raw_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'step': self.step,
            'epoch': self.epoch,
            'config': raw_model.config,
            'world_size': self.world_size,
        }
        
        filepath = self.save_dir / filename
        torch.save(checkpoint, filepath)
        logger.info(f"Saved checkpoint to {filepath}")
    
    def load_checkpoint(self, filepath: Path) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        
        raw_model = self._get_model_for_inference()
        raw_model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.step = checkpoint['step']
        self.epoch = checkpoint['epoch']
        
        if self.is_main:
            logger.info(f"Loaded checkpoint from {filepath}")
    
    def load_pretrained_weights(self, filepath: Path) -> None:
        """Load model weights from a checkpoint, leaving optimizer and scheduler fresh.

        Use this to initialise from a pre-training checkpoint before fine-tuning,
        or to warm-start a new pre-training run with a different schedule.
        """
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        raw_model = self._get_model_for_inference()
        result = raw_model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        if self.is_main:
            logger.info(f"Loaded pretrained weights from {filepath}")
            if result.missing_keys:
                logger.info(f"  Randomly initialised (not in checkpoint): {result.missing_keys}")
            if result.unexpected_keys:
                logger.warning(f"  Ignored (not in model): {result.unexpected_keys}")

    def _create_profiler(self) -> torch.profiler.profile:
        """Create a torch.profiler.profile instance for tracing the training loop."""
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        profiler_schedule = torch.profiler.schedule(wait=1, warmup=1, active=2, repeat=1)
        return torch.profiler.profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=profiler_schedule,
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
            on_trace_ready=torch.profiler.tensorboard_trace_handler(str(self.profile_dir))
        )

    def _report_profile(self, prof: torch.profiler.profile) -> None:
        """Export profiler trace and print summary table."""
        if not self.is_main:
            return

        trace_path = self.profile_dir / "trace.json"
        logger.info(f"Profiler trace saved to {trace_path}")
        self.experiment_logger.log_artifacts(self.profile_dir, artifact_path="profiler_traces")
        logger.info(
            "Profiler summary (sorted by CPU time):\n"
            + prof.key_averages().table(sort_by="cpu_time_total", row_limit=30)
        )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now().astimezone().isoformat(timespec="seconds")

    def _write_timing(self) -> None:
        """Write the timing record to timing_path (main process only)."""
        if self.is_main and self.timing_path is not None:
            self.timing_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.timing_path, "w") as f:
                json.dump(self.timing, f, indent=2)

    def _record_epoch_timing(
        self,
        epoch: int,
        epoch_start: str,
        n_batches: int,
        n_samples: int,
        train_s: float,
        val_s: float,
    ) -> None:
        """
        Append one epoch's throughput to the timing record and log it.

        it/s matches the tqdm progress bar: training-loop batches per second on
        this process, including data loading. samples/s is global (summed over
        processes, assuming equal work per rank).
        """
        it_per_sec = n_batches / train_s if train_s > 0 else 0.0
        samples_per_sec = n_samples * self.world_size / train_s if train_s > 0 else 0.0
        epochs = self.timing["epochs"]
        epochs.append({
            "epoch": epoch + 1,
            "start_time": epoch_start,
            "train_s": round(train_s, 3),
            "val_s": round(val_s, 3),
            "batches": n_batches,
            "it_per_sec": round(it_per_sec, 3),
            "samples_per_sec": round(samples_per_sec, 1),
        })
        total_batches = sum(e["batches"] for e in epochs)
        total_train_s = sum(e["train_s"] for e in epochs)
        self.timing["mean_it_per_sec"] = (
            round(total_batches / total_train_s, 3) if total_train_s > 0 else 0.0
        )
        self.timing["elapsed_s"] = round(time.time() - self._train_start, 3)
        self._write_timing()

        if self.is_main:
            logger.info(
                f"Epoch {epoch+1} - {it_per_sec:.2f} it/s, "
                f"{samples_per_sec:.1f} samples/s, train {train_s:.1f}s, val {val_s:.1f}s"
            )
            self.experiment_logger.log_metrics(
                {
                    "train_it_per_sec": it_per_sec,
                    "train_samples_per_sec": samples_per_sec,
                    "epoch_train_s": train_s,
                    "epoch_val_s": val_s,
                },
                step=self.step,
            )

    def train(self) -> None:
        """Train the model for the number of epochs specified in the constructor."""
        num_epochs = self.num_epochs

        self._train_start = time.time()
        self.timing = {
            "start_time": self._now_iso(),
            "end_time": None,
            "elapsed_s": 0.0,
            "world_size": self.world_size,
            "initial_eval_s": None,
            "mean_it_per_sec": None,
            "epochs": [],
        }
        self._write_timing()

        if self.is_main:
            logger.info(f"Starting training for {num_epochs} epochs")
            if self.is_distributed:
                logger.info(f"Distributed training with world_size={self.world_size}")
            logger.info(f"Device: {self.device}")
            logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
            if self.profile:
                logger.info(f"Profiling enabled — trace will be saved to {self.profile_dir}")

        # Do initial loss logging for both train and val (only on main process)
        if self.is_main:
            logger.info("Performing initial loss calculation over training dataset")
        init_train_losses = self.evaluate(self.train_dataloader)
        if init_train_losses and self.is_main:
            logger.info(f"Epoch 0 - Initial Training Loss: {init_train_losses['total_loss']:.4f}")
            self.experiment_logger.log_metrics({f"train_{k}": v for k, v in init_train_losses.items()}, step=self.step)

        if self.is_main:
            logger.info("Performing initial loss calculation over validation dataset")
        init_val_losses = self.evaluate(self.val_dataloader)
        if init_val_losses and self.is_main:
            logger.info(f"Epoch 0 - Initial Validation Loss: {init_val_losses['total_loss']:.4f}")
            self.experiment_logger.log_metrics({f"val_{k}": v for k, v in init_val_losses.items()}, step=self.step)
            self.experiment_logger.log_metrics({f"val_epoch_{k}": v for k, v in init_val_losses.items()}, step=self.epoch)

        self.timing["initial_eval_s"] = round(time.time() - self._train_start, 3)
        self._write_timing()

        prof_ctx = self._create_profiler() if self.profile else nullcontext()

        with prof_ctx as prof:
            for epoch in range(num_epochs):
                self.epoch = epoch
                batch_losses = []

                # Set epoch for distributed sampler (ensures different shuffling each epoch)
                if hasattr(self.train_dataloader, 'sampler') and \
                   hasattr(self.train_dataloader.sampler, 'set_epoch'):
                    self.train_dataloader.sampler.set_epoch(epoch)

                # Training loop with progress bar (only on main process)
                pbar = tqdm(
                    self.train_dataloader,
                    desc=f"Epoch {epoch+1}/{num_epochs}",
                    disable=not self.is_main,
                )

                self.optimizer.zero_grad()

                epoch_start = self._now_iso()
                epoch_t0 = time.time()
                n_batches = 0
                n_samples = 0
                epoch_losses = 0

                for batch_idx, batch in enumerate(pbar):
                    n_batches += 1
                    n_samples += batch['pt'].shape[0]
                    losses = self.train_step(batch)

                    # Skip if batch was skipped (empty mask)
                    if losses is None:
                        if prof is not None:
                            prof.step()
                        continue

                    batch_losses.append(losses)

                    # Gradient accumulation: step optimizer every N batches
                    if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                        # Gradient clipping
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                        self.optimizer.step()
                        self.scheduler.step()
                        self.optimizer.zero_grad()
                        self.step += 1

                        # Log training stats (only on main process)
                        if self.is_main and self.step % self.log_interval == 0 and len(batch_losses) > 0:
                            recent_losses = batch_losses[-self.log_interval:]
                            avg_loss = sum(l['total_loss'] for l in recent_losses) / len(recent_losses)
                            lr = float(self.scheduler.get_last_lr()[0])
                            postfix = {'loss': f"{avg_loss:.4f}", 'lr': f"{lr:.2e}"}
                            if self.mode == 'pretrain':
                                avg_acc = sum(
                                    rl.get('particle_id_acc', 0.0) for rl in recent_losses
                                ) / len(recent_losses)
                                postfix['acc'] = f"{avg_acc:.3f}"
                            pbar.set_postfix(postfix)

                            metrics_to_log = losses.copy()
                            metrics_to_log['avg_loss'] = avg_loss
                            metrics_to_log['lr'] = lr
                            step_metrics_to_log = {f"train_{k}": v for k, v in metrics_to_log.items()}
                            with torch.autograd.profiler.record_function("training_log_metrics"):
                                self.experiment_logger.log_metrics(step_metrics_to_log, step=self.step)

                    if prof is not None:
                        prof.step()

                epoch_batch_losses = batch_losses[-n_batches:]
                epoch_losses = {k : sum(batch[k] for batch in epoch_batch_losses) / n_batches for k in epoch_batch_losses[0].keys()} 

                epoch_metrics_to_log = {f"train_epoch_{k}": v for k, v in epoch_losses.items()}
                with torch.autograd.profiler.record_function("training_epoch_log_metrics"):
                    self.experiment_logger.log_metrics(epoch_metrics_to_log, step=self.epoch)

                train_s = time.time() - epoch_t0

                # Synchronize before validation (if distributed)
                if self.is_distributed:
                    sync_across_processes()

                # Validation
                val_t0 = time.time()
                val_losses = self.validate()
                val_s = time.time() - val_t0
                self._record_epoch_timing(
                    epoch, epoch_start, n_batches, n_samples, train_s, val_s
                )
                if val_losses and self.is_main:
                    val_loss = val_losses['total_loss']
                    if self.mode == 'pretrain' and 'particle_id_acc' in val_losses:
                        logger.info(
                            f"Epoch {epoch+1} - Val Loss: {val_loss:.4f}, "
                            f"Val Particle ID Acc: {val_losses['particle_id_acc']:.4f}"
                        )
                    else:
                        logger.info(f"Epoch {epoch+1} - Val Loss: {val_loss:.4f}")
                    self.experiment_logger.log_metrics({f"val_{k}": v for k, v in val_losses.items()}, step=self.step)
                    self.experiment_logger.log_metrics({f"val_epoch_{k}": v for k, v in val_losses.items()}, step=self.epoch+1)

                    # Save best model
                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        self.save_checkpoint(f"best_model.pt")

                # Save periodic checkpoint
                if (epoch + 1) % 10 == 0:
                    self.save_checkpoint(f"checkpoint_epoch_{epoch+1}.pt")

                # Synchronize before next epoch (if distributed)
                if self.is_distributed:
                    sync_across_processes()

        if self.profile and prof is not None:
            self._report_profile(prof)

        self.timing["end_time"] = self._now_iso()
        self.timing["elapsed_s"] = round(time.time() - self._train_start, 3)
        self._write_timing()

        if self.is_main:
            logger.info(
                f"Training completed in {self.timing['elapsed_s']:.1f}s "
                f"(mean {self.timing['mean_it_per_sec'] or 0:.2f} it/s)"
            )
        self.save_checkpoint("final_model.pt")
