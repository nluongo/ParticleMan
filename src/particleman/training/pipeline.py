"""End-to-end training run: data, model, trainer, test evaluation.

``run_training`` is what ``scripts/train.py`` (and the ``train`` mode of
``scripts/run.py``) calls with the composed Hydra config. It works for a
single process and for every rank of a distributed launch.
"""

import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

from omegaconf import DictConfig, OmegaConf

from particleman.data import count_events, create_dataloaders, create_datasets
from particleman.loggers import create_logger, flatten_config
from particleman.models import (
    AttentionBiasTransformer,
    EmbeddingType,
    MaskContinuous,
    ParticleConfig,
    ParticleTransformer,
    PhiEncoding,
)
from particleman.training.distributed import (
    cleanup_distributed,
    create_distributed_dataloader,
    is_main_process,
    setup_distributed,
)
from particleman.training.output_manager import OutputManager
from particleman.training.trainer import ParticleTrainer

logger = logging.getLogger(__name__)


def tracking_experiment_name(output_cfg: DictConfig, name: str) -> str:
    """Return the experiment-tracker name, prefixed for MLflow if configured.

    Databricks requires absolute experiment paths (``/Users/<email>/...``), but
    ``experiment_name`` is also the local output directory, so the prefix is
    applied only to the name sent to MLflow.
    """
    prefix = output_cfg.get("mlflow_experiment_prefix")
    if output_cfg.get("experiment_logger") == "mlflow" and prefix:
        return f"{str(prefix).rstrip('/')}/{name}"
    return name


def build_model_config(cfg: DictConfig) -> ParticleConfig:
    """Build the ``ParticleConfig`` from the ``model``/``training``/``data`` configs."""
    embedding_type = (
        EmbeddingType.JOINT if cfg.model.embedding == "joint" else EmbeddingType.CONCAT
    )
    if cfg.model.phi_encoding == "sincos":
        phi_encoding = PhiEncoding.SINCOS
    elif cfg.model.phi_encoding == "none":
        phi_encoding = PhiEncoding.NONE
    else:
        phi_encoding = PhiEncoding.RAW

    preproc = cfg.data.get("preprocessing", {})
    eta_cut = preproc.get("eta_cut", 5.0)

    return ParticleConfig(
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        n_layers=cfg.model.n_layers,
        d_ff=cfg.model.d_ff,
        dropout=cfg.model.dropout,
        max_particles=preproc.get("max_particles", 200),
        n_particle_types=16,  # 0-15 particle categories
        mask_prob=cfg.training.mask_prob,
        mask_continuous=MaskContinuous(cfg.training.mask_continuous),
        mask_continuous_std=cfg.training.mask_continuous_std,
        mask_pt_value=cfg.training.mask_pt_value,
        mask_eta_value=cfg.training.mask_eta_value,
        mask_phi_value=cfg.training.mask_phi_value,
        embedding_type=embedding_type,
        phi_encoding=phi_encoding,
        # Feature ranges based on preprocessing
        pt_range=(0.0, 500.0),  # pT in GeV after scaling
        eta_range=(-eta_cut, eta_cut),
        phi_range=(-3.14159, 3.14159),
        angular_attention_bias=cfg.model.angular_attention_bias,
        bias_hidden_dim=cfg.model.bias_hidden_dim,
        n_event_types=cfg.data.get("n_event_types", 0),
        event_label_mask_prob=cfg.training.event_label_mask_prob,
    )


def run_training(cfg: DictConfig) -> None:
    """
    Train a model as described by the composed config, then evaluate it on
    the test split.

    Args:
        cfg: Composed root config (``configs/config.yaml`` or another root)
    """
    # Setup distributed environment (returns rank=0, world_size=1 for single GPU)
    rank, world_size, device = setup_distributed(
        backend=cfg.distributed.backend,
        timeout_s=cfg.distributed.get("timeout_s", 60),
    )
    is_distributed = world_size > 1
    main_process = is_main_process(rank)

    # Create output manager only on main process
    output: Optional[OutputManager] = None
    if main_process:
        logger.info(f"Resolved configuration:\n{OmegaConf.to_yaml(cfg)}")
        logger.info("=" * 70)
        logger.info("ParticleMan Training")
        logger.info("=" * 70)

        output = OutputManager(
            experiment_name=cfg.output.experiment_name,
            timestamp=cfg.output.timestamp,
            run_name=cfg.output.run_name,
            base_dir=cfg.output.output_dir,
            machine=cfg.cluster.machine_name,
        )
        output.setup_logging()
        # Save job info if running in PBS/SLURM
        output.save_job_info()

        logger.info(f"Experiment: {output.experiment_name}")
        logger.info(f"Run: {output.run_name}")
        logger.info(f"Output directory: {output.run_dir}")
        if is_distributed:
            logger.info(f"Distributed training: world_size={world_size}")
        logger.info(f"Device: {device}")

        source = cfg.data.get("source", {})
        preproc = cfg.data.get("preprocessing", {})
        collections = cfg.data.get("collections", {})
        enabled_collections = [
            name for name, c in collections.items() if c.get("enabled", True)
        ]
        logger.info(f"Source type: {source.get('type', 'root')}")
        logger.info(f"Files: {source.get('files', [])}")
        logger.info(f"Enabled collections: {enabled_collections}")
        logger.info(f"Max particles per event: {preproc.get('max_particles', 200)}")

    # Get max_events from config (can be None for all events)
    max_events = cfg.data.get("max_events", None)

    # Input files and available events (metadata only; main process only)
    available_events: Optional[int] = None
    n_input_files: Optional[int] = None
    if main_process:
        try:
            event_count = count_events(cfg.data)
        except Exception as e:
            logger.error(f"Failed to count input events: {e}")
            logger.error("Make sure the data files exist and the config is correct.")
            cleanup_distributed()
            raise
        available_events = event_count.total
        n_input_files = event_count.n_files
        logger.info(f"Input files: {n_input_files}")
        logger.info(f"Available events: {available_events}")
        n_used = event_count.n_used(max_events)
        if n_used < available_events:
            logger.info(
                f"Using {n_used} of {available_events} events (data.max_events)"
            )
        logger.info("Creating dataloaders...")

    try:
        if is_distributed:
            # Create datasets, then wrap them with a distributed sampler
            train_dataset, val_dataset, test_dataset = create_datasets(
                cfg.data,
                max_events=max_events,
            )
            seed = cfg.data.get("split", {}).get("seed", 42)
            loaders = [
                create_distributed_dataloader(
                    dataset,
                    batch_size=cfg.training.batch_size,
                    shuffle=shuffle,
                    num_workers=cfg.training.num_workers,
                    persistent_workers=cfg.training.persistent_workers,
                    rank=rank,
                    world_size=world_size,
                    drop_last=shuffle,
                    seed=seed,
                )
                for dataset, shuffle in (
                    (train_dataset, True),
                    (val_dataset, False),
                    (test_dataset, False),
                )
            ]
            train_loader, val_loader, test_loader = loaders
        else:
            train_loader, val_loader, test_loader = create_dataloaders(
                cfg.data,
                batch_size=cfg.training.batch_size,
                num_workers=cfg.training.num_workers,
                persistent_workers=cfg.training.persistent_workers,
                max_events=max_events,
            )
    except Exception as e:
        if main_process:
            logger.error(f"Failed to create dataloaders: {e}")
            logger.error("Make sure the data files exist and the config is correct.")
        cleanup_distributed()
        raise

    if main_process:
        logger.info(f"Train batches: {len(train_loader)}")
        logger.info(f"Val batches: {len(val_loader)}")
        logger.info(f"Test batches: {len(test_loader)}")
        if is_distributed:
            logger.info(f"Effective batch size: {cfg.training.batch_size * world_size}")

        # Get a sample batch to verify data
        logger.info("Verifying data loading...")
        sample_batch = next(iter(train_loader))
        logger.info("Batch shapes:")
        for key in ("pt", "eta", "phi", "particle_id", "mask"):
            logger.info(f"  {key}: {sample_batch[key].shape}")
        n_particles = sample_batch["mask"].sum(dim=1).float()
        logger.info(
            f"Particles per event: mean={n_particles.mean():.1f}, "
            f"min={n_particles.min():.0f}, max={n_particles.max():.0f}"
        )

    model_config = build_model_config(cfg)
    model_config_dict = asdict(model_config)

    if main_process:
        logger.info("Model configuration:")
        logger.info(f"  Embedding type: {model_config.embedding_type.value}")
        logger.info(f"  Phi encoding: {model_config.phi_encoding.value}")
        logger.info(f"  d_model: {model_config.d_model}")
        logger.info(f"  d_ff: {model_config.d_ff}")
        logger.info(f"  n_heads: {model_config.n_heads}")
        logger.info(f"  n_layers: {model_config.n_layers}")
        logger.info(f"  mask_prob: {model_config.mask_prob}")
        logger.info(f"  mask_mode: {cfg.training.mask_mode}")
        logger.info(f"  mask_continuous: {model_config.mask_continuous.value}")
        if model_config.mask_continuous == MaskContinuous.NOISE:
            logger.info(f"  mask_continuous_std: {model_config.mask_continuous_std}")
        else:
            logger.info(
                "  mask_{pt,eta,phi}_value: "
                f"{model_config.mask_pt_value}, {model_config.mask_eta_value}, "
                f"{model_config.mask_phi_value}"
            )
        logger.info(f"  lr_schedule: {cfg.training.lr_schedule}")
        shuffle_particles = cfg.data.get("preprocessing", {}).get(
            "shuffle_particles", True
        )
        if cfg.training.mask_mode != "random" and shuffle_particles:
            logger.warning(
                f"training.mask_mode={cfg.training.mask_mode} fixes masks by "
                "particle position, but particle order is reshuffled on every "
                "read, so the masked particles still change. Set "
                "data.preprocessing.shuffle_particles=false for truly fixed masks."
            )
        logger.info("Creating model...")

    model: ParticleTransformer
    if cfg.model.angular_attention_bias:
        model = AttentionBiasTransformer(model_config)
    else:
        model = ParticleTransformer(model_config)
    n_params = sum(p.numel() for p in model.parameters())
    if main_process:
        logger.info(f"Model parameters: {n_params:,}")

    # Hyperparameters for logging
    training_config_dict: Dict[str, Any] = {
        "trainer_class": "ParticleTrainer",
        "max_events": max_events,
        "available_events": available_events,
        "n_input_files": n_input_files,
        "batch_size": cfg.training.batch_size,
        "effective_batch_size": cfg.training.batch_size * world_size,
        "lr": cfg.training.lr,
        "weight_decay": cfg.training.weight_decay,
        "lr_schedule": cfg.training.lr_schedule,
        "mask_mode": cfg.training.mask_mode,
        "mask_continuous": cfg.training.mask_continuous,
        "mask_continuous_std": cfg.training.mask_continuous_std,
        "mask_pt_value": cfg.training.mask_pt_value,
        "mask_eta_value": cfg.training.mask_eta_value,
        "mask_phi_value": cfg.training.mask_phi_value,
        "mask_seed": cfg.training.mask_seed,
        "epochs": cfg.training.epochs,
        "num_params": n_params,
        "world_size": world_size,
        "gradient_accumulation_steps": cfg.training.gradient_accumulation_steps,
        "train_dataset_size": len(train_loader.dataset),  # type: ignore[arg-type]
        "val_dataset_size": len(val_loader.dataset),  # type: ignore[arg-type]
        "test_dataset_size": len(test_loader.dataset),  # type: ignore[arg-type]
    }

    # Every leaf of the resolved Hydra config, e.g. ``data.preprocessing.pt_scale``
    hydra_config = OmegaConf.to_container(cfg, resolve=True, enum_to_str=True)
    assert isinstance(hydra_config, dict)
    full_config_params = flatten_config(hydra_config)

    # Save config and create the experiment logger (main process only)
    train_experiment_logger = None
    config_path: Optional[Path] = None
    if output is not None:
        config_path = output.save_config(
            {
                "model": model_config_dict,
                "training": training_config_dict,
                "hydra_config": hydra_config,
            }
        )
        train_experiment_logger = create_logger(
            cfg.output.experiment_logger,
            experiment_name=tracking_experiment_name(
                cfg.output, cfg.output.experiment_name
            ),
            run_name=output.run_name,
            async_logging=cfg.output.async_logging,
        )
        train_experiment_logger.log_params(model_config_dict)
        train_experiment_logger.log_params(training_config_dict)
        train_experiment_logger.log_params({"machine": cfg.cluster.machine_name})
        train_experiment_logger.log_params(full_config_params)
        # Untruncated copy of the config (params cap long values)
        train_experiment_logger.log_artifact(str(config_path))
        logger.info("Creating trainer...")

    save_dir = output.checkpoint_dir if output else None
    profile_dir = output.run_dir / "profiler" if output else None
    pretrained = cfg.training.pretrained_checkpoint

    trainer = ParticleTrainer(
        model=model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        num_epochs=cfg.training.epochs,
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
        device=device,
        rank=rank,
        world_size=world_size,
        log_interval=cfg.output.log_interval,
        save_dir=save_dir,
        experiment_logger=train_experiment_logger,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        profile=cfg.training.profile,
        profile_dir=profile_dir,
        pretrained_checkpoint=Path(pretrained) if pretrained else None,
        mode=cfg.training.mode,
        timing_path=output.run_dir / "timing.json" if output else None,
        lr_schedule=cfg.training.lr_schedule,
        mask_mode=cfg.training.mask_mode,
        mask_seed=cfg.training.mask_seed,
    )

    if main_process:
        logger.info(f"Training device: {trainer.device}")
        logger.info(f"Checkpoint directory: {save_dir}")
        logger.info(f"\nStarting training for {cfg.training.epochs} epochs...")
        logger.info("=" * 70)

    try:
        trainer.train()
    except KeyboardInterrupt:
        if main_process:
            logger.info("\nTraining interrupted by user")
        trainer.save_checkpoint("interrupted_checkpoint.pt")
    except Exception as e:
        if main_process:
            logger.error(f"Training failed: {e}")
        raise
    finally:
        if train_experiment_logger:
            train_experiment_logger.close()

    # Final evaluation on the test set (all processes participate to avoid timeout)
    if main_process:
        logger.info("\n" + "=" * 70)
        logger.info("Evaluating on test set...")
    test_losses = trainer.evaluate(test_loader)

    if output is not None:
        test_experiment_logger = create_logger(
            cfg.output.experiment_logger,
            experiment_name=tracking_experiment_name(
                cfg.output, f"{cfg.output.experiment_name}_test"
            ),
            run_name=output.run_name,
            async_logging=cfg.output.async_logging,
        )
        test_experiment_logger.log_params(model_config_dict)
        test_experiment_logger.log_params(training_config_dict)
        test_experiment_logger.log_params({"machine": cfg.cluster.machine_name})
        test_experiment_logger.log_params(full_config_params)

        logger.info("Test Results:")
        logger.info(f"  Total Loss: {test_losses['total_loss']:.4f}")
        logger.info(f"  pT Loss: {test_losses['pt_loss']:.4f}")
        logger.info(f"  eta Loss: {test_losses['eta_loss']:.4f}")
        logger.info(f"  phi Loss: {test_losses['phi_loss']:.4f}")
        logger.info(f"  Particle ID Loss: {test_losses['particle_id_loss']:.4f}")
        logger.info(
            f"  Particle ID Accuracy: {test_losses.get('particle_id_acc', 0.0):.4f}"
        )

        test_experiment_logger.log_metrics(test_losses, step=0)
        test_experiment_logger.close()

        output.save_summary(test_losses, timing=trainer.timing)

        logger.info("\n" + "=" * 70)
        logger.info("Training complete!")
        logger.info(f"All outputs saved to: {output.run_dir}")
        logger.info("=" * 70)

    cleanup_distributed()
