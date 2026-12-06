"""Feature extraction and caching using pretraing backbones."""

import logging
import os
import warnings
from typing import Any
from typing import Callable

import h5py
import hydra
import numpy as np
import pytorch_lightning as pl
import torch
from numpy.typing import NDArray
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from ALFM.src.datasets.factory import create_dataset
from ALFM.src.datasets.registry import DatasetType
from ALFM.src.models.backbone_wrapper import BackboneWrapper
from ALFM.src.models.factory import create_model
from ALFM.src.models.internal_dropout import DropoutBackboneWrapper
from ALFM.src.models.internal_dropout import MemmapPredictionWriter
from ALFM.src.models.internal_dropout import dropout_cache_complete
from ALFM.src.models.internal_dropout import dropout_cache_paths
from ALFM.src.models.internal_dropout import write_dropout_metadata
from ALFM.src.models.registry import ModelType
from ALFM.src.run.utils import SharedMemoryWriter


warnings.simplefilter("ignore")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
torch.set_float32_matmul_precision("medium")  # type: ignore[no-untyped-call]


def check_existing_features(vector_file: str, split: str) -> bool:
    """Check if the features for the specified split already exist.

    Args:
        vector_file (str): Path to the HDF file containing the features.
        split (str): Split name, either 'train' or 'test'.

    Raises:
        RuntimeError: If the features for the specified split already exist in the HDF file.
    """
    if os.path.exists(vector_file):
        with h5py.File(vector_file, "r") as fh:
            return split in fh.keys()

    return False


def save_vectors(
    features: NDArray[np.float32],
    labels: NDArray[np.int64],
    vector_file: str,
    split: str,
) -> None:
    """Save the extracted features to an HDF file.

    Args:
        features (NDArray[np.float32]): Extracted features as a NumPy array.
        labels (NDArray[np.int64]): Image labels as a NumPy array.
        vector_file (str): Path to the HDF file to save the features.
        split (str): Split name, either 'train' or 'test'.
    """
    with h5py.File(vector_file, "a") as fh:
        fh.create_dataset(f"{split}/features", data=features)
        fh.create_dataset(f"{split}/labels", data=labels)


def extract_features(
    dataset_cfg: DictConfig,
    train: bool,
    model_cfg: DictConfig,
    dataset_dir: str,
    model_dir: str,
    feature_dir: str,
    dataloader: Callable[..., DataLoader[Any]],
    trainer_cfg: DictConfig,
) -> None:
    """Extract features from the dataset using the specified pretrained model and save them to disk.

    Args:
        dataset_cfg (DictConfig): Config representing the dataset to use.
        train (bool): True if extracting features for the training set, False for the test set.
        model_cfg (DictConfig): Config representing the pretrained model to use.
        dataset_dir (str): Path to the directory containing the dataset.
        model_dir (str): Path to the directory containing the model cache.
        feature_dir (str): Path to the directory where extracted features will be saved.
        dataloader (Callable[..., DataLoader[Any]]): Callable to create DataLoader for the dataset.
        trainer_cfg (pl.Trainer): PyTorch Lightning Trainer config for feature extraction.
    """
    dataset_type = DatasetType[dataset_cfg.name]
    model_type = ModelType[model_cfg.name]

    split = "train" if train else "test"
    dst_dir = os.path.join(feature_dir, f"{dataset_type.name}")
    vector_file = os.path.join(dst_dir, f"{model_type.name}.hdf")
    os.makedirs(dst_dir, exist_ok=True)

    if check_existing_features(vector_file, split):
        logging.warn(
            f"{split} features have already been computed for the {dataset_type.name}"
            + f" dataset with the {model_type.name} model"
        )
        return  # skip feature extraction

    model, transform = create_model(model_type, cache_dir=model_dir)
    dataset = create_dataset(
        dataset_type, root=dataset_dir, train=train, transform=transform
    )

    model = BackboneWrapper(model)
    shm_writer = SharedMemoryWriter(
        len(dataset), dataset_cfg.num_classes, model_cfg.num_features
    )

    prog_bar = pl.callbacks.RichProgressBar()
    trainer = hydra.utils.instantiate(trainer_cfg, callbacks=[shm_writer, prog_bar])
    trainer.predict(model, dataloader(dataset), return_predictions=False)
    trainer.strategy.barrier()

    if trainer.local_rank == 0:
        features, labels = shm_writer.get_predictions()
        save_vectors(features, labels, vector_file, split)
        del features, labels  # release SharedMemory buffer views before close (Windows)
        shm_writer.close()

    trainer.strategy.barrier()


def extract_dropout_features(
    dataset_cfg: DictConfig,
    model_cfg: DictConfig,
    dropout_cfg: DictConfig,
    dataset_dir: str,
    model_dir: str,
    feature_dir: str,
    dataloader: Callable[..., DataLoader[Any]],
    trainer_cfg: DictConfig,
) -> None:
    """Extract ``m`` internal-encoder dropout embeddings per pool image (drop_mixing).

    The frozen backbone is run ``m`` times per image with dropout (rate ``rho``)
    applied *inside* its transformer blocks; every weight stays frozen and every
    normalization layer stays in eval mode. Embeddings have the same dimensionality
    as the main features and are cached as a memory-mapped ``(N, m, D)`` ``.npy``
    file (``float16`` by default) plus a ``.json`` metadata file, next to the main
    ``{model}.hdf`` features. Only the training split (the AL pool) is extracted.

    Args:
        dataset_cfg (DictConfig): Config representing the dataset to use.
        model_cfg (DictConfig): Config representing the pretrained model to use.
        dropout_cfg (DictConfig): ``dropout_features`` config (m, rho, mode, ...).
        dataset_dir (str): Path to the directory containing the dataset.
        model_dir (str): Path to the directory containing the model cache.
        feature_dir (str): Path to the directory where extracted features are saved.
        dataloader (Callable[..., DataLoader[Any]]): Callable to create a DataLoader.
        trainer_cfg (DictConfig): PyTorch Lightning Trainer config.
    """
    dataset_type = DatasetType[dataset_cfg.name]
    model_type = ModelType[model_cfg.name]

    m = int(dropout_cfg.drop_mixing_m)
    rho = float(dropout_cfg.encoder_drop_rate)
    dtype = str(dropout_cfg.dtype)
    raw_last_k = dropout_cfg.get("last_k_blocks", None)
    last_k = None if raw_last_k is None else int(raw_last_k)

    dst_dir = os.path.join(feature_dir, f"{dataset_type.name}")
    vector_file = os.path.join(dst_dir, f"{model_type.name}.hdf")
    npy_path, meta_path = dropout_cache_paths(vector_file, m, rho, "train", last_k)
    os.makedirs(dst_dir, exist_ok=True)

    if dropout_cache_complete(vector_file, m, rho, last_k_blocks=last_k) and not dropout_cfg.overwrite:
        logging.warning(
            f"Internal-dropout features (m={m}, rho={rho}, last_k_blocks={last_k}) "
            + f"have already been computed for the {dataset_type.name} dataset with the "
            + f"{model_type.name} model"
        )
        return  # skip feature extraction

    pl.seed_everything(int(dropout_cfg.seed), workers=True)
    model, transform = create_model(model_type, cache_dir=model_dir)
    dataset = create_dataset(
        dataset_type, root=dataset_dir, train=True, transform=transform
    )

    wrapper = DropoutBackboneWrapper(
        model, m, rho, str(dropout_cfg.mode), dtype, last_k_blocks=last_k
    )
    partial_path = npy_path.replace(".npy", ".partial.npy")
    writer = MemmapPredictionWriter(
        partial_path, (len(dataset), m, model_cfg.num_features), dtype
    )

    prog_bar = pl.callbacks.RichProgressBar()
    trainer = hydra.utils.instantiate(trainer_cfg, callbacks=[writer, prog_bar])
    trainer.predict(wrapper, dataloader(dataset), return_predictions=False)
    trainer.strategy.barrier()
    writer.close()

    if trainer.global_rank == 0:
        os.replace(partial_path, npy_path)
        write_dropout_metadata(
            meta_path,
            {
                "complete": True,
                "dataset": dataset_type.name,
                "backbone": model_type.name,
                "split": "train",
                "shape": [len(dataset), m, int(model_cfg.num_features)],
                "drop_mixing_m": m,
                "encoder_drop_rate": rho,
                "last_k_blocks": wrapper.controller.last_k_blocks,
                "dtype": dtype,
                "mode": wrapper.controller.mode,
                "perturbed_modules": wrapper.controller.perturbed_modules,
                "seed": int(dropout_cfg.seed),
                "main_features": vector_file,
            },
        )
        logging.info(f"Saved internal-dropout features to '{npy_path}'")

    trainer.strategy.barrier()
