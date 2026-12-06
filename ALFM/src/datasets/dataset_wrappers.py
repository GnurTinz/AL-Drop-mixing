"""Wrapper functions to standardize vision datasets."""


import glob
import io
import os
from typing import Any
from typing import List
from typing import Optional
from typing import Tuple

import numpy as np
from PIL import Image

# from bcv.datasets.biology.icpr2020_pollen import ICPR2020Pollen
# from bcv.datasets.cell_biology.bbbc.bbbc048_cell_cycle import BBBC048CellCycleDataset
# from bcv.datasets.cell_biology.iicbu2008_hela import IICBU2008HeLa
# from bcv.datasets.cytology.blood_smear.acevedo_et_al_2020 import BloodSmearDataSet
# from bcv.datasets.cytology.blood_smear.malaria import MalariaDataset
# from bcv.datasets.cytology.pap_smear.hussain_et_al_2019 import Hussain2019Dataset
# from bcv.datasets.cytology.pap_smear.plissiti_et_al_2018 import Plissiti2018Dataset
# from bcv.datasets.dermoscopy.ham10000 import HAM10000Dataset
# from bcv.datasets.fundoscopy.diabetic_retinopathy import DiabeticRetinopathyDataset
# from bcv.datasets.pathology.amyloid_beta.tang_et_al_2019 import AmyloidBeta2019Dataset
# from bcv.datasets.pathology.idr0042_upenn_heart import UPennHeart2018Dataset
# from bcv.datasets.pathology.iicbu2008_lymphoma import IICBU2008Lymphoma
# from bcv.datasets.pathology.kather_et_al_2016 import ColorectalHistologyDataset
# from bcv.datasets.pathology.mhist import MHist
# from bcv.datasets.pathology.patch_camelyon import PatchCamelyonDataSet
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import DTD
from torchvision.datasets import SVHN
from torchvision.datasets import FGVCAircraft
from torchvision.datasets import Flowers102
from torchvision.datasets import Food101
from torchvision.datasets import ImageFolder
from torchvision.datasets import OxfordIIITPet
from torchvision.datasets import Places365
from torchvision.datasets import StanfordCars
from torchvision.datasets import VisionDataset

from ALFM.src.datasets.utils import CustomImageFolder


class Food101ParquetDataset(Dataset[Any]):
    """Read HuggingFace Parquet shards of Food-101 without loading all images into RAM.

    Supports ``train-*.parquet`` (train split) and ``validation-*.parquet`` /
    ``test-*.parquet`` (test split) under ``<root>/food-101/``. Uses lazy per-worker
    row-group caching so sequential DataLoader iteration is fast and pickle-safe on
    Windows (spawn multiprocessing).
    """

    def __init__(
        self,
        parquet_files: List[str],
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        import pyarrow.parquet as pq

        self.parquet_files = sorted(parquet_files)
        self.transform = transform

        self._rg_map: List[Tuple[int, int]] = []
        self._rg_ends: List[int] = []
        total = 0

        for f_idx, path in enumerate(self.parquet_files):
            meta = pq.ParquetFile(path).metadata
            for rg_idx in range(meta.num_row_groups):
                total += meta.row_group(rg_idx).num_rows
                self._rg_map.append((f_idx, rg_idx))
                self._rg_ends.append(total)

        self._rg_ends_arr = np.asarray(self._rg_ends, dtype=np.int64)
        self._total = total

        # Lazily populated per worker process (not pickled across DataLoader workers)
        self._cached_key: Optional[Tuple[int, int]] = None
        self._cached_images: Any = None
        self._cached_labels: Any = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_cached_key"] = None
        state["_cached_images"] = None
        state["_cached_labels"] = None
        return state

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, index: int) -> Tuple[Any, int]:
        if index < 0:
            index += self._total
        if index < 0 or index >= self._total:
            raise IndexError(index)

        pos = int(np.searchsorted(self._rg_ends_arr, index, side="right"))
        start = 0 if pos == 0 else int(self._rg_ends_arr[pos - 1])
        local_idx = index - start
        key = self._rg_map[pos]

        if self._cached_key != key:
            import pyarrow.parquet as pq

            f_idx, rg_idx = key
            table = pq.ParquetFile(self.parquet_files[f_idx]).read_row_group(
                rg_idx, columns=["image", "label"]
            )
            self._cached_images = table["image"]
            self._cached_labels = table["label"]
            self._cached_key = key

        img_entry = self._cached_images[local_idx].as_py()
        raw_bytes = img_entry["bytes"] if isinstance(img_entry, dict) else img_entry
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        label = int(self._cached_labels[local_idx].as_py())

        if self.transform is not None:
            img = self.transform(img)

        return img, label


class Food101Wrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
    ) -> Any:
        food_dir = os.path.join(root, "food-101")
        split = "train" if train else "test"

        # Prefer local HuggingFace Parquet shards if present in <root>/food-101/
        if os.path.isdir(food_dir) and not os.path.isdir(os.path.join(food_dir, "meta")):
            patterns = ["train-*.parquet"] if train else ["validation-*.parquet", "test-*.parquet"]
            parquet_files: List[str] = []
            for pat in patterns:
                parquet_files.extend(glob.glob(os.path.join(food_dir, pat)))
            if parquet_files:
                return Food101ParquetDataset(parquet_files, transform=transform)

        return Food101(root, split, transform, download=download)


class StanfordCarsWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
    ) -> VisionDataset:
        split = "train" if train else "test"
        return StanfordCars(root, split, transform, download=download)


class FGVCAircraftWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
    ) -> VisionDataset:
        split = "trainval" if train else "test"
        return FGVCAircraft(root, split, transform=transform, download=download)


class DTDWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
    ) -> VisionDataset:
        split = "train" if train else "test"
        return DTD(root, split, partition=1, transform=transform, download=download)


class OxfordIIITPetWrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
    ) -> VisionDataset:
        split = "trainval" if train else "test"
        return OxfordIIITPet(
            root, split, target_types="category", transform=transform, download=download
        )


class Flowers102Wrapper:
    @staticmethod
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
    ) -> VisionDataset:
        split = "train" if train else "test"
        return Flowers102(root, split, transform, download=download)


class SVHNWrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
    ) -> VisionDataset:
        split = "train" if train else "test"
        return SVHN(root, split, transform, download=download)


class DomainNetRealWrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
    ) -> VisionDataset:
        root = os.path.join(root, "domainnet_real")
        file = "real_train.txt" if train else "real_test.txt"
        file = os.path.join(root, file)
        return CustomImageFolder(root, file, transform=transform)


class ImageNet100Wrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
    ) -> VisionDataset:
        split = "train" if train else "val"
        root = os.path.join(root, "imagenet100", split)
        return ImageFolder(root, transform=transform)


class Places365Wrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
    ) -> VisionDataset:
        split = "train-standard" if train else "val"
        if download:  # Check if image archive already extracted
            try:
                Places365(
                    root, split, small=True, transform=transform, download=download
                )
            except RuntimeError:
                download = False
        return Places365(
            root, split, small=True, transform=transform, download=download
        )


class AmyloidBetaBalancedWrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return AmyloidBeta2019Dataset(
            root,
            split=split,
            transform=transform,
            download=download,
            balance_classes="rand_under",
        )


class AmyloidBetaUnbalancedWrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return AmyloidBeta2019Dataset(
            root,
            split=split,
            transform=transform,
            download=download,
            balance_classes=None,
        )


class BloodSmearWrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return BloodSmearDataSet(
            root, split=split, transform=transform, download=download
        )


class CellCycleWrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return BBBC048CellCycleDataset(
            root, split=split, transform=transform, download=download
        )


class ColonPolypsWrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return MHist(root, split=split, transform=transform, download=download)


class ColorectalHistologyWrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return ColorectalHistologyDataset(
            root, split=split, transform=transform, download=download
        )


class DiabeticRetinopathyWrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return DiabeticRetinopathyDataset(
            root, split=split, transform=transform, download=download
        )


class HAM10000Wrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return HAM10000Dataset(
            root, split=split, transform=transform, download=download
        )


class HeartFailureWrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return UPennHeart2018Dataset(
            root, split=split, transform=transform, download=download
        )


class IICBU2008HeLaWrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return IICBU2008HeLa(root, split=split, transform=transform, download=download)


class IICBU2008LymphomaWrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return IICBU2008Lymphoma(
            root, split=split, transform=transform, download=download
        )


class MalariaDatasetWrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return MalariaDataset(root, split=split, transform=transform, download=download)


class PollenWrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return ICPR2020Pollen(root, split=split, transform=transform, download=download)


class PatchCamelyonWrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train" if train else "test"
        return PatchCamelyonDataSet(
            root, split=split, transform=transform, download=download
        )


class PapSmear2018Wrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return Plissiti2018Dataset(
            root, split=split, transform=transform, download=download
        )


class PapSmear2019Wrapper:
    @staticmethod  # don't even ask
    def __call__(
        root: str,
        train: bool,
        transform: Optional[transforms.Compose] = None,
        download: Optional[bool] = False,
    ) -> Dataset:
        split = "train+val" if train else "test"
        return Hussain2019Dataset(
            root, split=split, transform=transform, download=download
        )
