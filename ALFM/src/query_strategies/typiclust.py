"""Typiclust query strategy."""

import logging
from typing import Any

import faiss
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from rich.progress import track

from ALFM.src.clustering.kmeans import cluster_features
from ALFM.src.init_strategies.typiclust_init import TypiclustInit
from ALFM.src.query_strategies.base_query import BaseQuery


class Typiclust(BaseQuery):
    """Typiclust active learning strategy.

    As described in Hacohen et al, "Active Learning on a Budget:
    Opposite Strategies Suit High and Low Budgets" (https://arxiv.org/abs/2202.02794).
    Code adapted from https://github.com/avihu111/TypiClust.
    """

    def __init__(
        self, knn: int, min_size: int, max_clusters: int, **params: Any
    ) -> None:
        """Call the superclass constructor."""
        super().__init__(**params)
        self.knn = knn
        self.min_size = min_size
        self.max_clusters = max_clusters

        # check if typiclust init was used and copy the graphs
        init_sampler = params["init_sampler"]

        if isinstance(init_sampler, TypiclustInit):
            if init_sampler.max_clusters != max_clusters:
                logging.warning(
                    "Mismatch in Typiclust max clusters - init: "
                    + f"{init_sampler.max_clusters}, query: {max_clusters}"
                )
                return

            if hasattr(init_sampler, "clust_labels"):
                logging.info("Copying precomputed cluster indices")
                self.clust_labels = init_sampler.clust_labels

    def _typical_vec_id(self, features: NDArray[np.float32], knn: int) -> int:
        if len(features) <= 1 or knn <= 0:
            return 0
        features = np.ascontiguousarray(features, dtype=np.float32)
        index = faiss.IndexFlatL2(features.shape[1])
        use_gpu = getattr(faiss, "get_num_gpus", lambda: 0)() > 0
        if use_gpu:
            if not hasattr(self, "_gpu_res"):
                self._gpu_res = faiss.StandardGpuResources()
            search_index = faiss.index_cpu_to_gpu(self._gpu_res, 0, index)
        else:
            search_index = index

        search_index.add(features)
        distances = search_index.search(features, knn + 1)[0][:, 1:].mean(axis=1)
        return int(distances.argmin())

    def _select_points(
        self,
        features: NDArray[np.float32],
        clust_labels: torch.Tensor,
        num_samples: int,
    ) -> torch.Tensor:
        labeled_pool = torch.from_numpy(self.labeled_pool)
        clust_labels = clust_labels.clone()
        cluster_ids, cluster_sizes = torch.unique(clust_labels, return_counts=True)

        max_cid = int(cluster_ids.max().item()) + 1
        counts_all = torch.bincount(clust_labels[labeled_pool], minlength=max_cid)
        count = counts_all[cluster_ids]

        all_cluster_df = pd.DataFrame(
            dict(
                cluster_id=cluster_ids,
                cluster_size=cluster_sizes,
                existing_count=count,
            )
        ).sort_values(["existing_count", "cluster_size"], ascending=[True, False])

        # Official TypiClust: prioritize clusters with total size > min_size,
        # cycling with while-loop until exact num_samples are selected.
        primary_ids = all_cluster_df[
            all_cluster_df.cluster_size > self.min_size
        ].cluster_id.values
        fallback_ids = all_cluster_df[
            all_cluster_df.cluster_size <= self.min_size
        ].cluster_id.values

        clust_labels[labeled_pool] = -1  # mark labeled samples as seen
        selected = torch.zeros(len(features), dtype=torch.bool)
        selected_count = 0

        for candidate_ids in (primary_ids, fallback_ids):
            if selected_count >= num_samples or len(candidate_ids) == 0:
                continue
            num_c = len(candidate_ids)
            pos = 0
            empty_streak = 0
            while selected_count < num_samples and empty_streak < num_c:
                cid = candidate_ids[pos % num_c]
                pos += 1
                indices = torch.nonzero(clust_labels == cid).flatten()
                if len(indices) == 0:
                    empty_streak += 1
                    continue

                empty_streak = 0
                if len(indices) == 1:
                    vec_id = 0
                else:
                    vectors = features[indices]
                    knn = max(1, min(self.knn, len(indices) // 2))
                    vec_id = self._typical_vec_id(vectors, knn)

                selected[indices[vec_id]] = True
                clust_labels[indices[vec_id]] = -1
                selected_count += 1

        if selected_count != num_samples:
            raise RuntimeError(
                f"Typiclust selected {selected_count} samples, expected {num_samples}"
            )

        return torch.nonzero(selected).flatten()

    def query(self, num_samples: int) -> NDArray[np.bool_]:
        """Select a new set of datapoints to be labeled.

        Args:
            num_samples (int): The number of samples to select.

        Returns:
            NDArray[np.bool_]: A boolean mask for the selected samples.
        """
        labeled_indices = np.flatnonzero(self.labeled_pool)
        unlabeled_indices = np.flatnonzero(~self.labeled_pool)

        if num_samples > len(unlabeled_indices):
            raise ValueError(
                f"num_samples ({num_samples}) is greater than unlabeled pool size ({len(unlabeled_indices)})"
            )

        num_clusters = min(num_samples + len(labeled_indices), self.max_clusters)

        # Typiclust performs clustering on a fixed embedding space.
        embeddings = torch.from_numpy(self.features)
        # uncomment the line below to cluster featueres from the classifier
        # embeddings = self.model.get_embedding(self.features)
        vectors = F.normalize(embeddings).numpy()  # L2 normalized embeddings

        if not hasattr(self, "clust_labels"):  # check if precomputed
            _, clust_labels = cluster_features(vectors, num_clusters)

            if num_clusters == self.max_clusters:  # save cluster labels
                self.clust_labels = clust_labels

        else:  # load precomputed cluster labels
            clust_labels = self.clust_labels

        selected = self._select_points(vectors, clust_labels, num_samples)
        mask = np.zeros(len(self.features), dtype=bool)
        mask[selected] = True
        return mask
