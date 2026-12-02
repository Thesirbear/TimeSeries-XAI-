import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import polars as pl
import torch
from torch.utils.data import DataLoader

from model_files.new_models.alfa.data import SequenceDataset, category_series, collate
from model_files.new_models.alfa.training import autocast, logits, move


def prepare_xai(dataset, features, config, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    prep = features["preparation"]
    metadata = features["metadata"]

    cat_names = list(prep["categorical"])
    num_names = list(prep["numerical"])

    # Preserve source row identifiers
    if "source_row" not in dataset.columns:
        if "transaction_number" in dataset.columns:
            dataset = dataset.with_columns(
                pl.col("transaction_number").cast(pl.Int64).alias("source_row")
            )
        else:
            dataset = dataset.with_row_index("source_row")

    frame = dataset.to_pandas()
    frame["client_id"] = frame["client_id"].astype(str)

    # Original sequence lengths
    counts = frame.groupby("client_id").size()

    # Filter short sequences
    eligible = counts[counts >= config["data"]["min_transactions"]].index

    frame = frame[frame["client_id"].isin(eligible)].copy()

    if frame.empty:
        raise ValueError("No eligible clients")

    # Numeric preprocessing
    for name in num_names:
        value = pd.to_numeric(frame[name], errors="coerce")

        if prep["numeric_missing"] == "zero":
            value = value.fillna(0)

        if not np.isfinite(value.to_numpy(dtype=float)).all():
            raise ValueError(f"Nonfinite numeric feature: {name}")

        if prep["numerical"][name]["transform"] == "integer":
            value = value.astype(np.int64)

        frame[name] = value

    # Original chronological ordering
    frame = frame.sort_values(
        ["client_id", "days_till_last_transaction"],
        ascending=[True, False],
        kind="stable",
    )

    # Original sequence cropping
    rank = frame.groupby("client_id")["days_till_last_transaction"].rank(
        method="first",
        ascending=True,
    )

    frame = frame[rank <= config["data"]["max_transactions"]].copy()

    if frame.empty:
        raise ValueError("No transactions after cropping")

    # Encode categorical features using original metadata
    cats = np.column_stack(
        [
            category_series(frame[name])
            .map(metadata[name])
            .fillna(prep["unknown_id"])
            .to_numpy(dtype=np.int32)
            for name in cat_names
        ]
    )

    # Numerical features
    nums = frame[num_names].to_numpy(dtype=np.float32)

    rows = frame["source_row"].to_numpy(dtype=np.int64)

    # Create client index
    clients = []
    offset = 0

    for cid, group in frame.groupby("client_id", sort=False):
        length = len(group)

        if group["target"].nunique() != 1 or not group["target"].isin([0, 1]).all():
            raise ValueError(f"Invalid target for {cid}")

        clients.append(
            {
                "client_id": cid,
                "target": int(group["target"].iloc[0]),
                "split": "test",
                "part": "data",
                "start": offset,
                "length": length,
                "original_length": int(counts[cid]),
            }
        )

        offset += length

    # Save arrays
    np.save(root / "data_cat.npy", cats)
    np.save(root / "data_num.npy", nums)
    np.save(root / "data_row.npy", rows)

    pd.DataFrame(clients).to_parquet(
        root / "clients.parquet",
        index=False,
    )

    # Preserve original features and metadata
    with open(root / "features.json", "w") as f:
        json.dump(features, f, indent=4)

    return root


def collate_xai(items):
    inputs = {}

    for name in items[0]["fields"]:
        tensors = [item["fields"][name] for item in items]

        if tensors[0].is_floating_point():
            for tensor in tensors:
                tensor.requires_grad_(True)

            inputs[name] = tensors

    batch = collate(items)

    batch["source_row"] = [item["source_row"] for item in items]

    batch["original_inputs"] = inputs

    return batch


def dataloader_adapter(
    dataset,
    config_orig,
    path_for_data,
    features,
    device,
    batch_size,
):
    root = Path(path_for_data) / uuid4().hex

    root = prepare_xai(
        dataset=dataset,
        features=features,
        config=config_orig,
        root=root,
    )

    seqdata = SequenceDataset(
        root=root,
        split="test",
    )

    dataloader = DataLoader(
        seqdata,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_xai,
        num_workers=config_orig["runtime"]["workers"],
        pin_memory=str(device).startswith("cuda"),
    )

    return dataloader, seqdata


def model_adapter(model, batch, config, device):
    with autocast(config, device):
        output = logits(model, move(batch, device)).float()
    return output


def grad_adapter(model, batch, model_adapter, key, device):
    logits = model_adapter(model, batch)
    probab = torch.softmax(logits, dim=-1)

    input_list = batch["original_inputs"][key]

    grad = torch.autograd.grad(
        inputs=input_list,
        outputs=probab[:, 1].sum(),
        allow_unused=False,
    )
    return grad
