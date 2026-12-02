from functools import partial

import polars as pl
import torch
from torch.utils.data import DataLoader

from model_files.old_model.data import ClientDataset, build_sequences, collate
from model_files.old_model.run import move_transactions


def dataloader_adapter(fake_clients, batch_args):
    dataset = build_sequences(
        fake_clients.to_pandas(), batch_args["metadata"], batch_args["keys"], require_grad=True
    )

    dataloader = DataLoader(
        ClientDataset(dataset, fake_clients["client_id"].unique().cast(pl.String).to_list()),
        batch_size=batch_args["batch_size"],
        shuffle=batch_args["shuffle"],
        generator=torch.Generator().manual_seed(batch_args["seed"]),
        num_workers=0,
        collate_fn=partial(collate, keys=batch_args["keys"]),
    )
    return dataloader, dataset


def model_adapter(model, batch, batch_args):
    embed = model.encode(move_transactions(batch, batch_args["device"]))
    logits = model.classifier(embed)
    return logits


def grad_adapter(model, key, batch, model_adapter):
    logits = model_adapter(model, batch)
    probab = torch.softmax(logits, dim=-1)

    input_list = batch["original_inputs"][key]
    grad = torch.autograd.grad(inputs=input_list, outputs=probab[:, 1].sum(), allow_unused=True)
    return grad
