import numpy as np
import polars as pl
import torch

from .ig import score_model


def make_fake_clients(df, attr_order, key, start_id):
    result = []
    current = df.clone()

    result.append(current.with_columns(pl.lit(start_id).alias("client_id")))

    for step, idx in enumerate(attr_order, start=1):
        current[int(idx), key] = 0

        result.append(current.with_columns(pl.lit(start_id + step).alias("client_id")))

    return pl.concat(result, how="vertical")


def MaskingClientFaster(
    attr,
    model,
    df,
    key,
    top_k=None,
    is_signed=False,
    descending=False,
    random=False,
    seed=42,
    **adapters,
):
    "Предполагается что attr является одномерным тензором."
    if len(attr.shape) != 1:
        raise RuntimeError("Masking работает только с одномерными тензорами.")

    torch.manual_seed(seed)

    index = None
    if random:
        index = torch.randperm(len(df[key])).numpy().tolist()
    else:
        index = (
            torch.argsort(attr if is_signed else attr.abs(), stable=True, descending=descending)[
                :top_k
            ]
            .detach()
            .cpu()
            .numpy()
            .tolist()
        )

    df_fake_clients = make_fake_clients(df, index, key, int(df["client_id"][0]))
    value = np.zeros(attr.shape[0] + 1)
    result = score_model(model, df_fake_clients, **adapters)
    for x in range(attr.shape[0] + 1):
        value[x] = result.filter(pl.col("client_id").eq(str(x + int(df["client_id"][0]))))[
            "probab_1"
        ].to_list()[0]
    return value


# def MaskingClientsFaster(
#     attrs, model, df, key, top_k=None, is_signed=False, descending=False, random=False, seed=42, **adapters,
# ):
#     torch.manual_seed(seed)

#     index = None
#     dfs = pl.DataFrame()
#     for idx, attr in tqdm(enumerate(attrs), desc='Collecting all clients Masked dfs...'):
#         if random:
#             index = torch.randperm(len(df[key])).numpy().tolist()
#         else:
#             index = (
#                 torch.argsort(attr if is_signed else attr.abs(), stable=True, descending=descending)[:top_k]
#                 .detach()
#                 .cpu()
#                 .numpy()
#                 .tolist()
#             )

#         df_fake_clients = make_fake_clients(df, index, key, int(df["client_id"][0]))
#         df_fake_clients = df_fake_clients.with_columns(
#             (pl.col("client_id") + " 32 128").alias("client_id")
#         )
#         dfs = pl.concat(
#             [dfs,
#             df_fake_clients.with_columns(
#                 (pl.col("client_id") + f" {df[idx]['client_id'][0]}").alias("client_id")
#             )],
#             how='vertical'
#         )

#     result = score_model(model, dfs, **adapters)
#     values = pl.DataFrame()
#     for idx, attr in tqdm(attr, desc='Collecting all clients masked scores...'):

#         for x in range(attr.shape[0] + 1):
#             values[x] = result.filter(pl.col("client_id").eq(str(x + int(df["client_id"][0]))))[
#                 "probab_1"
#             ].to_list()[0]
#     return values


def RandomFeaturePermutation(model, df, key, seed=42, **adapters):
    torch.manual_seed(seed)

    index = torch.randperm(len(df[key])).numpy().tolist()
    df_copy = df.clone()
    df_copy = df_copy.with_columns(pl.Series(key, df_copy[key].to_torch()[index]))
    return score_model(model, df_copy, **adapters)
