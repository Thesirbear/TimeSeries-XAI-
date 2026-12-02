import numpy as np
import polars as pl
import torch
from tqdm import tqdm


def get_windows(df, step, window_size, key):
    df_window = df.with_columns(
        pl.when((pl.int_range(pl.len()) >= step) & (pl.int_range(pl.len()) < step + window_size))
        .then(pl.col(key))
        .otherwise(0)
        .alias(key)
    )

    df_nwindow = df.with_columns(
        pl.when((pl.int_range(pl.len()) >= step) & (pl.int_range(pl.len()) < step + window_size))
        .then(0)
        .otherwise(pl.col(key))
        .alias(key)
    )
    return df_window, df_nwindow


def get_client(df, id):
    return df.filter(pl.col("client_id").eq(id))


@torch.inference_mode()
def score_model(model, client, dataloader_adapter, model_adapter):
    model.eval()
    dataloader = dataloader_adapter(client)[0]
    frames = []
    for batch in dataloader:
        logits = model_adapter(model, batch)
        probab = logits.softmax(dim=-1).cpu().numpy()
        frames.append(
            pl.DataFrame(
                {
                    "client_id": batch["client_id"],
                    "target": batch["target"].numpy(),
                    "logit_0": logits[:, 0].cpu().numpy(),
                    "logit_1": logits[:, 1].cpu().numpy(),
                    "probab_0": probab[:, 0],
                    "probab_1": probab[:, 1],
                    "n_transactions": batch["lengths"].numpy(),
                }
            )
        )

    frame = pl.concat(frames, how="vertical")
    return frame


def make_fake_clients_ig(df, series_tuple, key):
    result = []
    current = df.clone()

    for series, name in series_tuple:
        result.append(current.with_columns(pl.lit(name).alias("client_id"), series.alias(key)))

    return pl.concat(result, how="vertical")


def create_client_series_ig(df_client, window_size, key, IG_PRECISION, client):

    path = torch.linspace(0, 1, IG_PRECISION)
    result = []
    name = f"{client} {window_size}"

    reps = range(len(df_client[key]) - window_size + 1)
    for rep in reps:
        df_window, df_nwindow = get_windows(df_client, rep, window_size, key)
        values_window = df_window[key].to_torch()
        values_nwindow = df_nwindow[key].to_torch()

        for idx, x in enumerate(path):
            value = values_nwindow + values_window * x
            result += [(pl.Series(key, value), f"{name} {rep} {idx}")]
    return result


def run_ig_faster(
    model,
    dfs,
    key,
    window_size: None | float,
    dataloader_adapter,
    model_adapter,
    grad_adapter,
    seed=42,
    IG_PRECISION=50,
):

    if isinstance(window_size, int) and np.abs(window_size) > 1:
        raise RuntimeError(
            "Размер окна задается в процентном соотношении, численно размер указывать нельзя!"
        )

    torch.manual_seed(seed)
    cur_window_size = None
    values = {}
    fake_clients = pl.DataFrame()
    for df_client in tqdm(dfs, desc="Collecting all-set"):
        if window_size is None:
            cur_window_size = len(df_client[key])
        else:
            cur_window_size = int(len(df_client[key]) * window_size)

        fake_clients = pl.concat(
            [
                fake_clients,
                make_fake_clients_ig(
                    df_client,
                    create_client_series_ig(
                        df_client, cur_window_size, key, IG_PRECISION, df_client["client_id"][0]
                    ),
                    key,
                ),
            ],
            how="vertical",
        )
        values[df_client["client_id"][0]] = df_client[key].to_torch()

    Dataloader, dataset = dataloader_adapter(fake_clients)

    all_attributions = {}
    for batch in tqdm(Dataloader, desc="Batching throw dataloader"):
        grad = grad_adapter(model, batch, model_adapter, key)
        for idx, client in enumerate(batch["client_id"]):
            client_cur, window_size_cur, id_window, ig_id = client.split()
            window_size_cur, ig_id, id_window = int(window_size_cur), int(ig_id), int(id_window)
            if client_cur not in all_attributions:
                all_attributions[f"{client_cur}"] = torch.zeros(
                    (
                        values[client_cur].shape[0] - window_size_cur + 1,
                        IG_PRECISION,
                        values[client_cur].shape[0],
                    )
                )

            all_attributions[f"{client_cur}"][id_window, ig_id, :] = grad[idx]

    # print(all_attributions['10345'].shape)
    for client in all_attributions:
        grads = torch.as_tensor(all_attributions[client])

        avg_grads = (grads[:, :-1, :] + grads[:, 1:, :]) / 2

        integrated = avg_grads.mean(dim=1)

        n = values[client].numel()
        w = n if window_size is None else int(window_size * n)

        delta = torch.zeros_like(integrated)

        original = values[client].to(dtype=integrated.dtype, device=integrated.device)

        for start in range(integrated.shape[0]):
            delta[start, start : start + w] = original[start : start + w]

        all_attributions[client] = integrated * delta
    return all_attributions
