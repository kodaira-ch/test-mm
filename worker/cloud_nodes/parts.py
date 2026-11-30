"""Slicing values for one job of a distributed run, and the part files Gather passes between jobs.

A part file is a safetensors file: every tensor under its own key, and the structure of the values as JSON in its
metadata. Loading one never unpickles anything.
"""
import json

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def rank_range(count, rank, world_size):
    """The contiguous [start, stop) of `count` items that `rank` gets: 10 over 4 ranks is 3, 3, 2, 2."""
    base, extra = divmod(count, world_size)
    start = rank * base + min(rank, extra)
    return start, start + base + (rank < extra)


def batch_size(item):
    if isinstance(item, torch.Tensor):
        return item.shape[0]
    if isinstance(item, dict):
        for key in ("samples", "waveform"):  # LATENT, AUDIO
            if isinstance(item.get(key), torch.Tensor):
                return item[key].shape[0]
    raise ValueError(f"Splitting by batch needs an IMAGE, MASK, LATENT or AUDIO, not {type(item).__name__}")


def slice_batch(item, start, stop):
    """Items start..stop of a batch. Entries of a LATENT or AUDIO dict that aren't per item, e.g. a single noise mask or
    the sample rate, are kept. Copies, so the slice doesn't keep the whole batch alive."""
    if isinstance(item, torch.Tensor):
        return item[start:stop].clone()
    count = batch_size(item)
    out = {}
    for key, value in item.items():
        if isinstance(value, torch.Tensor) and value.shape[0] == count:
            out[key] = value[start:stop].clone()
        elif isinstance(value, list) and len(value) == count:
            out[key] = value[start:stop]
        else:
            out[key] = value
    return out


def concat_batches(items):
    """Join batch slices in order: the inverse of slice_batch."""
    first = items[0]
    if isinstance(first, torch.Tensor):
        return torch.cat(items)
    out = {}
    for key, value in first.items():
        if isinstance(value, torch.Tensor) and all(isinstance(item.get(key), torch.Tensor) for item in items):
            out[key] = torch.cat([item[key] for item in items])
        elif isinstance(value, list):
            out[key] = [x for item in items for x in item[key]]
        else:
            out[key] = value
    return out


def _encode(value, tensors, storages):
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        if tensor.untyped_storage().data_ptr() in storages:  # safetensors refuses tensors sharing memory
            tensor = tensor.clone()
        storages.add(tensor.untyped_storage().data_ptr())
        key = str(len(tensors))
        tensors[key] = tensor
        return {"tensor": key}
    if value is None or isinstance(value, (bool, int, float, str)):
        return {"value": value}
    if isinstance(value, (list, tuple)):
        return {"list": [_encode(v, tensors, storages) for v in value]}
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return {"dict": {k: _encode(v, tensors, storages) for k, v in value.items()}}
    raise TypeError(f"Gather (distributed) can't pass a {type(value).__name__} between jobs: "
                    "only images, masks, latents, audio, text and numbers")


def _decode(node, tensors):
    if "tensor" in node:
        return tensors[node["tensor"]]
    if "value" in node:
        return node["value"]
    if "list" in node:
        return [_decode(v, tensors) for v in node["list"]]
    return {k: _decode(v, tensors) for k, v in node["dict"].items()}


def save_part(path, values):
    tensors = {}
    structure = _encode(values, tensors, set())
    save_file(tensors, path, metadata={"values": json.dumps(structure)})


def load_part(path):
    with safe_open(path, framework="pt", device="cpu") as f:
        structure = json.loads(f.metadata()["values"])
        tensors = {key: f.get_tensor(key) for key in f.keys()}
    return _decode(structure, tensors)
