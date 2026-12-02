"""Slicing values for one job of a distributed run, and the part files Collect passes between jobs.

A part file is a safetensors file: every tensor under its own key, and the structure of the values as JSON in its
metadata. A video is stored as its encoded file, in a uint8 tensor. Loading one never unpickles anything.
"""
import io
import json

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from comfy_api.latest import Input, InputImpl


def job_positions(count, job_index, num_jobs, assign):
    """The positions of `count` items that job `job_index` of `num_jobs` gets, as a range.
    interleaved: every num_jobs-th item from its index, so each job gets a mix from start to end.
    contiguous: one block, 10 items over 4 jobs are 3, 3, 2, 2."""
    if assign == "interleaved":
        return range(job_index, count, num_jobs)
    base, extra = divmod(count, num_jobs)
    start = job_index * base + min(job_index, extra)
    return range(start, start + base + (job_index < extra))


def batch_size(item):
    if isinstance(item, torch.Tensor):
        return item.shape[0]
    if isinstance(item, dict):
        for key in ("samples", "waveform"):  # LATENT, AUDIO
            if isinstance(item.get(key), torch.Tensor):
                return item[key].shape[0]
    raise ValueError(f"Distribute by batch needs an IMAGE, MASK, LATENT or AUDIO, not {type(item).__name__}")


def _rows(item, select):
    """`select` applied to a batch: to a tensor, or to the per-item entries of a LATENT or AUDIO dict. Entries that
    aren't per item, e.g. a single noise mask or the sample rate, are kept."""
    if isinstance(item, torch.Tensor):
        return select(item)
    count = batch_size(item)
    return {key: select(value) if (isinstance(value, torch.Tensor) and value.shape[0] == count) or (isinstance(value, list) and len(value) == count)
            else value for key, value in item.items()}


def slice_batch(item, positions):
    """The items of a batch at `positions` (a range). Copies, so the slice doesn't keep the whole batch alive."""
    part = slice(positions.start, positions.stop, positions.step)
    return _rows(item, lambda value: value[part].clone() if isinstance(value, torch.Tensor) else value[part])


def concat_batches(items):
    """Join batches one after another."""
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


def original_positions(sizes, jobs, num_jobs, assign):
    """Where each job's items go in the original order, from how many items each job sent back. Only possible if the
    nodes in between kept one result per item."""
    total = sum(sizes)
    positions = [job_positions(total, job, num_jobs, assign) for job in jobs]
    if [len(p) for p in positions] != list(sizes):
        raise ValueError("Collect can't restore the original order: a node after Distribute changed the number of items per job. "
                         "Set Distribute's assign to contiguous, then Collect joins the jobs' items one after another.")
    return positions


def join_lists(parts, jobs, num_jobs, assign):
    """The jobs' lists in the original order. `parts` are in job order."""
    if assign == "contiguous":
        return [value for part in parts for value in part]
    joined = [None] * sum(len(part) for part in parts)
    for part, positions in zip(parts, original_positions([len(p) for p in parts], jobs, num_jobs, assign)):
        for value, position in zip(part, positions):
            joined[position] = value
    return joined


def join_batches(parts, jobs, num_jobs, assign):
    """The jobs' batches joined in the original order, item by item of their lists."""
    joined = []
    for items in zip(*parts):
        batch = concat_batches(items)
        if assign == "interleaved":
            order = [p for positions in original_positions([batch_size(i) for i in items], jobs, num_jobs, assign) for p in positions]
            rows = sorted(range(len(order)), key=order.__getitem__)  # the joined rows that belong at position 0, 1, 2, …
            batch = _rows(batch, lambda value: value[torch.tensor(rows, device=value.device)] if isinstance(value, torch.Tensor) else [value[r] for r in rows])
        joined.append(batch)
    return joined


def _encode(value, tensors, storages):
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        if tensor.untyped_storage().data_ptr() in storages:  # safetensors refuses tensors sharing memory
            tensor = tensor.clone()
        storages.add(tensor.untyped_storage().data_ptr())
        key = str(len(tensors))
        tensors[key] = tensor
        return {"tensor": key}
    if isinstance(value, Input.Video):  # a loaded file is remuxed without encoding again, frames (e.g. from CreateVideo) are encoded like SaveVideo does
        buffer = io.BytesIO()
        value.save_to(buffer)
        key = str(len(tensors))
        tensors[key] = torch.frombuffer(bytearray(buffer.getvalue()), dtype=torch.uint8)
        return {"video": key}
    if value is None or isinstance(value, (bool, int, float, str)):
        return {"value": value}
    if isinstance(value, (list, tuple)):
        return {"list": [_encode(v, tensors, storages) for v in value]}
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return {"dict": {k: _encode(v, tensors, storages) for k, v in value.items()}}
    raise TypeError(f"Collect can't pass a {type(value).__name__} between jobs: "
                    "only images, masks, latents, audio, videos, text and numbers")


def _decode(node, tensors):
    if "tensor" in node:
        return tensors[node["tensor"]]
    if "value" in node:
        return node["value"]
    if "video" in node:
        return InputImpl.VideoFromFile(io.BytesIO(tensors[node["video"]].numpy().tobytes()))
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
