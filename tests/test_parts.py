import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "worker", "cloud_nodes"))
from parts import batch_size, concat_batches, load_part, rank_range, save_part, slice_batch  # noqa: E402


def test_rank_ranges_cover_everything_in_order():
    assert [rank_range(10, r, 4) for r in range(4)] == [(0, 3), (3, 6), (6, 8), (8, 10)]
    assert [rank_range(2, r, 4) for r in range(4)] == [(0, 1), (1, 2), (2, 2), (2, 2)]


@pytest.mark.parametrize("item", [
    torch.rand(5, 8, 8, 3),
    {"samples": torch.rand(5, 4, 8, 8), "batch_index": [0, 1, 2, 3, 4], "noise_mask": torch.rand(1, 1, 8, 8)},
    {"waveform": torch.rand(5, 2, 100), "sample_rate": 44100},
])
def test_batch_slices_join_to_the_original(item):
    slices = [slice_batch(item, *rank_range(batch_size(item), r, 3)) for r in range(3)]
    joined = concat_batches(slices)
    if isinstance(item, torch.Tensor):
        assert torch.equal(joined, item)
        return
    key = "samples" if "samples" in item else "waveform"
    assert torch.equal(joined[key], item[key])
    if "batch_index" in item:
        assert joined["batch_index"] == item["batch_index"]
    if "sample_rate" in item:
        assert joined["sample_rate"] == 44100


def test_slices_are_copies():
    batch = torch.rand(4, 2)
    assert slice_batch(batch, 0, 2).untyped_storage().data_ptr() != batch.untyped_storage().data_ptr()


def test_part_round_trip(tmp_path):
    image = torch.rand(2, 4, 4, 3)
    values = [image, image[:1], {"samples": torch.rand(1, 4, 2, 2).to(torch.bfloat16), "batch_index": [3]}, "text", 7, 0.5, None, True]
    path = str(tmp_path / "0.dpart")
    save_part(path, values)
    loaded = load_part(path)
    assert torch.equal(loaded[0], image) and torch.equal(loaded[1], image[:1])
    assert loaded[2]["samples"].dtype == torch.bfloat16 and loaded[2]["batch_index"] == [3]
    assert loaded[3:] == ["text", 7, 0.5, None, True]


def test_empty_part(tmp_path):
    path = str(tmp_path / "0.dpart")
    save_part(path, [])
    assert load_part(path) == []


def test_unsupported_values_are_refused(tmp_path):
    with pytest.raises(TypeError, match="can't pass a object"):
        save_part(str(tmp_path / "0.dpart"), [object()])
