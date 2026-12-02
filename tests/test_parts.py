import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
PLUGIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PLUGIN, "worker", "cloud_nodes"))
sys.path.insert(0, os.path.dirname(os.path.dirname(PLUGIN)))  # ComfyUI, for comfy_api
from parts import batch_size, job_positions, join_batches, join_lists, load_part, save_part, slice_batch  # noqa: E402


def test_job_positions_cover_everything():
    assert [list(job_positions(10, j, 4, "contiguous")) for j in range(4)] == [[0, 1, 2], [3, 4, 5], [6, 7], [8, 9]]
    assert [list(job_positions(10, j, 4, "interleaved")) for j in range(4)] == [[0, 4, 8], [1, 5, 9], [2, 6], [3, 7]]
    assert [list(job_positions(2, j, 4, "interleaved")) for j in range(4)] == [[0], [1], [], []]


@pytest.mark.parametrize("assign", ["interleaved", "contiguous"])
def test_lists_join_in_the_original_order(assign):
    items = list(range(11))
    parts = [items[slice(r.start, r.stop, r.step)] for r in (job_positions(11, j, 4, assign) for j in range(4))]
    assert join_lists(parts, [0, 1, 2, 3], 4, assign) == items
    few = [[0], [1]]  # 2 items over 4 jobs: jobs 2 and 3 had nothing and stored no part
    assert join_lists(few, [0, 1], 4, assign) == [0, 1]


@pytest.mark.parametrize("assign", ["interleaved", "contiguous"])
@pytest.mark.parametrize("item", [
    torch.rand(5, 8, 8, 3),
    {"samples": torch.rand(5, 4, 8, 8), "batch_index": [0, 1, 2, 3, 4], "noise_mask": torch.rand(1, 1, 8, 8)},
    {"waveform": torch.rand(5, 2, 100), "sample_rate": 44100},
])
def test_batches_join_in_the_original_order(item, assign):
    parts = [[slice_batch(item, job_positions(batch_size(item), j, 3, assign))] for j in range(3)]
    joined = join_batches(parts, [0, 1, 2], 3, assign)[0]
    if isinstance(item, torch.Tensor):
        assert torch.equal(joined, item)
        return
    key = "samples" if "samples" in item else "waveform"
    assert torch.equal(joined[key], item[key])
    if "batch_index" in item:
        assert joined["batch_index"] == item["batch_index"]
    if "sample_rate" in item:
        assert joined["sample_rate"] == 44100


def test_interleaved_order_needs_one_result_per_item():
    with pytest.raises(ValueError, match="contiguous"):
        join_lists([[0, 0, 2, 2], [1, 1]], [0, 1], 2, "interleaved")  # job 0 doubled its items
    assert join_lists([[0, 0, 2, 2], [1, 1]], [0, 1], 2, "contiguous") == [0, 0, 2, 2, 1, 1]


def test_slices_are_copies():
    batch = torch.rand(4, 2)
    assert slice_batch(batch, range(0, 2)).untyped_storage().data_ptr() != batch.untyped_storage().data_ptr()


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


def test_videos_travel_as_files(tmp_path):
    from fractions import Fraction
    from comfy_api.latest import InputImpl, Types
    frames = torch.linspace(0, 1, 64)[None, None, :, None].expand(10, 32, 64, 3).contiguous()
    video = InputImpl.VideoFromComponents(Types.VideoComponents(images=frames, frame_rate=Fraction(24)))
    save_part(tmp_path / "a.dpart", {"values": [video]})
    back = load_part(tmp_path / "a.dpart")["values"][0]
    components = back.get_components()
    assert components.images.shape == frames.shape and components.frame_rate == 24
    assert (components.images - frames).abs().mean() < 0.02  # encoded like SaveVideo: close, not exact
    save_part(tmp_path / "b.dpart", {"values": [back]})  # a loaded file is remuxed, not encoded again
    assert torch.equal(load_part(tmp_path / "b.dpart")["values"][0].get_components().images, components.images)
