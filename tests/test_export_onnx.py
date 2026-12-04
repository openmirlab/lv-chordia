"""Protect original-reference gates and failed-publication destination integrity.

Reads: optional exporter tooling; ordinary Python inference has no ONNX dependency.
"""
import importlib.util
from pathlib import Path
import sys
import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
from _onnx_fixtures import SOURCES
spec = importlib.util.spec_from_file_location("lv_export", TOOLS / "export_onnx.py")
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


def test_original_gate_rejects_equal_labels_with_changed_probabilities():
    reference = [np.array([[0.8, 0.2]], np.float32) for _ in range(6)]
    actual = [x.copy() for x in reference]
    actual[0][0] += [0.001, -0.001]
    decode = lambda _: [[0.0, 1.0, "C:maj"]]
    assert exporter.compare(reference, reference, decode)["pass"]
    result = exporter.compare(actual, reference, decode)
    assert not result["pass"]
    assert not any(result["argmax_mismatch_frames"])
    assert result["raw_intervals_equal"]


def test_full_set_promotion_rolls_back_on_failure(tmp_path, monkeypatch):
    output = tmp_path / "accepted"
    output.mkdir()
    (output / "old.onnx").write_bytes(b"unchanged sentinel")
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "new.onnx").write_bytes(b"new")
    original = exporter.os.replace
    def fail_once(source, destination):
        if Path(source) == staged:
            raise OSError("injected promotion error")
        return original(source, destination)
    monkeypatch.setattr(exporter.os, "replace", fail_once)
    with pytest.raises(OSError, match="injected"):
        exporter.promote(staged, output)
    assert (output / "old.onnx").read_bytes() == b"unchanged sentinel"
    assert not (output / "new.onnx").exists()


@pytest.mark.onnx
@pytest.mark.parametrize("diagnostic_case", ["silence", "quiet"])
def test_native_limits_refuse_without_replacing_existing_output(tmp_path, diagnostic_case, monkeypatch):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    torch = pytest.importorskip("torch")
    cache = Path.home() / ".cache/librosa"
    if not all((cache / source[1]).is_file() for source in SOURCES):
        pytest.skip("Original licensed verification cache is required; see the exporter guide")
    output = tmp_path / "accepted"
    output.mkdir()
    sentinel = output / "previous.onnx"
    sentinel.write_bytes(b"existing verified output")
    if diagnostic_case == "quiet":
        # Quiet PCM is a browser-known limit, not a universal CPU failure: the
        # unmodified graph can pass on a different native BLAS/CPU. Exercise the
        # same strict refusal gate deterministically using a real altered graph,
        # never changed reference probabilities or a mocked comparison result.
        original_export = torch.onnx.export
        def altered_export(*args, **kwargs):
            original_export(*args, **kwargs)
            path = args[2]
            model = onnx.load(path)
            output_name = model.graph.output[0].name
            intermediate = output_name + "_before_test_offset"
            for node in model.graph.node:
                for index, name in enumerate(node.output):
                    if name == output_name:
                        node.output[index] = intermediate
            offset = output_name + "_test_offset"
            model.graph.initializer.append(onnx.numpy_helper.from_array(np.array(0.01, dtype=np.float32), offset))
            model.graph.node.append(onnx.helper.make_node("Add", [intermediate, offset], [output_name]))
            onnx.checker.check_model(model)
            onnx.save(model, path)
        monkeypatch.setattr(torch.onnx, "export", altered_export)
    with pytest.raises(ValueError, match="reference gate failed"):
        exporter.build(output, cache, diagnostic_case=diagnostic_case)
    assert sentinel.read_bytes() == b"existing verified output"
    assert sorted(x.name for x in output.iterdir()) == ["previous.onnx"]
