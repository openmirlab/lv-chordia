"""Stage and independently verify the complete LV ONNX/DSP artifact set.

Reads: original LV loader/CQT/HMM, export-only rewrites and universal DSP generator.
Verification failure never changes an existing destination. ONNX tools are optional.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from _onnx_fixtures import fixtures, digest

HEADS = ["triad", "bass", "seventh", "ninth", "eleventh", "thirteenth"]


def compare(actual, expected, decode):
    """Preserve the selected probability, argmax and exact native-interval gates."""
    import numpy as np
    if len(actual) != 6 or any(a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all()
                               for a, b in zip(actual, expected)):
        raise ValueError("Unexpected or nonfinite output heads")
    errors = [float(np.max(np.abs(a-b))) for a, b in zip(actual, expected)]
    peaks = [float(np.max(np.abs(x))) for x in expected]
    mismatches = [int(np.count_nonzero(a.argmax(1) != b.argmax(1))) for a, b in zip(actual, expected)]
    raw, native = decode(actual), decode(expected)
    result = {"head_max_abs": errors, "reference_peaks": peaks,
              "relative_to_reference_peak": [e/p if p else None for e, p in zip(errors, peaks)],
              "argmax_mismatch_frames": mismatches, "raw_intervals_equal": raw == native,
              "native_interval_count": len(native), "pass": max(errors) <= 1e-4 and not any(mismatches) and raw == native}
    return result


def promote(stage, output):
    """Expose only a complete checked directory; restore a previous set on error."""
    backup = None
    if output.exists():
        backup = Path(tempfile.mkdtemp(prefix=".lv-backup-", dir=output.parent)) / "previous"
        os.replace(output, backup)
    can_remove_backup = False
    try:
        os.replace(stage, output)
        can_remove_backup = True
    except BaseException:
        if backup is not None:
            os.replace(backup, output)
            can_remove_backup = True
        raise
    finally:
        if backup is not None and can_remove_backup:
            shutil.rmtree(backup.parent, ignore_errors=True)


def build(output, cache, audio=(), verification_dir=None, diagnostic_case=None):
    import numpy as np
    import torch
    import onnx
    import onnxruntime as ort
    from lv_chordia.chord_recognition import load_ensemble
    from lv_chordia.config import resolve_checkpoint_paths
    from lv_chordia.extractors.cqt import CQTV2
    from lv_chordia.extractors.xhmm_ismir import XHMMDecoder
    from _onnx_model import patch_norms
    from _onnx_dsp import export_plan

    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if verification_dir and (output == verification_dir.resolve() or output in verification_dir.resolve().parents):
        raise ValueError("Verification audio/arrays must be outside the publication directory")
    torch.set_num_threads(4)
    torch.backends.mkldnn.enabled = True
    torch.manual_seed(0)
    _, checkpoints = resolve_checkpoint_paths()
    for item in checkpoints:
        if digest(Path(item["path"]).read_bytes()) != item["sha256"]:
            raise ValueError("Native checkpoint checksum mismatch")
    if len(checkpoints) != 5:
        raise ValueError("The complete five-model ensemble is required")
    inputs = list(fixtures(ROOT, Path(cache), audio, diagnostic_case))
    with tempfile.TemporaryDirectory(prefix=".lv-export-", dir=output.parent) as temporary:
        stage = Path(temporary) / "artifacts"
        stage.mkdir()
        class Export(torch.nn.Module):
            def __init__(self, nets):
                super().__init__()
                self.nets = torch.nn.ModuleList([n.net for n in nets])
            def forward(self, cqt):
                x = cqt[:, 18:270].unsqueeze(0)
                folds = [net(x) for net in self.nets]
                return tuple(torch.stack([torch.softmax(fold[i], dim=1) for fold in folds]).mean(dim=0) for i in range(6))
        export_models = load_ensemble(False, device=torch.device("cpu"))
        patched = sum(patch_norms(n.net) for n in export_models)
        if patched != 50:
            raise ValueError("Unexpected InstanceNorm export boundary")
        graph = stage / "lv_chordia.onnx"
        with torch.no_grad():
            torch.onnx.export(Export(export_models).eval(), (torch.randn(64, 288),), str(graph),
                              opset_version=17, dynamo=False, input_names=["cqt"], output_names=HEADS,
                              dynamic_axes={"cqt": {0: "frames"}, **{h: {0: "frames"} for h in HEADS}})
        onnx.checker.check_model(str(graph))
        # Fresh ordinary models, never the rewritten export copy, own the gold.
        native_models = load_ensemble(False, device=torch.device("cpu"))
        decoder = XHMMDecoder(template_file=str(ROOT / "lv_chordia/data/submission_chord_list.txt"))
        entry = SimpleNamespace(prop=SimpleNamespace(sr=22050, hop_length=512))
        def decode(heads):
            return [[float(s), float(e), str(c)] for s, e, c in decoder.decode_to_chordlab(entry, heads, False)]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(graph), options, providers=["CPUExecutionProvider"])
        receipt = {"source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                   "reference": "fresh unpatched CQTV2/five-model Torch CPU MKLDNN-on/HMM",
                   "environment": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
                                   "librosa": __import__("librosa").__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__, "threads": 4},
                   "gate": {"head_max_abs": 1e-4, "all_head_argmax_equal": True, "raw_intervals_identical": True},
                   "rewrites": ["50 export-copy InstanceNorm layers use float64 centered moments and native-style float32 affine/FMA rounding; checkpoints and ordinary loader unchanged"],
                   "checkpoints": [{k: v for k, v in x.items() if k != "path"} for x in checkpoints], "cases": []}
        if verification_dir:
            verification_dir.mkdir(parents=True, exist_ok=True)
        for name, pcm, source in inputs:
            entry.music = pcm
            cqt = CQTV2().extract(entry)
            with torch.inference_mode():
                folds = [n.inference(cqt) for n in native_models]
                expected = [np.mean([h[i] for h in folds], axis=0) for i in range(6)]
            actual = session.run(None, {"cqt": cqt})
            row = {"name": name, "samples": len(pcm), "pcm_sha256": digest(pcm.tobytes()),
                   "cqt_sha256": digest(cqt.tobytes()), "shape": list(cqt.shape), "source": source,
                   **compare(actual, expected, decode)}
            if verification_dir:
                pcm.astype("<f4").tofile(verification_dir / f"{name}.pcm.f32")
                cqt.astype("<f4").tofile(verification_dir / f"{name}.cqt.f32")
                for head, values in zip(HEADS, expected):
                    values.astype("<f4").tofile(verification_dir / f"{name}.{head}.f32")
                row["raw_chords"] = decode(expected)
                row["head_shapes"] = [list(x.shape) for x in expected]
            receipt["cases"].append(row)
            print(json.dumps({"name": name, "pass": row["pass"], "max_abs": max(row["head_max_abs"])}), flush=True)
            if not row["pass"]:
                raise ValueError(f"Unchanged reference gate failed for {name}: {row}")
        dsp = stage / "dsp"
        dsp.mkdir()
        edges = np.linspace(-0.5, 0.5, 101)
        plans = [export_plan(float(edges[i]), i, dsp) for i in range(100)]
        # Metadata bytes are verified too, before any runtime plan is trusted.
        for item in plans:
            item["metadataSha256"] = digest((dsp / item["file"]).read_bytes())
        index = {"schema": 1, "tuningEdges": edges.tolist(), "entries": plans,
                 "totalDataBytes": sum(x["dataBytes"] for x in plans), "totalMetadataBytes": sum(x["metadataBytes"] for x in plans)}
        (dsp / "manifest.json").write_text(json.dumps(index, indent=2))
        template = [{"array": [int(v) for v in a], "name": n} for a, n in decoder.known_chord_array]
        (stage / "chords.json").write_text(json.dumps(template, separators=(",", ":")))
        receipt["files"] = [{"file": str(p.relative_to(stage)), "sha256": digest(p.read_bytes()), "bytes": p.stat().st_size}
                            for p in sorted(stage.rglob("*")) if p.is_file()]
        (stage / "verification.json").write_text(json.dumps(receipt, indent=2, allow_nan=False))
        if verification_dir:
            (verification_dir / "reference.json").write_text(json.dumps(receipt, indent=2, allow_nan=False))
        promote(stage, output)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Complete verified artifact directory (replaced only after all checks pass)")
    parser.add_argument("audio", nargs="*", type=Path, help="Additional audio adds mandatory verification gates")
    parser.add_argument("--fixture-cache", type=Path, default=Path.home() / ".cache/librosa")
    parser.add_argument("--verification-dir", type=Path)
    parser.add_argument("--diagnostic-case", choices=["silence", "quiet"], help="Add a known-limit input; expected to refuse publication")
    args = parser.parse_args()
    try:
        build(args.output, args.fixture_cache, args.audio, args.verification_dir, args.diagnostic_case)
    except Exception as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
