"""Reproduce the GPT-2 reader migration against pinned upstream modelhub sources."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import safetensors
from safetensors.numpy import load_file, save_file


COMMIT = "ca8e991a6bc57a44b2ec53c651d0920594b07f20"
UPSTREAM = f"https://raw.githubusercontent.com/QUHONGYE-gif/moonkit-modelhub/{COMMIT}"
INPUTS = "tests/fixtures/gpt2-model"
UNUSED = "unused.calibration"
FILE_HASHES = {
    "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    "nn/activations.mbt": "083bc9e49e87f730ccc7ff5532acf099f8b10e4fc7c2f1e300c3ef5f90e5d9d7",
    "nn/attention.mbt": "e1a009561a2b1462f90e07d608759ddea1b379858eb28cd0bcc25a4b6110721a",
    "nn/gemm.mbt": "a29429b8d5973ed4135d04d85185b164486d4049c966982dfeaea0f06125338b",
    "nn/tensor.mbt": "29de474f5718ba0d4f77eba50378209bd11542fcee68212b106afba49831f605",
    f"{INPUTS}/config.json": "8d7d1e3dd90b851ea3ff0b4d8be57c73da1a03ad470614c575777fb82eddfd1c",
    f"{INPUTS}/expected_logits.json": "a29db230dfdb35502fece1538f97e1392f8b9ebece67dfd2d6a1b700152a174b",
    f"{INPUTS}/model.safetensors": "79c17caf0263f1514148421ef54cc409b79f2f324edc3c1d26134df09f0db665",
    f"{INPUTS}/weight_probe.json": "1a582758e29447dac7d2ab3121770980f06c7052703679c5609b4107968f87d2",
    "transformers/config.mbt": "46b318b217f70498492d8bc80c303469e8d5c9cb244942e25651e8ec9bfa44c1",
    "transformers/generation.mbt": "6d669fa85a5c275ebfbb4ae3cfcb8e3f774c639feac4a7978583c6d71b7ff049",
    "transformers/gpt2.mbt": "7e9c5946eef748bd102ddfef5c4e3e1300d6ab907ed8f8d3d1a6fe438256faea",
    "transformers/safetensors.mbt": "4f4d36c272dded84bdbfd175f6f8be2118660eb02cd8b017debb1a16d6202aed",
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def stage_upstream(workspace, source_dir):
    for relative, expected_hash in FILE_HASHES.items():
        if source_dir is None:
            with urlopen(f"{UPSTREAM}/{relative}", timeout=20) as response:
                data = response.read()
        else:
            data = (source_dir / relative).read_bytes()
        if sha256(data) != expected_hash:
            raise ValueError(f"upstream SHA-256 mismatch for {relative}")
        source_path = Path(relative)
        if relative.startswith(f"{INPUTS}/"):
            output = workspace / "input" / source_path.name
        else:
            output = workspace / source_path
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(data)


def stage_workspace(workspace, runtime_root):
    (workspace / "moon.work").write_text(
        f'members = [".", {json.dumps(runtime_root.as_posix(), ensure_ascii=False)}]\n',
        encoding="utf-8",
    )
    (workspace / "moon.mod").write_text(
        'name = "QUHONGYE-gif/modelhub"\n'
        'version = "0.1.0"\n'
        'import { "Atman-Angle/safetensors-checkpoint-runtime@0.1.0" }\n',
        encoding="utf-8",
    )
    packages = {
        "nn": ["moonbitlang/core/debug", "moonbitlang/core/math"],
        "transformers": [
            "moonbitlang/core/json",
            "moonbitlang/core/encoding/utf8",
            "QUHONGYE-gif/modelhub/nn",
        ],
        "cmd": [
            *(f"Atman-Angle/safetensors-checkpoint-runtime/{package}" for package in (
                "decode", "format", "native", "runtime", "source"
            )),
            "QUHONGYE-gif/modelhub/nn",
            "QUHONGYE-gif/modelhub/transformers",
            "moonbitlang/core/debug",
            "moonbitlang/core/encoding/utf8",
            "moonbitlang/core/json",
        ],
    }
    (workspace / "cmd").mkdir()
    for package, imports in packages.items():
        manifest = "import {\n" + "".join(f'  "{name}",\n' for name in imports) + "}\n"
        if package == "cmd":
            manifest += '\npkgtype(kind: "executable")\nsupported_targets = "native"\n'
        (workspace / package / "moon.pkg").write_text(manifest, encoding="utf-8")
    driver = Path(__file__).with_name("modelhub_p06.mbt.in")
    (workspace / "cmd" / "main.mbt").write_bytes(driver.read_bytes())


def generate_fixtures(input_dir):
    weights = load_file(input_dir / "model.safetensors")
    save_file(
        dict(weights, **{UNUSED: np.arange(256, dtype=np.float32)}),
        input_dir / "extra.safetensors",
    )
    del weights["transformer.wte.weight"]
    save_file(weights, input_dir / "missing.safetensors")


def verify_ranges(fixture, report, skipped=frozenset()):
    data = fixture.read_bytes()
    (header_length,) = struct.unpack_from("<Q", data)
    payload_start = 8 + header_length
    expected = [(0, 8), (8, header_length)]
    header = json.loads(data[8:payload_start])
    skipped_ranges = []
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        start, end = spec["data_offsets"]
        region = (payload_start + start, end - start)
        if name in skipped:
            skipped_ranges.append(region)
        else:
            expected.append(region)

    original = [tuple(map(int, read)) for read in report["original_ranges"]]
    adapted = [tuple(map(int, read)) for read in report["adapted_ranges"]]
    if original != [(0, len(data))] or sorted(adapted) != sorted(expected):
        raise ValueError(f"unexpected file reads for {fixture.name}: {report}")
    if report["logits_compared"] != 64 or not 0 <= report["max_logit_error"] < 1.0e-4:
        raise ValueError(f"GPT-2 NumPy reference mismatch for {fixture.name}: {report}")
    original_count = len(header) - ("__metadata__" in header)
    if (
        report["original_tensors"] != original_count
        or report["adapted_tensors"] != original_count - len(skipped)
        or len(skipped_ranges) != len(skipped)
    ):
        raise ValueError(f"unexpected tensor count for {fixture.name}: {report}")
    report["original_read_bytes"] = sum(length for _, length in original)
    report["adapted_read_bytes"] = sum(length for _, length in adapted)
    report["unread_ranges"] = skipped_ranges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--upstream-dir", type=Path, help="Use an existing checkout with the pinned bytes."
    )
    args = parser.parse_args()
    with TemporaryDirectory(prefix="safetensors-modelhub-") as directory:
        workspace = Path(directory)
        stage_upstream(workspace, args.upstream_dir)
        stage_workspace(workspace, args.runtime_root.resolve(strict=True))
        input_dir = workspace / "input"
        generate_fixtures(input_dir)

        # Upstream tensor.mbt uses the old derive syntax. Keep its bytes intact.
        command = [
            "moon", "run", "cmd", "--target", "native", "--warn-list", "-27", "--deny-warn"
        ]
        result = subprocess.run(
            command, cwd=workspace, capture_output=True, encoding="utf-8", errors="replace"
        )
        if result.stderr:
            print(result.stderr, file=sys.stderr, end="")
        result.check_returncode()
        report = json.loads(result.stdout)
        verify_ranges(input_dir / "model.safetensors", report["upstream_fixture"])
        verify_ranges(
            input_dir / "extra.safetensors", report["unused_tensor_fixture"], skipped={UNUSED}
        )
        missing = "missing weight: transformer.wte.weight"
        if report["original_missing"] != missing or report["adapted_missing"] != missing:
            raise ValueError(f"unexpected missing-weight behavior: {report}")
        report["fixture_sha256"] = {
            fixture.name: sha256(fixture.read_bytes())
            for fixture in sorted(input_dir.iterdir())
        }

    report["upstream_commit"] = COMMIT
    report["numpy_version"] = np.__version__
    report["safetensors_version"] = safetensors.__version__
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
