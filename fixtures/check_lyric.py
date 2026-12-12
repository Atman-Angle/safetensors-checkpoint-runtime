"""Validate a pinned BF16 checkpoint. No model code is downloaded or run."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from urllib.request import urlopen

import numpy as np
from safetensors import deserialize

from generate_float_reference import bf16_reference, comparable_words
from verify_cli import check_ranges, header_ranges, invoke, metadata_ranges

REV = "42da22817c2ed3ade323bdef0f85f19ec62a49b3"
BASE = f"https://huggingface.co/epode-ai/Lyric-135M/resolve/{REV}"
INDEX = "model.safetensors.index.json"
FILES = {
    INDEX: (22439, "40a400caa263ff623317c0627c776fc03185e19a1be28d2f9e533354922c4b5e"),
    "model-00001-of-00005.safetensors": (63704424, "3d4749c4390206384f45a1ef604fd55208d69c11769010dcef10a7f7224a52da"),
    "model-00002-of-00005.safetensors": (63730648, "a8488cc7d155e9ae499871d1d0f5aa814f2a5d33e4b79496c908f23d7e18e449"),
    "model-00003-of-00005.safetensors": (63730728, "196fd2d28dc27be75d972ad5e2babede48a5c9ab2c52894476878e6487f8560e"),
    "model-00004-of-00005.safetensors": (63730728, "ff850847341341ea184cea7204e3bd979fac527085daea8c20efa139a6df6435"),
    "model-00005-of-00005.safetensors": (14163632, "3bdd476b80b48d5bf1e6819f3f7821de0a5db786b120192586a750a8583a2e8d"),
}
NAMES = ("model.layers.0.input_layernorm.weight", "model.norm.weight")


def verify_files(root, download=False):
    for name, (size, digest) in FILES.items():
        path = root / name
        if download and not path.exists():
            root.mkdir(exist_ok=True, parents=True)
            with urlopen(f"{BASE}/{name}", timeout=120) as response:
                data = response.read(size + 1)
            if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"bad download: {name}")
            with path.open("xb") as out:
                out.write(data)
            del data
        if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"bad model file: {name}")
        with path.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch: {name}")


def reference(index):
    mapping = json.loads(index.read_bytes())["weight_map"]
    offsets, selected, specs, digests = {}, {}, {}, {}
    for shard in dict.fromkeys(mapping.values()):
        blob = index.with_name(shard).read_bytes()
        start = 8 + int.from_bytes(blob[:8], "little")
        header = json.loads(blob[8:start])
        for name, item in deserialize(blob):
            assert mapping[name] == shard and item["dtype"] == "BF16"
            lo, hi = header[name]["data_offsets"]
            assert blob[start + lo:start + hi] == item["data"]
            assert name not in offsets
            specs[name] = {
                "name": name, "shard": shard, "dtype": item["dtype"],
                "shape": list(map(str, item["shape"])), "data_offset": str(lo),
                "element_count": str(math.prod(item["shape"])), "byte_length": str(hi - lo),
            }
            digests[name] = hashlib.sha256(item["data"]).hexdigest()
            offsets[name] = (shard, start + lo, hi - lo)
            if name in NAMES:
                selected[name] = item
    assert len(offsets) == len(mapping) == 272
    assert len({mapping[n] for n in NAMES}) == len(NAMES)
    return mapping, offsets, selected, specs, digests


def check_inventory(info, specs):
    assert len(info["tensors"]) == len(specs)
    actual = {t["name"]: t for t in info["tensors"]}
    assert actual.keys() == specs.keys()
    for name, expected in specs.items():
        assert actual[name] == expected, (name, actual[name], expected)


def check_frames(stream, mapping, offsets, digests):
    observed = {}
    for name in mapping:
        prefix = stream.read(4)
        size = offsets[name][2]
        assert len(prefix) == 4 and int.from_bytes(prefix, "little") == size, name
        data = stream.read(size)
        assert len(data) == size, name
        observed[name] = hashlib.sha256(data).hexdigest()
        assert observed[name] == digests[name], name
    return observed


def measured(report, ranges, payload):
    trace = report["read_trace"]
    assert not trace["truncated"] and trace["unclassified_bytes"] == "0"
    check_ranges(report, *ranges)
    size = str(sum(n for _, _, n in ranges))
    assert report["read_stats"] == {
        "range_reads": str(len(ranges)), "requested_bytes": size,
        "returned_bytes": size, "payload_bytes": str(payload),
    }
    return {"stats": report["read_stats"], "ranges": trace["ranges"]}


def run(cli, probe, index):
    mapping, offsets, refs, specs, digests = reference(index)
    expected = metadata_ranges(index)
    info = invoke(cli, "inspect", index)
    check_inventory(info, specs)
    assert info["total_size"] == "269030016" and info["shard_count"] == "5"
    result = {"revision": REV, "files": FILES, "metadata": measured(info, expected, 0)}
    required = [{"name": n, "shape": refs[n]["shape"], "dtype": refs[n]["dtype"]}
                for n in NAMES]
    with TemporaryDirectory() as temp:
        contract = Path(temp) / "contract.json"
        contract.write_text(json.dumps({"required": required}), encoding="utf8")
        ok = invoke(cli, "check-contract", index, contract)
        assert not any(ok["report"].values())
        result["contract"] = measured(ok, expected, 0)
        required[1].update(dtype="F16", shape=[577])
        contract.write_text(json.dumps({"required": required}), encoding="utf8")
        bad = invoke(cli, "check-contract", index, contract, status=1)
        assert bad["error"]["code"] == "contract_mismatch"
        where = {"entry": 1, "name": NAMES[1], "shard": mapping[NAMES[1]]}
        assert bad["report"]["dtype_mismatches"] == [dict(where, expected="F16", actual="BF16")]
        assert bad["report"]["shape_mismatches"] == [dict(where, expected=["577"], actual=["576"])]
        result["mismatch"] = dict(measured(bad, expected, 0), report=bad["report"])

    def read(*args):
        return json.loads(subprocess.check_output([probe, index, *args], timeout=120))

    for name in NAMES:
        ref, report = refs[name], read(name)
        assert report["name"] == name and report["dtype"] == ref["dtype"]
        assert list(map(int, report["shape"])) == ref["shape"] == [576]
        raw = bytes(report["raw"])
        assert raw == ref["data"]
        words = np.frombuffer(raw, dtype="<u2")
        actual = np.array(report["words"], dtype="<u4").view("<f4")
        # Zero tolerance, including sign of zero. Compare NaNs by class.
        np.testing.assert_array_equal(comparable_words(actual), comparable_words(bf16_reference(words)))
        np.testing.assert_array_equal(comparable_words(actual),
                                      comparable_words((words.astype("<u4") << 16).view("<f4")))
        shard = mapping[name]
        ranges = [expected[0], *header_ranges(index.with_name(shard), shard), offsets[name]]
        result[name] = dict(measured(report, ranges, len(raw)), dtype=ref["dtype"],
                            shape=ref["shape"], sha256=hashlib.sha256(raw).hexdigest(),
                            compared=len(actual), first_four=actual[:4].tolist())

    ranges, opened = [expected[0]], set()
    for name, shard in mapping.items():
        if shard not in opened:
            ranges.extend(header_ranges(index.with_name(shard), shard))
            opened.add(shard)
        ranges.append(offsets[name])
    # The index iteration order is also checked against the measured ranges.
    with TemporaryFile() as stream:
        subprocess.run([probe, "--stream", index], stdout=stream, timeout=120, check=True)
        stream.seek(0)
        result["tensor_sha256"] = check_frames(stream, mapping, offsets, digests)
        full = json.load(stream)
    assert full["full_bytes"] == info["total_size"]
    result["full"] = measured(full, ranges, int(info["total_size"]))
    return result


def main():
    if not __debug__:
        raise RuntimeError("run with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    root = args.directory.resolve()
    verify_files(root, args.download)
    subprocess.run(["moon", "build", "cli", "fixtures/model_probe", "--target", "native",
                    "--target-dir", "target/moon", "--deny-warn"], check=True, stdout=subprocess.DEVNULL)

    def binary(package):
        path = Path("target/moon/native/debug/build") / package
        exe = path / (path.name + ".exe")
        return (exe if exe.exists() else path / path.name).resolve(strict=True)

    result = run(binary("cli"), binary("fixtures/model_probe"), root / INDEX)
    verify_files(root)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
