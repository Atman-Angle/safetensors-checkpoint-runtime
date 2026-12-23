"""Seeded differential, high-offset and snapshot validation from the project root."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import tempfile
import threading
import time

from safetensors import deserialize, SafetensorError

from check_lyric import FILES, INDEX, REV, verify_files
from generate_single_file import tensor, tensors
from verify_cli import INVALID, invoke, check_ranges, header_ranges

SEED = 781641
BUILD = Path("target/moon/native/debug/build")


def executable(package):
    path = BUILD / package
    exe = path / (path.name + ".exe")
    return (exe if exe.exists() else path / path.name).resolve(strict=True)


def differential(cli, directory):
    rng = random.Random(SEED)
    hashes = []
    for i in range(32):
        shape = [rng.randrange(1, 6) for _ in range(rng.randrange(1, 5))]
        count = 1
        for dim in shape:
            count *= dim
        end = 4 + count * 2
        entries = {
            "scalar": tensor("F32", [], 0, 4),
            "empty": tensor("U8", [i, 0, rng.randrange(8)], 4, 4),
            "data": tensor(rng.choice(["F16", "BF16"]), shape, 4, end),
        }
        blob = tensors(entries, rng.randbytes(end))
        path = directory / f"seed-{SEED}-{i}.safetensors"
        path.write_bytes(blob)
        hashes.append(hashlib.sha256(blob).hexdigest())
        ref = dict(deserialize(blob))
        report = invoke(cli, "inspect", path)
        check_ranges(report, *header_ranges(path))
        assert len(report["tensors"]) == len(ref) == 3
        assert {t["name"] for t in report["tensors"]} == set(ref)
        for t in report["tensors"]:
            r = ref[t["name"]]
            assert (t["dtype"], list(map(int, t["shape"]))) == (r["dtype"], r["shape"])
            lo, n = int(t["data_offset"]), int(t["byte_length"])
            assert [lo, lo + n] == entries[t["name"]]["data_offsets"]
            assert int(t["element_count"]) == {"scalar": 1, "empty": 0, "data": count}[t["name"]]
            assert blob[len(blob) - end + lo:len(blob) - end + lo + n] == r["data"]
            assert n == len(r["data"])
        if i < 8:
            size = len(blob) - end
            invoke(cli, "inspect", path, "--max-total-bytes", size)
            limited = invoke(cli, "inspect", path, "--max-total-bytes", size - 1, status=1)
            assert limited["error"]["category"] == "Limit"
            check_ranges(limited, (None, 0, 8))
    print("seed", SEED, "32 samples, 8 exact/short budgets", hashlib.sha256("".join(hashes).encode()).hexdigest())

    for case, python_ok, category in [
        ("duplicate_tensor", False, "Json"), ("duplicate_metadata", True, "Json"),
        ("truncated_header", False, "Header"), ("shape_overflow", False, "Layout"),
        ("dimension_overflow", False, "Layout"), ("large_empty", False, None),
        ("unknown_dtype", False, None),
    ]:
        path = INVALID / (case + ".safetensors")
        try:
            deserialize(path.read_bytes())
            accepted = True
        except SafetensorError:
            accepted = False
        assert accepted == python_ok, case
        result = invoke(cli, "inspect", path, status=int(category is not None))
        assert (result["error"] or {}).get("category") == category, case
        print(case, "python_ok", accepted, "runtime", category or "accepted")


def chunk_boundary(cli, directory):
    # The closing brace requires a second Native transfer. The public
    # ByteSource still sees a single exact header range after the prefix.
    size = 32 * 1024 * 1024 + 1
    path = directory / "chunk-boundary.safetensors"
    with path.open("wb") as stream:
        stream.write(size.to_bytes(8, "little"))
        stream.write(b"{")
        stream.write(b" " * (size - 2))
        stream.write(b"}")
    report = invoke(cli, "inspect", path, "--max-range-bytes", size)
    assert report["tensors"] == [] and report["total_size"] == "0"
    check_ranges(report, (None, 0, 8), (None, 8, size))
    limited = invoke(cli, "inspect", path, "--max-range-bytes", size - 1, status=1)
    assert limited["error"]["category"] == "Limit"
    check_ranges(limited, (None, 0, 8))
    print("Native chunk boundary PASS", size, "bytes, exact and one-byte-short budgets")


def snapshot(probe, directory, *, overwrite=False):
    path = directory / "large.safetensors"
    gap = 2**32 + 17
    prefix = tensors({"padding": tensor("U8", [gap], 0, gap),
                      "tail": tensor("U8", [4], gap, gap + 4)})
    path.write_bytes(prefix)
    if os.name == "nt":
        subprocess.run(["fsutil", "sparse", "setflag", path], check=True)
    offset = len(prefix) + gap
    with path.open("r+b") as f:
        f.seek(offset)
        f.write(b"TAIL")
    with subprocess.Popen([probe, "--snapshot", path], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as proc:
        watchdog = threading.Timer(30, proc.kill)
        watchdog.start()
        try:
            assert proc.stdout.readline().strip() == "snapshot-open"
            if os.name == "nt":
                try:
                    with path.open("ab"):
                        raise AssertionError("write handle opened")
                except PermissionError:
                    pass
                reply = "W"
            elif overwrite:
                before = path.stat()
                with path.open("r+b") as f:
                    f.seek(offset)
                    f.write(b"FAIL")
                after = path.stat()
                assert before.st_size == after.st_size == offset + 4
                print("same mtime and ctime", (before.st_mtime_ns, before.st_ctime_ns)
                      == (after.st_mtime_ns, after.st_ctime_ns))
                reply = "P"
            else:
                with path.open("ab") as f:
                    f.write(b"!")
                reply = "P"
            output, _ = proc.communicate(reply, timeout=15)
            assert proc.returncode == 0
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()
    result = json.loads(output)
    assert 0 < result["before"] == result["after"], result
    trace = result["trace"]
    assert not trace["truncated"] and trace["unclassified_bytes"] == "0"
    ranges = trace["ranges"]
    assert [(int(r["offset"]), int(r["requested"]), int(r["returned"])) for r in ranges] == [
        (0, 8, 8), (8, len(prefix) - 8, len(prefix) - 8),
        (offset, 4, 4), (offset, 4, 4 if reply == "W" else 0)]
    assert result["stats"]["payload_bytes"] == ("8" if reply == "W" else "4")
    change = "overwrite" if overwrite else "append"
    print("write denied" if reply == "W" else "SourceChanged", change, json.dumps(result))


def benchmark(probe, root, download):
    verify_files(root, download)
    mode = "fresh process, OS cache uncontrolled"
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        for name in FILES:
            with (root / name).open("rb") as f:
                os.fsync(f.fileno())
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        mode = "fresh process after DONTNEED hint"
    for label in [mode, "immediate repeat"]:
        start = time.perf_counter()
        output = subprocess.check_output([probe, "--profile", root / INDEX], timeout=120)
        elapsed = time.perf_counter() - start
        report = json.loads(output)
        stats = report["read_stats"]
        assert stats == {"range_reads": "283", "requested_bytes": "269082599",
                         "returned_bytes": "269082599", "payload_bytes": "269030016"}
        assert int(report["peak_bytes"]) > 0
        assert report["sampled_handles"] > report["baseline_handles"] > 0
        print("Lyric", REV, label, round(elapsed * 1000, 3), "ms",
              {k: v for k, v in report.items() if k != "read_trace"})
    verify_files(root)


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    print(platform.platform(), platform.machine(), platform.processor(), os.cpu_count(), "logical CPUs")
    subprocess.run(["moon", "build", "cli", "fixtures/model_probe", "--target", "native",
                    "--target-dir", "target/moon", "--deny-warn"], check=True)
    probe = executable("fixtures/model_probe")
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        try:
            differential(executable("cli"), directory)
        except Exception:
            saved = Path(tempfile.mkdtemp(prefix="failure-", dir="target"))
            for path in directory.glob("seed-*.safetensors"):
                (saved / path.name).write_bytes(path.read_bytes())
            print("Retained seed corpus", saved)
            raise
        chunk_boundary(executable("cli"), directory)
        snapshot(probe, directory)
        if platform.system() == "Linux":
            snapshot(probe, directory, overwrite=True)
    if args.model:
        benchmark(probe, args.model.resolve(), args.download)


if __name__ == "__main__":
    main()
