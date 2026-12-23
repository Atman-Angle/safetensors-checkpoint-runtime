import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("Assertions required")
root = Path(sys.argv[1]).resolve()
binary = sys.argv[2] if len(sys.argv) > 2 else "_build/native/release/build/lyric_forward.exe"
exe = Path(binary).resolve(strict=True)
index = root / "model.safetensors.index.json"


def verify():
    for f, h in json.loads(Path("hashes.json").read_text()).items():
        with (root / f).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == h, f


verify()
shards = set(json.loads(index.read_bytes())["weight_map"].values())


def run(control=False):
    cmd = [exe, index] + (["--control"] if control else [])
    start = time.perf_counter()
    raw = subprocess.check_output(cmd, timeout=120)
    elapsed = time.perf_counter() - start
    data = json.loads(raw)
    observed = np.array(data.pop("logits")).reshape(4, 49152)
    assert data["ids"] == [0, 1234, 42, 17 if control else 8192]
    assert len(data["shards"]) == 5 and set(data["shards"]) == shards
    assert data["tensors"] == 272 and int(data["payload"]) == 269030016
    ref = np.load("control.npy" if control else "reference.npy")
    assert np.isfinite(observed).all() and np.isfinite(ref).all()
    assert observed.shape == ref.shape
    diff = np.abs(observed - ref)
    rows = []
    for pos, (x, y, e) in enumerate(zip(observed, ref, diff)):
        k = int(x.argmax())
        rows.append(
            dict(
                position=pos,
                moonbit_top1=k,
                python_top1=int(y.argmax()),
                moonbit_score=float(x[k]),
                python_score=float(y[k]),
                max_abs=float(e.max()),
                mean_abs=float(e.mean()),
                worst_id=int(e.argmax()),
            )
        )
    assert diff.max() <= 0.001 and np.array_equal(
        observed.argmax(1), ref.argmax(1)
    ), rows
    data.update(
        positions=rows,
        max_abs=float(diff.max()),
        mean_abs=float(diff.mean()),
        count=int(diff.size),
        seconds=elapsed,
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    return observed, ref, data, raw


a, x, base, r = run()
b, y, control, _ = run(True)
_, _, _, s = run()
assert r == s
assert np.array_equal(a[:3], b[:3]) and np.array_equal(x[:3], y[:3])
assert abs(a[3] - b[3]).max() > 0.001 and abs(x[3] - y[3]).max() > 0.001
verify()
report = dict(
    result="PASS",
    model="epode-ai/Lyric-135M",
    revision="42da22817c2ed3ade323bdef0f85f19ec62a49b3",
    threshold=0.001,
    base=base,
    control=control,
    repeat_identical=True,
    prefix_identical=True,
    last_position_change=float(abs(a[3] - b[3]).max()),
)
Path("results.json").write_text(json.dumps(report, indent=2))
print("PASS", base["max_abs"], control["max_abs"], report["last_position_change"])
