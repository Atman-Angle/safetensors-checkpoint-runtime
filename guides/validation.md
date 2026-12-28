# Validation records

[中文使用指南](usage.zh-CN.md) · [Latest release](https://github.com/Atman-Angle/safetensors-checkpoint-runtime/releases/latest) · [Test procedures](../fixtures/README.md)

## v0.1.4 compatibility checks

The public MoonBit signatures are unchanged. A Native read that encounters
a read error after transferring bytes can now return ShortRead instead of Io.
The CLI keeps the failing range in index tail diagnostics and counts the
prefix in the logical request. Run the CLI suite to check merged output,
closed pipes and concurrent diagnostics. The index tail test uses a simulated
source. See the [release checks](https://github.com/Atman-Angle/safetensors-checkpoint-runtime/releases/tag/v0.1.4).

## v0.1.3 compatibility checks

The CLI charges its existing 8 MiB budget during report collection and keeps
the original shard validation order. The public reader, decoder, resolver,
and contract interfaces remain compatible with 0.1.2.

The quality changes passed 88 Native and 81 JavaScript tests on Windows
Server 2022 and Ubuntu 24.04. Both runners created a file symlink and verified
that Native `inspect` and `check-contract` reject it before opening the shard.
See the [quality branch CI](https://github.com/Atman-Angle/safetensors-checkpoint-runtime/actions/runs/52136911420).

The standalone installation check exercises an F16 scalar on Native and
JavaScript and runs the Chinese guide's two-shard example on Native. See the
[release notes](https://github.com/Atman-Angle/safetensors-checkpoint-runtime/releases/tag/v0.1.3)
for the package and release checks.

## v0.1.0 release record

| Evidence | Scope and result |
| --- | --- |
| [Release PR CI](https://github.com/Atman-Angle/safetensors-checkpoint-runtime/actions/runs/48985275181) and [merged commit CI](https://github.com/Atman-Angle/safetensors-checkpoint-runtime/actions/runs/48985521724) | Windows 2022 and Ubuntu 24.04 x64 ran 82 Native tests and the disk CLI. Linux also ran 78 JS tests and fixture checks. The Linux PR job ran the pinned Lyric checkpoint checks. |
| [Runtime boundaries](../fixtures/check_runtime.py) in release PR CI | Read four bytes at offset 4,294,967,473. Windows denied a concurrent write. Linux detected the changed source. Both hosted runners rejected the symlink fixture. |
| [Installed consumer](../fixtures/check_install.py), local Windows x64 | A fresh project installed 0.1.0. On Native and JS, `00 3e` decoded to the F16 scalar 1.5. A matching contract passed. An incorrect one reported both dtype and shape mismatches. |
| [Downstream GPT-2 fixture](../fixtures/check_modelhub.py), local Windows x64 | 28 F32 tensors, 64 logits, maximum error 1.07e-14. Adding a 1,024-byte unused payload increased the full read to 9,968 bytes. Named reads took 8,944 bytes and skipped that payload. |
| [Forward comparison](#full-forward-pass), local Windows x64 | Separate optional experiment using the published package and an independent Python model. Both inputs passed. |

The release source is [eb1ec19](https://github.com/Atman-Angle/safetensors-checkpoint-runtime/commit/eb1ec19f74aa0ff1f323b584ac9aca2394c80b96).
The Mooncakes package SHA-256 recorded at publication was
`f5d5d51633a4fd8022cb278f13937b94e7ff87ebdf1e1d463a276e13d4bd5b2c`.
See the [v0.1.0 release commands](https://github.com/Atman-Angle/safetensors-checkpoint-runtime/blob/eb1ec19f74aa0ff1f323b584ac9aca2394c80b96/README.md#reproduce-the-release-checks) for a clean checkout of that revision.
The forward runner was added after the release. Use the checkout containing this guide to run it.
macOS remains unverified.

## Reader comparison

The table describes the linked entry points at the indicated revisions.
Only the modelhub row uses a side-by-side execution here. The other three
rows describe published documentation or source.

| Reader | Dtype behavior | Input and shard handling | Failure example |
| --- | --- | --- | --- |
| [safetensors-toolkit a684267](https://github.com/aerbsi832/safetensors-toolkit/blob/a684267a384f8ef14c8837c3f163610c52b99d6b/README.md) | Checks layouts including packed types, integers and F16/BF16/F32. No numeric decoder in the compared tools. | Header queries, streamed shard splitting and merging with index checks. | Validation rejects invalid containers. Merge checks mappings and declared total size. |
| [laya e02426d](https://github.com/majikxu/laya.mbt/blob/e02426d06204a76bd82a75f7de8c1d3f3ecddbf2/src/safetensors/safetensors.mbt#L141-L158) | The arena path loads F16 and F32. | Opens one file and reads a named range into an arena. The caller selects the file. | Missing names and unsupported arena types raise `LayaError`. |
| [webnn 0.1.0](https://mooncakes.io/docs/mizchi/webnn@0.1.0) | BERT reader accepts F32 with positive fixed dimensions. | Parses a single file supplied as Bytes, without index resolution. | Rejects gaps, overlap, trailing data and shape/length mismatches. |
| [modelhub ca8e991](https://github.com/QUHONGYE-gif/moonkit-modelhub/blob/ca8e991a6bc57a44b2ec53c651d0920594b07f20/transformers/safetensors.mbt#L65-L120) | Decodes F32 into a tensor map. | Parses one complete file supplied as Bytes. | Reports truncated headers, invalid JSON and unsupported dtypes through `TensorError::ShapeMismatch`. |
| This runtime | Decodes F16, BF16 and F32. Preserves raw bytes for other codes. | Named ranges from one file or the shard selected by the index. | Distinguishes format, mapping, read, budget and contract errors. |

The [migration harness](../fixtures/check_modelhub.py) runs the same GPT-2
fixture with both readers. The [adapter](../fixtures/modelhub_p06.mbt.in)
requests only model weights. The extra-tensor case above isolates the bytes
saved by skipping one unused tensor.

## From file offsets to values

The [CLI fixtures](../fixtures/verify_cli.py) check the requested ranges against
the on-disk headers. The [positive control](../internal/meter/measure_wbtest.mbt)
reads the byte at absolute offset 192 after the single-file header. The
payload counter goes from 0 to 1 and then to 3 after a crossing read and
a repeat. These are logical reads, independent of OS caching.

The [release report](https://github.com/Atman-Angle/safetensors-checkpoint-runtime/releases/download/v0.1.0/lyric-135m-v0.1.0.json)
contains the pinned file hashes, ranges and per-tensor digests.
Its SHA-256 is `2b9a55a8417c09d2ff2b6f2f8a6bc5d8eff9064b52e5bb3d4fea6c1d9c2bd7d0`.

| Lyric-135M operation | Range reads | Returned bytes | Payload bytes |
| --- | ---: | ---: | ---: |
| Inspect, matching contract or mismatching contract (each) | 11 | 52,583 | 0 |
| `model.layers.0.input_layernorm.weight` | 4 | 24,719 | 1,152 |
| `model.norm.weight` | 4 | 25,687 | 1,152 |
| All 272 tensors | 283 | 269,082,599 | 269,030,016 |

For example, `model.norm.weight` required the 22,439-byte index, 8-byte prefix,
2,088-byte header and absolute range `[14162480, 14163632)` in shard five.
The two named reads compare 576 decoded BF16 values each with Python.
The full scan checks metadata, absolute ranges and raw hashes for every tensor.
To repeat just this part, run from the repository root with Python 3.12 and a Native toolchain.

```powershell
python -m pip install -r fixtures/requirements.txt
python -B fixtures/check_lyric.py ../lyric-42da228 --download > lyric-report.json
Get-FileHash -Algorithm SHA256 lyric-report.json
```

Compare parsed fields if shell redirection changes the JSON encoding or line endings.

## Full forward pass

Use [epode-ai/Lyric-135M at 42da228](https://huggingface.co/epode-ai/Lyric-135M/tree/42da22817c2ed3ade323bdef0f85f19ec62a49b3).
The [runner](../fixtures/lyric_forward/run.py) downloads only missing files
(about 269 MB for five shards, an index and config) and checks [SHA-256 values](../fixtures/lyric_forward/hashes.json).
Keep this directory stable. No model repository code runs.

Run in PowerShell 7 from the repository root with
`moonc v1.0.0-rc3+59b6157b9`, a Native compiler and Python 3.12. The following uses a new environment
and CPU PyTorch. Allow extra disk space for the Python packages.

```powershell
python -m venv .\target\forward-env
$python = '.\target\forward-env\Scripts\python.exe'
& $python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r fixtures/requirements.txt transformers==5.0.0
& $python -B fixtures/lyric_forward/run.py ../lyric-42da228 --download
if ($LASTEXITCODE -ne 0) { throw 'Forward comparison failed' }
Get-Content -Raw target/lyric-forward/results.json
```

Omit `--download` once all seven files are present. The temporary consumer
still uses `moon add` and may need registry access. A successful run prints
`PASS` and saves a compact report. Only use the generated report after a
successful exit. An existing report may belong to a previous run.

To exercise this checkout in a temporary MoonBit workspace, use the same
Python environment and verified files with the following command. This path
skips registry installation and writes a separate report.

```powershell
& $python -B fixtures/lyric_forward/run.py ../lyric-42da228 --local
if ($LASTEXITCODE -ne 0) { throw 'Local forward comparison failed' }
Get-Content -Raw target/lyric-forward-local/results.json
```

The [MoonBit example](../fixtures/lyric_forward/main.mbt.in) opens the index,
checks each shape and dtype, decodes BF16 into Float, and accumulates in Double.
The example implements the 30-layer network and tied output projection.
The library provides checkpoint access and decoding. The [Python reference](../fixtures/lyric_forward/reference.py)
loads the original shards via safetensors into Transformers with strict keys,
CPU float32 and eager attention. The [comparison](../fixtures/lyric_forward/compare.py)
requires every logit to be finite, maximum absolute error at most 0.001
and identical top-1 IDs at all four positions.

### Observed on Windows x64, 2026-12-12

MoonBit 0.1.20261126, Python 3.12.7, PyTorch 2.5.1+cu121 on CPU, Transformers 5.0.0, NumPy 1.26.2,
safetensors 0.7.0. See the [per-position results](../fixtures/lyric_forward/results.json).
Each row compares 4 × 49,152 logits. Times and stdout hashes are run-specific.

| Input token IDs | Top-1 IDs on both paths | Max absolute error | Mean absolute error |
| --- | --- | ---: | ---: |
| 0, 1234, 42, 8192 | 504, 1704, 198, 198 | 0.00003302734 | 0.00000351596 |
| 0, 1234, 42, 17 | 504, 1704, 198, 198 | 0.00003302734 | 0.00000340582 |

Changing only the last token left the first three rows identical within
each implementation. The last MoonBit row changed by up to 10.19103
despite unchanged top-1 IDs. Repeating the original MoonBit run gave
byte-identical stdout. This covers two short fixed sequences. Tokenization,
generation, long contexts, other architectures and throughput are outside this test.
