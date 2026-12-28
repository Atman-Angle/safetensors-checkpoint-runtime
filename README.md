# MoonBit SafeTensors Checkpoint Runtime

A MoonBit library for reading named tensors from single-file and sharded
SafeTensors checkpoints and decoding F32, F16, and BF16 weights.

[中文使用指南](guides/usage.zh-CN.md) · [Mooncakes](https://mooncakes.io/docs/Atman-Angle/safetensors-checkpoint-runtime) · [Release](https://github.com/Atman-Angle/safetensors-checkpoint-runtime/releases/latest) · [Validation results](guides/validation.md)

## Try it with a local file

Run these commands in PowerShell 7 on Windows or Linux with
`moonc v1.0.0-rc3+59b6157b9` and a Native compiler. The tiny checkpoint is
included. No Python or model download is required.

```powershell
git clone https://github.com/Atman-Angle/safetensors-checkpoint-runtime.git
Set-Location safetensors-checkpoint-runtime
moon build cli --target native --target-dir target/moon --deny-warn
$cli = './target/moon/native/debug/build/cli/cli.exe'
& $cli inspect fixtures/acceptance/single.safetensors
& $cli check-contract fixtures/acceptance/single.safetensors fixtures/acceptance/contract.json --extra reject --json
& $cli check-contract fixtures/acceptance/single.safetensors fixtures/acceptance/contract-mismatch.json --json
$LASTEXITCODE
```

Look for a scalar, a BF16 vector and an F16 matrix. The matching contract
returns `ok: true` and `payload_bytes: "0"`. The mismatched contract returns
exit code `1`. Substitute your own file or
`model.safetensors.index.json` for inspection, then write a contract for
your model. See [CLI options and exit codes](#native-cli).

| Goal | Start here |
| --- | --- |
| Load one weight in MoonBit | [Runnable consumer](guides/usage.zh-CN.md) · [Raw bytes and decoding](#raw-reads-and-numeric-decoding) |
| Open a multi-file export | [Shard resolver and limits](#sharded-checkpoints) |
| Detect missing names or incompatible shapes before loading | [Checkpoint contracts](#checkpoint-contracts) |
| Check a real BF16 model against Python | [Lyric-135M reproduction and results](guides/validation.md#full-forward-pass) |
| Compare existing MoonBit readers | [Reader behavior and migration](guides/validation.md#reader-comparison) |

## Install 0.1.3

From a MoonBit project, run the following command.

```powershell
moon add Atman-Angle/safetensors-checkpoint-runtime@0.1.3
```

[The standalone consumer](fixtures/check_install.py) creates a new project,
installs this version from Mooncakes and tests a named F16 scalar, its raw
bytes, decoding to 1.5 and both passing and failing contracts.

## Verification and support

| Surface | Verified scope | Limits |
| --- | --- | --- |
| Windows x64 and Linux x64 | Native regular files, CLI, offsets over 4 GiB | Keep the entire checkpoint stable. A failed snapshot check invalidates the read. |
| JavaScript | In-memory core, shards, contracts, decoding | Supply a ByteSource and resolver. The Native CLI requires a Native build. |
| F16, BF16, F32 | Raw bytes and binary32 decoding | Other recognized types have layout checks and raw reads. Unsupported decoders return typed errors. |
| Unknown dtype | Raw access after structural checks | No inferred element width. Decoding reports UnknownDType. |

macOS and other backends have no release qualification here. A single request
defaults to 100,000,000 bytes. Materializing one tensor requires an indexable
buffer. See the [fixture guide](fixtures/README.md) for exact limits tested,
policy differences, and downstream migration.

### Reproduce the current source checks

Use a clean checkout of `v0.1.3`, MoonBit 0.1.20261218
(`moonc v1.0.0-rc3+59b6157b9`), Python 3.12.7 and Node 24.11.1.
The [CI installer](.github/install-moon.ps1) pins the compiler and core archives.
Run these commands from the root. The real-model step downloads about 269 MB.
Use a stable directory and omit --download to reuse verified files.

```powershell
git rev-parse HEAD
moon version --all
python -m pip install -r fixtures/requirements.txt
python -B fixtures/check_install.py
python -B fixtures/test_lyric_checks.py
moon fmt --check --target-dir target/moon
moon check --target native --target-dir target/moon --deny-warn
moon check --target js --target-dir target/moon --deny-warn
moon test --target native --target-dir target/moon --deny-warn
moon test --target js --target-dir target/moon --deny-warn
python -B fixtures/check_lyric.py ../lyric-42da228 --download > lyric-report.json
python -B fixtures/check_runtime.py --model ../lyric-42da228
python -B fixtures/check_modelhub.py
```

For the CLI demonstration use the [Native commands](#native-cli) below.
The [main CI runs](https://github.com/Atman-Angle/safetensors-checkpoint-runtime/actions/workflows/ci.yml?query=branch%3Amain)
show the tested source commits. The [release notes](https://github.com/Atman-Angle/safetensors-checkpoint-runtime/releases/tag/v0.1.3)
link to the rc3 acceptance snapshot and the published Mooncakes package.
The [fixed Lyric-135M comparison](fixtures/README.md#real-bf16-checkpoint)
checks 1,152 decoded values from different shards, two contracts and the
full metadata, absolute ranges and raw SHA-256 of all 272 tensors. The [runtime probes](fixtures/README.md#runtime-boundaries)
record repeated reads, working set and handle counts.

## Project status

The single-file reader accepts a `ByteSource`, validates the checkpoint header
and layout, and returns tensor metadata and payload bytes by name. The included
`BytesSource` lets callers pass checkpoint bytes they already have in memory.
Metadata inspection reads zero payload bytes through the source, and a named
read requests only the target tensor's payload range. Callers can also read
each tensor in header order or decode supported payloads into MoonBit `Float`s.

The sharded reader parses a Hugging Face style index, resolves a tensor name
to one shard, and opens only that shard's header on demand.

Both readers can validate a model's tensor contract using checkpoint metadata.
The Native CLI inspects checkpoint metadata and validates contracts in text or JSON.

## Reproduce a named tensor read

From the repository root, run the public API tests on either backend. The
tests embed the checkpoint bytes so the sample runs without a model download
or a Python installation.

```powershell
moon test --target native --target-dir target/moon --filter 'C-0*' --deny-warn
moon test --target js --target-dir target/moon --filter 'C-0*' --deny-warn
```

| Input | Result checked by the test |
| --- | --- |
| [float_decode.safetensors](fixtures/single-file/float_decode.safetensors), tensor `f32` (C-03) | `Checkpoint::tensor` returns dtype `F32` and shape `[17]`. `read_raw` returns 68 bytes from `[192, 260)`. `decode_into` produces 17 values that match the NumPy reference, including `1.0`, `-1.0`, and `-2.5` at indices 7–9. |
| [Four-tensor range fixture](runtime/checkpoint_test.mbt), tensor `target` (C-01) | The recorded reads are `[0, 8)` for the prefix, `[8, 233)` for the header, and `[234, 238)` for the tensor. The payload returned is `00 00 a0 3f` and other tensors' payloads are skipped. |
| Same four-tensor fixture, name `missing` (C-01) | Returns `TensorNotFound("missing")` with zero additional payload reads. |

C-03 verifies the decoded values. C-01 verifies the exact byte ranges recorded
at the `ByteSource` boundary. See the [F32 test](decode/floats_test.mbt) and
[fixture conventions](fixtures/README.md#floating-point-reference).

## Byte source

The `source` package provides `ByteSource` and its in-memory implementation,
`BytesSource`. Offsets and lengths are unsigned 64-bit byte counts. Reads return
the full half-open range or a structured `ReadError`. Empty requests succeed up
to and including EOF and contribute zero range reads. The
`read_range_into(offset, length, destination)` method checks capacity up front
and writes directly into the start of a caller-provided `FixedArray[Byte]`.

A source represents one stable snapshot. A mutable backend must validate the
snapshot on size queries and reads, including same-length changes, and return
`SourceChanged` when its identity changes. Both `SourceChanged` and
`ShortRead` report how many bytes were transferred before failure. The caller
must discard the destination after a failed transfer.

## Run all tests

Run the same in-memory suite on Native and JavaScript from the repository root.
The JavaScript run uses Node.js. The suite was verified with MoonBit
`0.1.20261218` (`moonc v1.0.0-rc3+59b6157b9`) and Node.js `24.11.1`.

```powershell
moon fmt --check --target-dir target/moon
moon test --target native --target-dir target/moon --deny-warn
moon test --target js --target-dir target/moon --deny-warn
```

See the fixture and recorded read counts in [Fixture conventions](fixtures/README.md).

## Single-file metadata inspection

`format.Header::open(source, limits?, budget?)` validates a SafeTensors file
through a `source.ByteSource`. It reads the eight-byte little-endian prefix
and the declared UTF-8 JSON header. It computes the payload location from
the prefix and validates relative tensor ranges against the file size.
Inspection does not read payload bytes.

`Header::tensor(name)` and `Header::list_tensors()` expose the dtype, shape,
element count, relative byte offset, and byte length. Add
`header.layout.data_offset` to a tensor's relative offset to obtain its
absolute file offset. The list follows JSON header order. `Header::metadata()`
returns a copy of the optional string metadata.

The parser requires a JSON object starting at the first header byte and
permits ASCII space padding. Tensor objects require exactly `dtype`,
`shape`, and `data_offsets`. Duplicate decoded keys, invalid UTF-8, reversed
or out-of-bounds ranges, overlaps, gaps, and trailing payload bytes raise
structured errors. Empty tensors occupy zero bytes and may share a range
boundary. An empty shape represents one scalar element.

Layout recognizes BOOL, signed and unsigned 8-, 16-, 32-, and 64-bit
integers, F16, BF16, F32, F64, C64, F8_E4M3, F8_E5M2, F8_E8M0, F6_E2M3,
F6_E3M2, and F4. Packed tensors must end at a byte boundary. Unknown
codes retain their declared ranges and produce `UnknownDType` when checked
for numeric decoding.

`Limits` configures file length, header length, tensor count, rank, dimension
length, and element count. The defaults cap the header at 100,000,000 bytes,
tensor count at 1,000,000, and rank at 64. `ReadBudget` caps individual reads
and their total, including the fixed prefix. Header lengths above 100,000,000
bytes are rejected even if the caller raises the limit.

## Raw reads and numeric decoding

`runtime.Checkpoint::open(source, limits~, budget~)` binds the validated header
to its `ByteSource` snapshot. `read_raw(name, budget~)` returns the named
tensor's bytes with one payload range read for a nonempty tensor.
`read_all(consumer, budget~)` calls `consumer(spec, bytes)` in JSON header order,
including empty tensors, and reads each tensor after the preceding callback
returns. The caller controls how long to retain the delivered bytes.

Each payload operation starts with its own `format.ReadBudget`. The defaults
allow 100,000,000 bytes per range and 100,000,008 bytes in total. For larger
operations supply explicit limits. An owned tensor is limited to
2,147,483,647 bytes by the signed index width. `read_all` reports logical range
calls, requested bytes, and returned bytes. A `Limit` carries the counters
before the rejected request. A source or consumer error carries the counters
through the failing operation, including partial bytes reported by the source.
Opening the checkpoint is accounted for by the separate header budget.

`decode.decode_into(dtype, bytes[:], destination)` accepts a little-endian
F32, F16, or BF16 buffer and writes into a caller-owned `FixedArray[Float]`.
It returns the number of elements written and leaves any spare capacity
untouched. It validates byte alignment and capacity before writing. Finite
values, signed zeros, and signed infinities are represented exactly. NaN
classification is portable across backends. Raw reads accept any validated
dtype. Decode returns `DType(UnsupportedDecode(dtype))` for recognized types
without a decoder and `DType(UnknownDType(code))` for unrecognized codes.

See the [NumPy reference fixtures](fixtures/README.md#floating-point-reference)
for the comparison rules and reproduction commands.

## Sharded checkpoints

`index.parse_index(source, limits~, budget~)` reads one Hugging Face style index
document in a single range read and returns a `ShardIndex`. `shard_of(name)`,
`iter_entries()`, and `shard_names()` expose the weight map, and `total_size()`
returns the declared `metadata.total_size`. The document must contain exactly
`metadata` and `weight_map`, `metadata` must declare an unsigned `total_size`,
and unknown metadata keys are validated and discarded. Leading and trailing
JSON whitespace and a leading byte order mark are accepted. Duplicate keys,
malformed JSON, unknown top-level fields, oversized documents, and exhausted
budgets raise structured `IndexError`s. Number syntax is checked even in
discarded metadata. The entry limit applies before decoding another mapping.

Every shard name is validated while parsing. Absolute paths, drive letters,
path separators, colons, C0 and C1 controls, DEL, empty names, `.`, `..`, names
ending in a dot or space, and Windows reserved device names raise
`UnsafeShardName` before any shard is opened. Reserved names include `CONIN$`,
`CONOUT$`, and `COM` or `LPT` followed by `¹`, `²`, or `³`, with or without an
extension.

`shard.ShardedCheckpoint::open(index_source, resolver, limits~, index_limits~, budget~, cache_limits~)`
binds the validated index to a `ShardResolver`. See the
[two-shard resolver example](guides/usage.zh-CN.md#自定义-shardresolver)
for a runnable Native test. The resolver receives only
validated plain file names and returns an independent `ByteSource` for each
shard. Bind the resolver to the same immutable checkpoint revision as the
index so that lazy and repeated opens agree. `tensor(name, budget~)` and
`read_raw(name, budget~)` open only the shard that holds the tensor. Before
calling the resolver, an uncached open requires a range budget of at least 8
bytes and a remaining total budget of at least 10 bytes. The runtime checks
the exact header length after reading the prefix. The operation budget covers
newly read shard headers and payload, and budget errors report the remaining
allowance.

Named reads reuse cached headers and their source snapshots. The default cache
retains up to 32 shards and 256 MiB of combined logical file size. Callers may
adjust either limit through `cache_limits~`. A shard that exceeds the remaining
cache capacity is used for the current call and opened again on future calls.
Its header is charged to each call that opens it.

Shard metadata is cached under the validated index name. Names are not folded
to a common case, because that would merge two distinct files on a
case-sensitive file system; a case-insensitive file system can therefore open
one physical file twice, which `check_consistency` reports as a shard mismatch
when both names appear in the index.

`check_consistency(budget~)` traverses every mapping and checks shards one at a
time. It reuses existing cache entries and releases any temporary source after
checking its shard. It fails when a mapped tensor is missing from its shard
header, when a shard header declares a tensor that the index does not map to
that shard, when a mapped shard cannot be opened, or when the declared
`total_size` differs from the sum of the mapped tensors' payload bytes. It
returns the shard count, the tensor count, and the computed total. Some Hugging
Face exports of tensor views report backing storage bytes in `total_size`.
For these exports, call
`check_consistency(allow_larger_declared_total=true)`. This accepts a declared
total greater than the actual payload bytes. The report still gives the
actual total. Smaller declarations and missing or inconsistent shard mappings
still fail. Calls without this option require an exact match.

## Checkpoint contracts

Build a `contract.Contract` from an array of `contract.TensorRequirement`s.
Each requirement declares a tensor name, a `format.DType`, and an exact
`Array[UInt64]` shape. An empty shape denotes a scalar. Repeated names are
checked against every declaration in array order.

```moonbit
let requirements = @contract.Contract::new([
  @contract.TensorRequirement::new("weight", @format.F32, [128UL, 64UL]),
  @contract.TensorRequirement::new("bias", @format.F32, [128UL]),
])
let report = checkpoint.check_contract(requirements, policy=WarnExtra)
```

`ContractReport` exposes `missing`, `dtype_mismatches`, `shape_mismatches`,
`extra_warnings`, and `extra_errors`. Missing tensors include the requirement
and its zero-based position. Mismatches carry the position, expected and
actual values, and the shard name when available. `AllowExtra` is the default.
`WarnExtra` reports extras while allowing success. `RejectExtra` returns
them as errors. Call `report.is_success()` to check the result.
The outcome stays fixed if the caller consumes entries from the diagnostic
arrays. For callers with validated metadata, `contract.check_contract`
accepts a name lookup and an inventory and returns `ContractReport[Unit]`.

`runtime.Checkpoint::check_contract` uses its open header without further
reads. `shard.ShardedCheckpoint::check_contract` checks the index against
every referenced shard header under one `budget~`. It reuses cached headers
and accepts `allow_larger_declared_total~` under the same rules as
`check_consistency`. Mapping, resolver, header, and budget failures during
the check return the original `ShardError` in `report.validation_error`.
If the mapped payload total overflows, `report.validation_location` identifies
the tensor and shard that triggered it. Sharded comparison runs as headers
are traversed and retains diagnostics for the final report. Validation
failures discard those diagnostics. Errors from opening the checkpoint are
returned by `open`. Both contract methods read zero tensor payload bytes.

```powershell
moon test --target native --target-dir target/moon --filter 'E-0*' --deny-warn
moon test --target js --target-dir target/moon --filter 'E-0*' --deny-warn
```

## Native CLI

From the repository root, build the executable and run either command. The
pinned MoonBit toolchain produces `cli.exe` on both Windows and Linux.

```powershell
moon build cli --target native --target-dir target/moon --deny-warn
$cli = './target/moon/native/debug/build/cli/cli.exe'
& $cli inspect fixtures/acceptance/single.safetensors
& $cli inspect fixtures/acceptance/model.safetensors.index.json --json
& $cli check-contract fixtures/acceptance/single.safetensors fixtures/acceptance/contract.json --json
```

Both commands inspect metadata. The default input type is a shard index for
paths ending in `.json` and a single checkpoint for other paths. Use
`--kind single|sharded` to override it. Full shard inspection validates the
index in both directions and checks the declared payload total. Pass
`--allow-larger-declared-total` for exporters that count backing storage.

For an index longer than eight bytes the CLI checks the first eight bytes
within the logical index request. A NUL there stops the transfer and returns
`Index/invalid_index`. A mislabeled SafeTensors file therefore contributes
eight returned bytes to the trace even though the request covers the index
size. The library's `parse_index` expects callers to supply a JSON source.

The contract file is a UTF-8 JSON object containing a `required` array. Each
entry has exactly `name`, `dtype`, and `shape`. A shape dimension can be an
unsigned decimal JSON integer or a decimal string in the UInt64 range.
Use an empty array for a scalar. Duplicate object keys are rejected. Repeated
requirements for the same tensor are evaluated independently.

```json
{"required":[{"name":"matrix","dtype":"F16","shape":[2,2]}]}
```

Use `--extra allow|warn|reject` for contract checks. Allow is the default and
warnings preserve exit status `0`. Status `1` means a checkpoint, contract,
input/output, or limit failure. Status `2` means invalid arguments. Text mode
prints the summary and comparisons to stdout and the error to stderr.

`--json` writes one UTF-8 JSON object to stdout on success or failure when stdout
is writable. If report output fails, the CLI exits with status `1` and attempts
to report the output failure on stderr. Version 1
contains `schema_version`, `command`, `checkpoint`, `ok`, `error`, and
`read_stats`, with `kind` once the arguments are valid. `error` is null on
success. On failure it contains a `category`, `code`, `message`, and applicable
location and details. Long diagnostic text fields can be shortened, with
`truncated: true` marking the response. `inspect` adds `tensors`, `shard_count`, and `total_size` on
success. The total is the payload length. Each tensor has `name`, `dtype`,
`shape`, `data_offset`, `byte_length`, `element_count`, and `shard`.
Offsets are relative to the data section. The shard is a filename or null.
For a completed `check-contract` comparison, `report` contains the five
diagnostic arrays described above, including when the comparison fails.
Structural validation failures carry `error` with the relevant file or shard.

Byte counts, offsets, and shape dimensions use decimal strings in JSON to
preserve UInt64 precision in JavaScript. Schema version, JSON character
positions, and contract entry indices are numbers. `read_stats` includes
`range_reads`, `requested_bytes`, `returned_bytes`, and `payload_bytes`.
Counts cover logical nonempty ByteSource requests including the index.
Size checks and destination capacity failures are excluded. Returned bytes
include partial transfers reported by ShortRead or SourceChanged. Io has no
returned count and contributes zero. If an index tail read fails with Io,
the diagnostic describes the failing tail range and the logical index request
still counts the eight prefix bytes already received. These counters do not measure OS traffic.
For each file the meter independently decodes the first eight returned bytes
at offset zero. Every returned range contributes its overlap with the data
area starting at 8 + header length, including repeats. The index has no payload.

JSON also includes read_trace with up to 512 ranges in request order. Each
has shard (null for the command input), absolute offset, requested and returned
lengths as decimal strings. A truncated flag signals omitted entries (including
shard names longer than 512 UTF-16 units). Totals continue counting. Bytes
beyond the prefix received without a complete prefix are reported separately
as unclassified_bytes. Require zero unclassified bytes and an untruncated
trace before using the ranges as proof of metadata-only access.
The separate contract file is limited to 4 MiB and each requirement to rank 64.

The CLI exposes `--max-header-bytes`, `--max-index-bytes`, `--max-tensors`,
`--max-rank`, `--max-elements`, `--max-range-bytes`, and `--max-total-bytes`.
The total budget covers the index and every shard header read by the command.
The CLI caps rank at 64 and charges a conservative 8 MiB output budget to
inventory and contract report entries during collection. After overflow the
CLI stops retaining diagnostics and finishes structural validation. Validation
errors take precedence over `Limit` for `report bytes`. Library calls still
return complete reports. This charge does not bound process memory.

`native.FileSource::open(path)` provides a Native-only local `ByteSource`. It
pins a regular file with a read-only handle and rejects a link at the final
path component. Windows opens the file without sharing write or delete
access. POSIX checks file identity, size, and timestamps before and after
reads. Large reads use up to 32 MiB per system call within one logical range.

On Linux each open source also uses one [inotify](https://man7.org/linux/man-pages/man7/inotify.7.html)
instance and an extra descriptor to catch writes within one timestamp tick.
The watch uses `/proc/self/fd`. If setup fails, opening the file returns
`FileIo`. Include cached shards when sizing descriptor and inotify limits.
Keep the checkpoint and its directory stable for the entire operation.
Use an immutable local revision for all shards. Concurrent memory-mapped
writes and remote filesystem changes can escape notification. Reopen the
entire checkpoint after `SourceChanged` and discard partial results.

For a metadata-only shard inventory in library code, use
`ShardedCheckpoint::inspect(visit, budget~, allow_larger_declared_total~)`.
The visitor can receive entries before a later consistency error. Publish the
completed result after the method returns successfully. `DType::code()`
returns the original wire code for an unknown dtype.


## License

Apache-2.0. See [LICENSE](LICENSE).
