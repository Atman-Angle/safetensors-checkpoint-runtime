# MoonBit SafeTensors Checkpoint Runtime

A MoonBit runtime library for reading SafeTensors checkpoints by byte range, decoding common dtypes, validating sharded indexes, and checking model tensor contracts.

## Project status

The repository is being built as a production-oriented MoonBit foundation. The public implementation will grow from the following boundaries.

- Metadata-only inspection without payload reads
- Single-tensor raw range reads
- F16, BF16, and F32 decoding
- Hugging Face style shard indexes
- Structured checkpoint contract errors
- Native and wasm-gc or js compatible core byte parsing

See the public issues and commit history for the implementation sequence. Internal planning material stays outside this repository.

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

Run the same in-memory suite on Native and JavaScript from the repository root.
The JavaScript run uses Node.js. The suite was verified with MoonBit
`0.1.20261126` and Node.js `24.11.1`.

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
for numeric decoding. Numeric decoding is a separate runtime operation.

## License

Apache-2.0. See [LICENSE](LICENSE).
