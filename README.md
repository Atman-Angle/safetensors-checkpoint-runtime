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

## License

Apache-2.0. See [LICENSE](LICENSE).
