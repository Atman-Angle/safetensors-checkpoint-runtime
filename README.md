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

## License

Apache-2.0. See [LICENSE](LICENSE).
