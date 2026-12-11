'# Changelog

## Unreleased

- Initialized the public repository boundary.
- Added compatibility, security, CI, and fixture conventions.
- Added the `ByteSource` and `BytesSource` APIs for exact byte ranges, direct
  reads into caller-owned buffers, and structured source errors.
- Added reusable range-read recording for tests and verified identical
  in-memory behavior on Native and JavaScript. The source API is new.
- Added metadata-only single-file inspection through `format.Header::open`,
  including tensor shape and layout checks, structured errors, and configurable
  limits. Unknown dtype codes retain their declared byte ranges. Added
  reproducible SafeTensors fixtures for the format boundary.
- Added single-tensor raw reads and header-order streaming with per-operation
  I/O limits and transfer statistics. Added F32, F16, and BF16 conversion into
  caller-provided buffers with NumPy reference fixtures.
- Added Hugging Face style shard index parsing with a `ShardResolver`
  boundary, lazy per-shard metadata, shard name safety rules, and a full
  bidirectional consistency check over `weight_map` and `metadata.total_size`.
'
