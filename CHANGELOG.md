# Changelog

## 0.1.4

- Flush text output before writing diagnostics so merged logs retain complete
  lines. A failed output write exits with status 1.
- Preserve the index tail I/O cause while counting the eight prefix bytes.
  Native reads that fail after transferring data now report a short read
  with the number of bytes transferred.
- Check the local shard resolver example in CI and test installed consumers
  when a GitHub release is published.

## 0.1.3

- Charge the CLI contract report budget as diagnostics are collected. After the
  limit is reached, stop retaining diagnostics and continue checking the shard
  structure so validation errors keep their precedence. Library callers still
  receive complete contract reports.
- Add a runnable two-shard resolver example to the Chinese usage guide. The
  standalone installation check compiles and tests the code from the guide.
- Test the header and index parsers against 32 shared raw byte samples on
  Native and JavaScript, with separate expectations for each format.

## 0.1.2

- Include the complete Apache License, Version 2.0 text.
- Qualify the published package with `moonc v1.0.0-rc3+59b6157b9`. Keep the
  runtime types opaque and preserve their public methods and type names.
- Verify the README quickstart from clean public clones on Windows and Ubuntu.

## 0.1.1

- Reject malformed numbers in discarded index metadata and DEL or C1 controls
  in shard names. Enforce the mapping limit before decoding an excess entry.
- Stop the CLI at the binary prefix when a SafeTensors file is passed as JSON.
- Complete large Native transfers in chunks. Linux now requires inotify and
  access to `/proc/self/fd` to detect same-length writes within a timestamp tick.
- Test the checkout with the Lyric forward runner's `--local` mode. Run format,
  Native and JS checks on both CI operating systems.

## 0.1.0

- Measure per-file payload overlap and include bounded JSON read traces.
- Verify Windows and Linux Native builds, CLI behavior and JS core tests in CI.
- Check every Lyric tensor specification and raw digest against Python.
- Add reproducible BF16, high-offset, cache and registry acceptance probes.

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
- Added structured checkpoint contracts with required tensor dtype and shape
  checks, extra tensor policies, and shard validation diagnostics.
- Added the Native file source, the `inspect` and `check-contract` CLI
  commands, and reproducible Native, JavaScript, and modelhub GPT-2 acceptance.
