'# Fixture conventions

Fixtures will be generated from Python `safetensors` and NumPy with a pinned environment. Each fixture records its source parameters, expected tensor metadata, expected raw ranges, and reference values.

Required fixture groups include valid single-file checkpoints, valid sharded checkpoints, truncation, malformed JSON, duplicate keys, unsafe shard names, invalid offsets, resource limits, unknown dtypes, scalar tensors, and contract mismatches.

Large model weights are not committed. The test harness should download or generate them explicitly and record a content hash.

## Byte-source fixtures

The A-01 through A-06 tests use inline fixtures in
[`source/byte_source_test.mbt`](../source/byte_source_test.mbt). The primary
fixture contains eight bytes in hex order `00 80 ff 42 13 37 00 fe`. The
short-read fixture reports an eight-byte snapshot with a simulated transfer
boundary at offset 3. The snapshot-change test starts with `HEADdata` and
injects replacements that change the length, header, or payload.

Run the recorded example on either backend.

```powershell
moon test --target native --target-dir target/moon --filter 'A-05 records*' --deny-warn
moon test --target js --target-dir target/moon --filter 'A-05 records*' --deny-warn
```

| Operation | Offset | Requested bytes | Returned bytes | Range reads |
| --- | ---: | ---: | ---: | ---: |
| `size()` | | 0 | 0 | 0 |
| `read_range(1, 3)` | 1 | 3 | 3 | 1 |
| `read_range_into(5, 2, destination)` | 5 | 2 | 2 | 1 |
| **Total** | | **5** | **5** | **2** |

The buffer for the last request starts as `a5 a5 a5` and ends as `37 00 a5`.
The counts measure logical requests forwarded by the test source. A forwarded
short read or a change detected during transfer contributes its actual byte
count. Empty requests and insufficient destination capacity contribute zero
calls and bytes.
'
