///|
fn checkpoint_bytes(header : Bytes, payload : Bytes) -> Bytes {
  let length = header.length().to_uint64()
  let prefix = Array::makei(8, index => (length >> (index * 8)).to_byte())
  Bytes::from_array(prefix[:]) + header + payload
}

///|
fn mixed_checkpoint() -> Bytes {
  let header = b"{\"tail\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[5,8]}," +
    b"\"target\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[1,5]}," +
    b"\"empty\":{\"dtype\":\"F16\",\"shape\":[0],\"data_offsets\":[8,8]}," +
    b"\"head\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}"
  checkpoint_bytes(header, b"\xa5\x00\x00\xa0\x3f\x11\x22\x33")
}

///|
fn mixed_source() -> @testsupport.RecordingSource {
  @testsupport.RecordingSource::new(
    @source.BytesSource::new(mixed_checkpoint()),
  )
}

///|
fn stats_equal(
  stats : @source.ReadStats,
  reads : UInt64,
  requested : UInt64,
  returned : UInt64,
) -> Unit raise {
  assert_eq(stats, {
    range_reads: reads,
    requested_bytes: requested,
    returned_bytes: returned,
  })
}

///|
test "C-01 reads only the prefix, header and named tensor range" {
  let source = mixed_source()
  let checkpoint = @runtime.Checkpoint::open(source)
  let data_offset = checkpoint.header.layout.data_offset
  let spec = checkpoint.tensor("target")
  assert_eq((spec.data_offset, spec.byte_length), (1UL, 4UL))
  assert_eq(checkpoint.read_raw("target"), b"\x00\x00\xa0\x3f")
  assert_eq(
    checkpoint.read_raw("empty", budget={
      max_range_bytes: 0UL,
      max_total_bytes: 0UL,
    }),
    b"",
  )
  let missing = Ok(checkpoint.read_raw("missing")) catch { error => Err(error) }
  assert_true(missing is Err(@runtime.TensorNotFound("missing")))
  let expected : Array[@testsupport.RangeRead] = [
    { offset: 0UL, requested: 8UL, returned: 8UL, },
    { offset: 8UL, requested: data_offset - 8UL, returned: data_offset - 8UL, },
    { offset: data_offset + 1UL, requested: 4UL, returned: 4UL, },
  ]
  assert_eq(source.reads(), expected)
  stats_equal(source.stats(), 3UL, data_offset + 4UL, data_offset + 4UL)
}

///|
test "C-02 delivers each tensor before its successor is read" {
  let source = mixed_source()
  let checkpoint = @runtime.Checkpoint::open(source)
  let base = checkpoint.header.layout.data_offset
  let delivered = []
  let read_counts = []
  let stats = checkpoint.read_all((spec, bytes) => {
    delivered.push((spec.name, bytes))
    read_counts.push(source.stats().range_reads)
  })
  assert_eq(delivered, [
    ("tail", b"\x11\x22\x33"),
    ("target", b"\x00\x00\xa0\x3f"),
    ("empty", b""),
    ("head", b"\xa5"),
  ])
  assert_eq(read_counts, [3UL, 4UL, 4UL, 5UL])
  let expected : Array[@testsupport.RangeRead] = [
    { offset: base + 5UL, requested: 3UL, returned: 3UL, },
    { offset: base + 1UL, requested: 4UL, returned: 4UL, },
    { offset: base, requested: 1UL, returned: 1UL, },
  ]
  assert_eq(source.reads()[2:].to_owned(), expected)
  stats_equal(stats, 3UL, 8UL, 8UL)
  stats_equal(source.stats(), 5UL, base + 8UL, base + 8UL)
}

///|
suberror RejectedTensor {
  RejectedTensor
}

///|
test "C-02 a consumer failure stops delivery and preserves completed I/O stats" {
  let source = mixed_source()
  let checkpoint = @runtime.Checkpoint::open(source)
  let failed = Ok(checkpoint.read_all((_, _) => raise RejectedTensor)) catch {
    error => Err(error)
  }
  guard failed is Err(@runtime.Consumer(tensor="tail", error~, stats~)) else {
    fail("expected consumer failure on tail")
  }
  assert_true(error is RejectedTensor)
  stats_equal(stats, 1UL, 3UL, 3UL)
  assert_eq(source.reads().length(), 3)
}

///|
test "C-06 enforces both budgets before I/O and resets accounting per operation" {
  let source = mixed_source()
  let checkpoint = @runtime.Checkpoint::open(source)
  let range_budget : @format.ReadBudget = {
    max_range_bytes: 3UL,
    max_total_bytes: 8UL,
  }
  let failed_raw = Ok(checkpoint.read_raw("target", budget=range_budget)) catch {
    error => Err(error)
  }
  guard failed_raw
    is Err(
      @runtime.Limit(
        resource="range bytes",
        actual=4UL,
        maximum=3UL,
        tensor="target",
        stats=raw_stats,
      ),
    ) else {
    fail("expected raw range limit")
  }
  stats_equal(raw_stats, 0UL, 0UL, 0UL)
  assert_eq(source.reads().length(), 2)
  let delivered = []
  let consumer : (@format.TensorSpec, Bytes) -> Unit raise = (spec, _) => {
    delivered.push(spec.name)
  }
  let failed_range = Ok(checkpoint.read_all(consumer, budget=range_budget)) catch {
    error => Err(error)
  }
  guard failed_range
    is Err(
      @runtime.Limit(
        resource="range bytes",
        actual=4UL,
        maximum=3UL,
        tensor="target",
        stats=range_stats,
      ),
    ) else {
    fail("expected streaming range limit")
  }
  stats_equal(range_stats, 1UL, 3UL, 3UL)
  assert_eq(delivered, ["tail"])
  assert_eq(source.reads().length(), 3)
  delivered.clear()
  let failed_total = Ok(
    checkpoint.read_all(consumer, budget={
      max_range_bytes: 4UL,
      max_total_bytes: 7UL,
    }),
  ) catch {
    error => Err(error)
  }
  guard failed_total
    is Err(
      @runtime.Limit(
        resource="total bytes",
        actual=8UL,
        maximum=7UL,
        tensor="head",
        stats=total_stats,
      ),
    ) else {
    fail("expected streaming total limit")
  }
  stats_equal(total_stats, 2UL, 7UL, 7UL)
  assert_eq(delivered, ["tail", "target", "empty"])
  assert_eq(source.reads().length(), 5)
  let exact = checkpoint.read_all((_, _) => (), budget={
    max_range_bytes: 4UL,
    max_total_bytes: 8UL,
  })
  stats_equal(exact, 3UL, 8UL, 8UL)
}

///|
// Supplies a stable logical size without allocating its entire payload.
struct VirtualSource {
  header : Bytes
  file_size : UInt64
  payload : Bytes
  payload_read : (UInt64, UInt64) -> Result[Bytes, @source.ReadError]
}

///|
impl @source.ByteSource for VirtualSource with fn size(self) {
  Ok(self.file_size)
}

///|
impl @source.ByteSource for VirtualSource with fn read_range(self, offset, size) {
  let header_end = self.header.length().to_uint64()
  if offset < header_end {
    @source.ByteSource::read_range(
      @source.BytesSource::new(self.header),
      offset,
      size,
    )
  } else if offset == header_end {
    @source.ByteSource::read_range(
      @source.BytesSource::new(self.payload),
      0UL,
      size,
    )
  } else {
    (self.payload_read)(offset, size)
  }
}

///|
impl @source.ByteSource for VirtualSource with fn read_range_into(_, _, _, _) {
  panic()
}

///|
test "C-06 rejects unmaterializable bytes before reading, while keeping 64-bit offsets" {
  let header = checkpoint_bytes(
    b"{\"large\":{\"dtype\":\"U8\",\"shape\":[9223372036854775808],\"data_offsets\":[0,9223372036854775808]}," +
    b"\"last\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[9223372036854775808,9223372036854775809]}}",
    b"",
  )
  let offset = header.length().to_uint64() + 0x8000_0000_0000_0000UL
  let source = @testsupport.RecordingSource::new(VirtualSource::{
    header,
    file_size: offset + 1UL,
    payload: b"",
    payload_read: (observed, size) => {
      if observed == offset && size == 1UL {
        Ok(b"\xfe")
      } else {
        panic()
      }
    },
  })
  let checkpoint = @runtime.Checkpoint::open(source)
  let budget : @format.ReadBudget = {
    max_range_bytes: 0xffff_ffff_ffff_ffffUL,
    max_total_bytes: 0xffff_ffff_ffff_ffffUL,
  }
  let failed = Ok(checkpoint.read_raw("large", budget~)) catch {
    error => Err(error)
  }
  guard failed
    is Err(
      @runtime.Limit(
        resource="materialized tensor bytes",
        actual=0x8000_0000_0000_0000UL,
        maximum=0x7fff_ffffUL,
        tensor="large",
        stats~,
      ),
    ) else {
    fail("expected materialization limit")
  }
  stats_equal(stats, 0UL, 0UL, 0UL)
  assert_eq(source.reads().length(), 2)
  assert_eq(checkpoint.read_raw("last"), b"\xfe")
  assert_eq(source.reads()[2].offset, offset)
}

///|
test "C-06 reports bytes transferred on a failed read and stops before the next tensor" {
  let bytes = mixed_checkpoint()
  let base = bytes.length().to_uint64() - 8UL
  let source = @testsupport.RecordingSource::new(VirtualSource::{
    header: bytes[:base.to_int()].to_owned(),
    file_size: base + 8UL,
    payload: b"\xa5",
    payload_read: (offset, requested) => {
      if offset == base + 5UL {
        Ok(b"\x11\x22\x33")
      } else {
        Err(@source.ShortRead(offset~, requested~, returned=2UL))
      }
    },
  })
  let checkpoint = @runtime.Checkpoint::open(source)
  let delivered = []
  let failed = Ok(checkpoint.read_all((spec, _) => delivered.push(spec.name))) catch {
    error => Err(error)
  }
  guard failed is Err(@runtime.Source(tensor="target", error~, stats~)) else {
    fail("expected target short read")
  }
  assert_eq(
    error,
    @source.ShortRead(offset=base + 1UL, requested=4UL, returned=2UL),
  )
  stats_equal(stats, 2UL, 7UL, 5UL)
  assert_eq(delivered, ["tail"])
  assert_eq(source.reads().length(), 4)
}

///|
test "C-01 and C-02 detect a changed snapshot on an empty tensor without counting a read" {
  let bytes = mixed_checkpoint()
  let size = bytes.length().to_uint64()
  let base = size - 8UL
  let mut stale = false
  let source = @testsupport.RecordingSource::new(VirtualSource::{
    header: bytes[:base.to_int()].to_owned(),
    file_size: size,
    payload: b"\xa5",
    payload_read: (offset, requested) => {
      if stale {
        Err(
          @source.SourceChanged(
            offset=Some(offset),
            expected_size=size,
            observed_size=size,
            returned=0UL,
          ),
        )
      } else {
        @source.ByteSource::read_range(
          @source.BytesSource::new(bytes),
          offset,
          requested,
        )
      }
    },
  })
  let checkpoint = @runtime.Checkpoint::open(source)
  let delivered = []
  let all = Ok(
    checkpoint.read_all((spec, _) => {
      delivered.push(spec.name)
      if spec.name == "target" {
        stale = true
      }
    }),
  ) catch {
    error => Err(error)
  }
  guard all
    is Err(@runtime.Source(tensor="empty", error=SourceChanged(..), stats~)) else {
    fail("expected read_all to detect a changed snapshot on the empty tensor")
  }
  assert_eq(delivered, ["tail", "target"])
  stats_equal(stats, 2UL, 7UL, 7UL)

  let raw = Ok(checkpoint.read_raw("empty")) catch { error => Err(error) }
  guard raw
    is Err(@runtime.Source(tensor="empty", error=SourceChanged(..), stats~)) else {
    fail("expected read_raw to detect a changed snapshot on the empty tensor")
  }
  stats_equal(stats, 0UL, 0UL, 0UL)
  stats_equal(source.stats(), 4UL, base + 7UL, base + 7UL)
}
