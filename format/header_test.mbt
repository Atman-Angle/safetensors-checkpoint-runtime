///|
fn open_fixture(bytes : Bytes) -> @format.Header raise @format.FormatError {
  @format.Header::open(@source.BytesSource::new(bytes))
}

///|
#warnings("-result_error_return")
fn open_result(
  source : &@source.ByteSource,
  limits~ : @format.Limits = @format.Limits::default(),
  budget~ : @format.ReadBudget = @format.ReadBudget::default(),
) -> Result[@format.Header, @format.FormatError] {
  Ok(@format.Header::open(source, limits~, budget~)) catch {
    error => Err(error)
  }
}

///|
fn require_tensor(
  header : @format.Header,
  name : String,
) -> @format.TensorSpec raise {
  guard header.tensor(name) is Some(tensor) else {
    fail("missing tensor " + name)
  }
  tensor
}

///|
test "B-01 reads scalar, empty and multidimensional specifications" {
  let header = open_fixture(fixture_reference())
  let scalar = require_tensor(header, "scalar")
  assert_true(scalar.dtype is F32)
  assert_eq(scalar.shape(), [])
  assert_eq(
    (scalar.element_count, scalar.data_offset, scalar.byte_length),
    (1UL, 0UL, 4UL),
  )
  let empty = require_tensor(header, "empty")
  assert_true(empty.dtype is I16)
  assert_eq(empty.shape(), [2UL, 0UL, 3UL])
  assert_eq(
    (empty.element_count, empty.data_offset, empty.byte_length),
    (0UL, 4UL, 0UL),
  )
  let matrix = require_tensor(header, "matrix")
  assert_true(matrix.dtype is I16)
  assert_eq(matrix.shape(), [2UL, 3UL])
  assert_eq(
    (matrix.element_count, matrix.data_offset, matrix.byte_length),
    (6UL, 4UL, 12UL),
  )
  let copy = matrix.shape()
  copy[0] = 99UL
  assert_eq(matrix.shape(), [2UL, 3UL])
}

///|
test "B-01 accepts packed widths and preserves JSON order" {
  let header = open_fixture(fixture_packed_unordered())
  assert_eq(header.list_tensors().map(tensor => tensor.name), [
    "tail", "head", "empty",
  ])
  let tail = require_tensor(header, "tail")
  assert_true(tail.dtype is F6_E2M3)
  assert_eq(
    (tail.element_count, tail.data_offset, tail.byte_length),
    (4UL, 1UL, 3UL),
  )
  let head = require_tensor(header, "head")
  assert_true(head.dtype is F4)
  assert_eq(
    (head.element_count, head.data_offset, head.byte_length),
    (2UL, 0UL, 1UL),
  )
}

///|
test "B-02 inspection requests exactly prefix and header bytes" {
  let recorder = @testsupport.RecordingSource::new(
    @source.BytesSource::new(fixture_reference()),
  )
  let header = @format.Header::open(recorder)
  assert_eq(
    (
      header.layout.header_offset,
      header.layout.data_offset,
      header.layout.file_size,
    ),
    (8UL, 232UL, 248UL),
  )
  assert_eq(header.list_tensors().map(tensor => tensor.name), [
    "scalar", "empty", "matrix",
  ])
  assert_true(header.tensor("absent") is None)
  let metadata = header.metadata()
  assert_eq(metadata.get("creator"), Some("张😀"))
  metadata["creator"] = "replacement"
  assert_eq(header.metadata().get("creator"), Some("张😀"))
  let expected : Array[@testsupport.RangeRead] = [
    { offset: 0UL, requested: 8UL, returned: 8UL, },
    { offset: 8UL, requested: 224UL, returned: 224UL, },
  ]
  assert_eq(recorder.reads(), expected)
}

///|
// Reports a logical size independently of the bytes present in memory.
struct SizedSource {
  size : UInt64
  bytes : Bytes
}

///|
impl @source.ByteSource for SizedSource with fn size(self) {
  Ok(self.size)
}

///|
impl @source.ByteSource for SizedSource with fn read_range(
  self,
  offset,
  requested,
) {
  let available = self.bytes.length().to_uint64()
  let start = offset.min(available)
  let returned = requested.min(available - start)
  if returned < requested {
    Err(@source.ShortRead(offset~, requested~, returned~))
  } else {
    @source.ByteSource::read_range(
      @source.BytesSource::new(self.bytes),
      offset,
      requested,
    )
  }
}

///|
impl @source.ByteSource for SizedSource with fn read_range_into(
  self,
  offset,
  requested,
  _,
) {
  Err(
    @source.Io(
      offset~,
      requested~,
      size=self.size,
      reason="unexpected buffer read",
    ),
  )
}

///|
test "B-03 rejects truncated files and propagates short transfers" {
  assert_true(
    open_result(@source.BytesSource::new(fixture_truncated_prefix()))
    is Err(InvalidHeader(field="prefix", ..)),
  )
  assert_true(
    open_result(@source.BytesSource::new(fixture_truncated_header()))
    is Err(InvalidHeader(field="header", ..)),
  )
  let source : SizedSource = { size: 248UL, bytes: fixture_truncated_header(), }
  assert_true(
    open_result(source)
    is Err(Source(ShortRead(offset=8UL, requested=224UL, returned=223UL))),
  )
  let source : SizedSource = { size: 248UL, bytes: fixture_truncated_prefix(), }
  assert_true(
    open_result(source)
    is Err(Source(ShortRead(offset=0UL, requested=8UL, returned=7UL))),
  )
}

///|
test "B-04 rejects broken encoding, syntax and duplicate decoded keys" {
  assert_true(
    open_result(@source.BytesSource::new(fixture_invalid_utf8())) is Err(Utf8),
  )
  assert_true(
    open_result(@source.BytesSource::new(fixture_invalid_json()))
    is Err(Json(..)),
  )
  assert_true(
    open_result(@source.BytesSource::new(fixture_leading_zero()))
    is Err(Json(..)),
  )
  assert_true(
    open_result(@source.BytesSource::new(fixture_invalid_exponent()))
    is Err(Json(..)),
  )
  assert_true(
    open_result(@source.BytesSource::new(fixture_duplicate_tensor()))
    is Err(DuplicateKey(key="x", tensor=None, ..)),
  )
  assert_true(
    open_result(@source.BytesSource::new(fixture_duplicate_field()))
    is Err(DuplicateKey(key="dtype", tensor=Some("x"), ..)),
  )
  assert_true(
    open_result(@source.BytesSource::new(fixture_duplicate_metadata()))
    is Err(DuplicateKey(key="k", tensor=None, ..)),
  )
}

///|
test "B-05 reports every invalid layout at the offending range" {
  for
    (bytes, tensor, offset, reason) in [
      (
        fixture_out_of_bounds(),
        Some("x"),
        2UL,
        "data offset exceeds payload size",
      ),
      (fixture_reversed(), Some("x"), 1UL, "reversed data offsets"),
      (fixture_overlap(), Some("y"), 1UL, "overlapping data offsets"),
      (fixture_gap(), Some("y"), 2UL, "gap before tensor"),
      (fixture_trailing(), None, 1UL, "trailing payload bytes"),
      (
        fixture_length_mismatch(),
        Some("x"),
        0UL,
        "offset length does not match dtype and shape",
      ),
      (fixture_unaligned(), Some("x"), 0UL, "tensor is not byte aligned"),
    ] {
    guard open_result(@source.BytesSource::new(bytes))
      is Err(
        InvalidLayout(
          tensor=found_tensor,
          offset=found_offset,
          reason=found_reason,
        ),
      ) else {
      fail("expected layout error: " + reason)
    }
    assert_eq(
      (found_tensor, found_offset, found_reason),
      (tensor, Some(offset), reason),
    )
  }
}

///|
test "B-06 checks exact UInt64 shape arithmetic before sizing a tensor" {
  assert_true(
    open_result(@source.BytesSource::new(fixture_dimension_overflow()))
    is Err(
      InvalidLayout(
        tensor=Some("x"),
        reason="shape dimension exceeds UInt64",
        ..
      ),
    ),
  )
  assert_true(
    open_result(@source.BytesSource::new(fixture_shape_overflow()))
    is Err(
      InvalidLayout(tensor=Some("x"), reason="shape product exceeds UInt64", ..),
    ),
  )
  assert_true(
    open_result(@source.BytesSource::new(fixture_byte_length_overflow()))
    is Err(
      InvalidLayout(
        tensor=Some("x"),
        reason="tensor byte length exceeds UInt64",
        ..
      ),
    ),
  )
  let tensor = require_tensor(open_fixture(fixture_large_empty()), "x")
  assert_eq(tensor.shape(), [0xffff_ffff_ffff_ffffUL, 2UL, 0UL])
  assert_eq((tensor.element_count, tensor.byte_length), (0UL, 0UL))
}

///|
test "B-06 enforces structure limits incrementally and never requests payload" {
  let base = @format.Limits::default()
  for
    (limits, resource, tensor, actual, maximum) in [
      ({ ..base, max_rank: 2UL, }, "rank", Some("empty"), 3UL, 2UL),
      ({ ..base, max_dimension: 2UL, }, "dimension", Some("empty"), 3UL, 2UL),
      ({ ..base, max_elements: 5UL, }, "elements", Some("matrix"), 6UL, 5UL),
      ({ ..base, max_tensors: 2UL, }, "tensors", None, 3UL, 2UL),
    ] {
    let recorder = @testsupport.RecordingSource::new(
      @source.BytesSource::new(fixture_reference()),
    )
    guard open_result(recorder, limits~)
      is Err(
        Limit(
          resource=found_resource,
          actual=found_actual,
          maximum=found_maximum,
          tensor=found_tensor,
        ),
      ) else {
      fail("expected limit on " + resource)
    }
    assert_eq(
      (found_resource, found_tensor, found_actual, found_maximum),
      (resource, tensor, actual, maximum),
    )
    assert_eq(recorder.stats().requested_bytes, 232UL)
  }
}

///|
test "B-06 rejects oversized headers and exhausted I/O budgets before reading" {
  let base = @format.Limits::default()
  let oversized : SizedSource = {
    size: 0xffff_ffff_ffff_ffffUL,
    bytes: fixture_header_limit(),
  }
  let recorder = @testsupport.RecordingSource::new(oversized)
  let limits = { ..base, max_header_bytes: 0xffff_ffff_ffff_ffffUL, }
  assert_true(
    open_result(recorder, limits~)
    is Err(
      Limit(
        resource="header bytes",
        actual=0xffff_ffff_ffff_ffffUL,
        maximum=100_000_000UL,
        ..
      ),
    ),
  )
  assert_eq(recorder.stats().requested_bytes, 8UL)
  let recorder = @testsupport.RecordingSource::new(
    @source.BytesSource::new(fixture_reference()),
  )
  assert_true(
    open_result(recorder, limits={ ..base, max_file_bytes: 247UL, })
    is Err(Limit(resource="file bytes", ..)),
  )
  assert_true(
    open_result(recorder, budget={
      max_range_bytes: 7UL,
      max_total_bytes: 232UL,
    })
    is Err(Limit(resource="range bytes", actual=8UL, ..)),
  )
  assert_eq(recorder.reads(), [])
  for
    (limits, range, total, resource) in [
      ({ ..base, max_header_bytes: 223UL, }, 224UL, 232UL, "header bytes"),
      (base, 223UL, 232UL, "range bytes"),
      (base, 224UL, 231UL, "total bytes"),
    ] {
    let recorder = @testsupport.RecordingSource::new(
      @source.BytesSource::new(fixture_reference()),
    )
    let budget : @format.ReadBudget = {
      max_range_bytes: range,
      max_total_bytes: total,
    }
    guard open_result(recorder, limits~, budget~)
      is Err(Limit(resource=found, ..)) else {
      fail("expected limit on " + resource)
    }
    assert_eq(found, resource)
    assert_eq(recorder.stats().requested_bytes, 8UL)
  }
}

///|
test "B-07 preserves unknown widths and rejects numeric decoding" {
  assert_true(
    open_result(@source.BytesSource::new(fixture_unknown_empty_payload()))
    is Err(InvalidLayout(tensor=Some("x"), ..)),
  )
  let source = @source.BytesSource::new(fixture_unknown_dtype())
  let header = @format.Header::open(source)
  let tensor = require_tensor(header, "x")
  assert_true(tensor.dtype is Unknown("FUTURE_24"))
  assert_eq(tensor.dtype.bit_width(), None)
  assert_eq(tensor.shape(), [2UL])
  assert_eq((tensor.data_offset, tensor.byte_length), (0UL, 6UL))
  assert_eq(
    @source.ByteSource::read_range(
      source,
      header.layout.data_offset + tensor.data_offset,
      tensor.byte_length,
    ),
    Ok(b"\x00\x01\x02\x03\x04\x05"),
  )
  assert_true(
    tensor.dtype.check_numeric_dtype() is Err(UnknownDType("FUTURE_24")),
  )
}
