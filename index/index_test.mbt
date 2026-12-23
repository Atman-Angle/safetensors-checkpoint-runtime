///|
#warnings("-result_error_return")
fn parse_source_result(
  source : &@source.ByteSource,
  limits~ : @index.IndexLimits = @index.IndexLimits::default(),
  budget~ : @format.ReadBudget = @format.ReadBudget::default(),
) -> Result[@index.ShardIndex, @index.IndexError] {
  Ok(@index.parse_index(source, limits~, budget~)) catch {
    error => Err(error)
  }
}

///|
#warnings("-result_error_return")
fn parse_result(
  bytes : Bytes,
  limits~ : @index.IndexLimits = @index.IndexLimits::default(),
  budget~ : @format.ReadBudget = @format.ReadBudget::default(),
) -> Result[@index.ShardIndex, @index.IndexError] {
  parse_source_result(@source.BytesSource::new(bytes), limits~, budget~)
}

///|
fn index_valid() -> Bytes {
  b"{\"metadata\":{\"total_size\":19},\"weight_map\":{" +
  b"\"alpha\":\"model-00001-of-00002.safetensors\"," +
  b"\"beta\":\"model-00001-of-00002.safetensors\"," +
  b"\"gamma\":\"model-00002-of-00002.safetensors\"," +
  b"\"delta\":\"model-00002-of-00002.safetensors\"}}"
}

///|
// Escapes the backslashes and quotes of a shard name for JSON.
fn json_name(name : String) -> Bytes {
  let mut escaped = ""
  for index in 0..<name.length() {
    let unit = name.get(index).unwrap_or(0)
    if unit == 0x5c || unit == 0x22 {
      escaped = escaped + "\\"
    }
    escaped = escaped + name[index:index + 1].to_owned()
  }
  @utf8.encode(escaped)
}

///|
fn index_with_shard(shard : String) -> Bytes {
  b"{\"metadata\":{\"total_size\":8},\"weight_map\":{\"alpha\":\"" +
  json_name(shard) +
  b"\"}}"
}

///|
test "D-01 parses the weight map, shard order and declared total" {
  let source = @testsupport.RecordingSource::new(
    @source.BytesSource::new(index_valid()),
  )
  let index = @index.parse_index(source)
  assert_eq(index.total_size(), 19UL)
  assert_eq(index.tensor_count(), 4UL)
  assert_eq(index.shard_of("alpha"), Some("model-00001-of-00002.safetensors"))
  assert_eq(index.shard_of("absent"), None)
  assert_eq(index.shard_names(), [
    "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
  ])
  assert_eq(index.iter_entries().collect(), [
    ("alpha", "model-00001-of-00002.safetensors"),
    ("beta", "model-00001-of-00002.safetensors"),
    ("gamma", "model-00002-of-00002.safetensors"),
    ("delta", "model-00002-of-00002.safetensors"),
  ])
  let size = index_valid().length().to_uint64()
  let expected : Array[@testsupport.RangeRead] = [
    { offset: 0UL, requested: size, returned: size, },
  ]
  assert_eq(source.reads(), expected)
}

///|
test "D-02 rejects a tensor mapped twice" {
  assert_true(
    parse_result(
      b"{\"metadata\":{\"total_size\":8},\"weight_map\":{" +
      b"\"alpha\":\"a.safetensors\",\"alpha\":\"b.safetensors\"}}",
    )
    is Err(@index.DuplicateKey(key="alpha", ..)),
  )
  assert_true(
    parse_result(
      b"{\"metadata\":{\"total_size\":8},\"metadata\":{\"total_size\":9}," +
      b"\"weight_map\":{}}",
    )
    is Err(@index.DuplicateKey(key="metadata", ..)),
  )
  assert_true(
    parse_result(
      b"{\"metadata\":{\"total_size\":8,\"total_size\":9},\"weight_map\":{}}",
    )
    is Err(@index.DuplicateKey(key="total_size", ..)),
  )
}

///|
test "D-02 requires both index sections and an unsigned total_size" {
  assert_true(
    parse_result(b"{\"weight_map\":{}}")
    is Err(@index.InvalidIndex(field="metadata", ..)),
  )
  assert_true(
    parse_result(b"{\"metadata\":{\"total_size\":8}}")
    is Err(@index.InvalidIndex(field="weight_map", ..)),
  )
  assert_true(
    parse_result(b"{\"metadata\":{},\"weight_map\":{}}")
    is Err(@index.InvalidIndex(field="total_size", ..)),
  )
  for
    bytes in [
      b"{\"metadata\":{\"total_size\":-1},\"weight_map\":{}}", b"{\"metadata\":{\"total_size\":1.5},\"weight_map\":{}}",
      b"{\"metadata\":{\"total_size\":1e3},\"weight_map\":{}}", b"{\"metadata\":{\"total_size\":\"8\"},\"weight_map\":{}}",
      b"{\"metadata\":{\"total_size\":18446744073709551616},\"weight_map\":{}}",
    ] {
    guard parse_result(bytes)
      is Err(@index.InvalidIndex(field="total_size", ..)) else {
      fail("expected a total_size error")
    }
  }
}

///|
test "D-03 rejects absolute paths, drive letters, traversal and separators" {
  for
    (shard, reason) in [
      ("/etc/passwd", "absolute path"),
      ("\\\\server\\share\\model.safetensors", "absolute path"),
      ("C:\\model.safetensors", "drive letter"),
      ("c:model.safetensors", "drive letter"),
      ("..", "path traversal"),
      (".", "path traversal"),
      ("../escape.safetensors", "path separator"),
      ("..\\escape.safetensors", "path separator"),
      ("nested/model.safetensors", "path separator"),
      ("model.safetensors:stream", "colon in shard name"),
      ("", "empty shard name"),
      ("model.safetensors.", "trailing dot or space in shard name"),
      ("model.safetensors ", "trailing dot or space in shard name"),
      ("NUL", "reserved device name"),
      ("con.safetensors", "reserved device name"),
      ("COM1", "reserved device name"),
      ("lpt9.bin", "reserved device name"),
    ] {
    guard parse_result(index_with_shard(shard))
      is Err(
        @index.UnsafeShardName(
          tensor="alpha",
          shard=found_shard,
          reason=found_reason,
        ),
      ) else {
      fail("expected an unsafe shard name for " + shard)
    }
    assert_eq((found_shard, found_reason), (shard, reason))
  }
  assert_true(
    parse_result(index_with_shard("model-00001-of-00002.safetensors")) is Ok(_),
  )
  for accepted in ["com0.safetensors", "console.safetensors", "model.v2.bin"] {
    assert_true(parse_result(index_with_shard(accepted)) is Ok(_))
  }
}

///|
test "D-01 accepts padded, pretty-printed and byte-order-marked indexes" {
  for
    bytes in [
      b"{\"metadata\":{\"total_size\":8},\"weight_map\":{}}\n", b"{\"metadata\":{\"total_size\":8},\"weight_map\":{}}\r\n",
      b"\n\t {\"metadata\":{\"total_size\":8},\"weight_map\":{}}  \n", b"\xef\xbb\xbf{\"metadata\":{\"total_size\":8},\"weight_map\":{}}",
      b"{\n  \"metadata\": {\n    \"total_size\": 8\n  },\n  \"weight_map\": {}\n}\n",
    ] {
    guard parse_result(bytes) is Ok(index) else {
      fail("expected a valid index")
    }
    assert_eq(index.total_size(), 8UL)
  }
  assert_true(
    parse_result(b"{\"metadata\":{\"total_size\":8},\"weight_map\":{}} x")
    is Err(@index.Json(..)),
  )
}

///|
test "D-02 validates the integer part of discarded metadata numbers" {
  let prefix = b"{\"metadata\":{\"total_size\":0,\"extra\":[{\"number\":"
  let suffix = b"}]},\"weight_map\":{}}"
  for number in [b"00", b"01", b"-02.0", b"01e3", b"-00E-1"] {
    guard parse_result(prefix + number + suffix)
      is Err(@index.Json(position~, reason="leading zero in JSON number")) else {
      fail("expected a leading zero error")
    }
    let sign = if number[0] == b'-' { 1 } else { 0 }
    assert_eq(position, prefix.length() + sign)
  }
  for number in [b"0", b"-0", b"0.01", b"-0.0e+02", b"0e2", b"10.01E-01"] {
    assert_true(parse_result(prefix + number + suffix) is Ok(_))
  }
}

///|
test "D-02 rejects duplicate keys inside discarded metadata values" {
  assert_true(
    parse_result(
      b"{\"metadata\":{\"total_size\":8,\"origin\":{\"k\":1,\"k\":2}}," +
      b"\"weight_map\":{}}",
    )
    is Err(@index.DuplicateKey(key="k", ..)),
  )
}

///|
test "D-03 rejects a control character in a shard name" {
  for shard in ["a\u007f", "\u0080.bin", "x\u009b.bin", "\u009f"] {
    assert_true(
      parse_result(index_with_shard(shard))
      is Err(
        @index.UnsafeShardName(reason="control character in shard name", ..),
      ),
    )
  }
  assert_true(parse_result(index_with_shard("模型\u00a0.bin")) is Ok(_))
  guard parse_result(
      b"{\"metadata\":{\"total_size\":8},\"weight_map\":{" +
      b"\"alpha\":\"model\\u0000.safetensors\"}}",
    )
    is Err(
      @index.UnsafeShardName(
        tensor="alpha",
        shard=found_shard,
        reason=found_reason,
      ),
    ) else {
    fail("expected a control character error")
  }
  assert_eq(found_reason, "control character in shard name")
  assert_eq(found_shard.get(5).unwrap_or(1), 0)
}

///|
test "D-03 rejects malformed index documents without partial results" {
  assert_true(parse_result(b"") is Err(@index.InvalidIndex(field="index", ..)))
  assert_true(
    parse_result(b"[]") is Err(@index.InvalidIndex(field="index", ..)),
  )
  assert_true(
    parse_result(b"{\"metadata\":{\"total_size\":8}") is Err(@index.Json(..)),
  )
  assert_true(
    parse_result(b"{\"metadata\":{\"total_size\":8},\"weight_map\":{}}x")
    is Err(@index.Json(..)),
  )
  assert_true(
    parse_result(
      b"{\"metadata\":{\"total_size\":8},\"weight_map\":{},\"extra\":1}",
    )
    is Err(@index.InvalidIndex(field="extra", ..)),
  )
  assert_true(
    parse_result(b"{\"metadata\":{\"total_size\":8},\"weight_map\":{\"a\":1}}")
    is Err(@index.Json(..)),
  )
  assert_true(
    parse_result(b"{\"metadata\":{\"total_size\":08},\"weight_map\":{}}")
    is Err(@index.Json(..)),
  )
  assert_true(parse_result(b"\xff\xfe") is Err(@index.Utf8))
}

///|
test "D-03 keeps unknown metadata values and bounds their nesting" {
  guard parse_result(
      b"{\"metadata\":{\"total_size\":8,\"origin\":{\"tool\":[\"a\",1,true,null]}}," +
      b"\"weight_map\":{\"alpha\":\"a.safetensors\"}}",
    )
    is Ok(index) else {
    fail("expected a valid index")
  }
  assert_eq(index.total_size(), 8UL)
  let mut deep = b"{\"metadata\":{\"total_size\":8,\"origin\":"
  for _ in 0..<40 {
    deep = deep + b"["
  }
  for _ in 0..<40 {
    deep = deep + b"]"
  }
  assert_true(
    parse_result(deep + b"},\"weight_map\":{}}")
    is Err(@index.Limit(resource="metadata depth", ..)),
  )
}

///|
test "D-03 enforces index size and read budgets before reading" {
  let base = @index.IndexLimits::default()
  assert_true(
    parse_result(
      b"{\"metadata\":{\"total_size\":0},\"weight_map\":{\"x\":\"a\", }}",
      limits={ ..base, max_entries: 1UL, },
    )
    is Err(@index.Json(..)),
  )
  assert_true(
    parse_result(index_with_shard("../bad"), limits={
      ..base,
      max_entries: 0UL,
    })
    is Err(@index.Limit(resource="index entries", actual=1UL, maximum=0UL)),
  )
  let size = index_valid().length().to_uint64()
  let source = @testsupport.RecordingSource::new(
    @source.BytesSource::new(index_valid()),
  )
  guard parse_source_result(source, limits={
      ..base,
      max_index_bytes: size - 1UL,
    })
    is Err(
      @index.Limit(
        resource="index bytes",
        actual=found_actual,
        maximum=found_maximum,
      ),
    ) else {
    fail("expected an index size limit")
  }
  assert_eq((found_actual, found_maximum), (size, size - 1UL))
  guard parse_source_result(source, budget={
      max_range_bytes: size - 1UL,
      max_total_bytes: size,
    })
    is Err(@index.Limit(resource="range bytes", actual=range_actual, ..)) else {
    fail("expected a range budget limit")
  }
  assert_eq(range_actual, size)
  guard parse_source_result(source, budget={
      max_range_bytes: size,
      max_total_bytes: size - 1UL,
    })
    is Err(@index.Limit(resource="total bytes", actual=total_actual, ..)) else {
    fail("expected a total budget limit")
  }
  assert_eq(total_actual, size)
  assert_eq(source.reads(), [])
  assert_true(
    parse_source_result(source, limits={
      ..base,
      max_index_bytes: 0xffff_ffff_ffff_ffffUL,
    })
    is Ok(_),
  )
  assert_eq(source.reads().length(), 1)
  let oversized = @testsupport.RecordingSource::new(SizedSource::{
    size: 0xffff_ffff_ffff_ffffUL,
    bytes: index_valid(),
  })
  guard parse_source_result(oversized, limits={
      ..base,
      max_index_bytes: 0xffff_ffff_ffff_ffffUL,
    })
    is Err(
      @index.Limit(
        resource="index bytes",
        actual=oversized_actual,
        maximum=oversized_maximum,
      ),
    ) else {
    fail("expected the index ceiling")
  }
  assert_eq(
    (oversized_actual, oversized_maximum),
    (0xffff_ffff_ffff_ffffUL, 100_000_000UL),
  )
  assert_eq(oversized.reads(), [])
}

///|
test "D-03 enforces the entry limit while parsing" {
  let base = @index.IndexLimits::default()
  let source = @testsupport.RecordingSource::new(
    @source.BytesSource::new(index_valid()),
  )
  guard parse_source_result(source, limits={ ..base, max_entries: 3UL, })
    is Err(
      @index.Limit(
        resource="index entries",
        actual=entries_actual,
        maximum=entries_maximum,
      ),
    ) else {
    fail("expected an entry limit")
  }
  assert_eq((entries_actual, entries_maximum), (4UL, 3UL))
  assert_eq(source.reads().length(), 1)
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
