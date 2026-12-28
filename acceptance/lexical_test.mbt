///|
// A raw fragment is inserted without a JSON round trip. Each side has its
// own expected result, including UTF-16 positions in the enclosing document.
enum Slot {
  Key
  Unclosed
  Before
  After
  Number
  Duplicate
  Extension
  Unknown
  Filename
  NextEntry
  NextValue
  NextDimension
}

///|
fn envelopes(slot : Slot, raw : Bytes) -> (Bytes, Bytes) {
  let descriptor = b"{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}"
  let h = b"{\"x\":" + descriptor + b"}"
  let prefix = b"{\"metadata\":{\"total_size\":1},\"weight_map\":{"
  let i = prefix + b"\"x\":\"a\"}}"
  match slot {
    Key => (b"{" + raw + b":" + descriptor + b"}", prefix + raw + b":\"a\"}}")
    Unclosed => (b"{" + raw, prefix + raw)
    Before => (raw + h, raw + i)
    After => (h + raw, i + raw)
    Number =>
      (
        b"{\"x\":{\"dtype\":\"U8\",\"shape\":[" +
        raw +
        b"],\"data_offsets\":[0,0]}}",
        b"{\"metadata\":{\"total_size\":" +
        raw +
        b"},\"weight_map\":{\"x\":\"a\"}}",
      )
    NextValue =>
      (
        b"{\"x\":" + descriptor + b",\"y\":" + raw + b"}",
        prefix + b"\"x\":\"a\",\"y\":" + raw + b"}}",
      )
    Duplicate | NextEntry =>
      (
        b"{\"x\":" +
        descriptor +
        b"," +
        raw +
        b":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[1,1]}}",
        prefix + b"\"x\":\"a\"," + raw + b":\"a\"}}",
      )
    Extension =>
      (
        b"{\"x\":{\"extra\":" +
        raw +
        b",\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}",
        b"{\"metadata\":{\"extra\":" +
        raw +
        b",\"total_size\":1},\"weight_map\":{\"x\":\"a\"}}",
      )
    Unknown =>
      (
        b"{\"x\":{" +
        raw +
        b":0,\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}",
        b"{" +
        raw +
        b":0,\"metadata\":{\"total_size\":1},\"weight_map\":{\"x\":\"a\"}}",
      )
    Filename =>
      (b"{" + raw + b":" + descriptor + b"}", prefix + b"\"x\":" + raw + b"}}")
    NextDimension =>
      (
        b"{\"x\":{\"dtype\":\"U8\",\"shape\":[1," +
        raw +
        b"],\"data_offsets\":[0,1]}}",
        b"{\"metadata\":{\"total_size\":" +
        raw +
        b"},\"weight_map\":{\"x\":\"a\"}}",
      )
  }
}

///|
fn check_fragment(
  id : String,
  slot : Slot,
  raw : Bytes,
  header : Result[(String, UInt64), @format.FormatError],
  index : Result[(String, UInt64), @index.IndexError],
) -> Unit raise {
  let (h, i) = envelopes(slot, raw)
  let n = h.length().to_uint64()
  let prefix = Bytes::from_array(
    Array::makei(8, j => (n >> (8 * j)).to_byte())[:],
  )
  let payload = if slot is Number { b"" } else { b"\xaa" }
  let source = @testsupport.RecordingSource::new(
    @source.BytesSource::new(prefix + h + payload),
  )
  let limits = { ..@format.Limits::default(), max_rank: 1UL, max_tensors: 1UL, }
  let result = try @format.Header::open(source, limits~) catch {
    Json(position~, ..) => Err(@format.Json(position~, reason=""))
    e => Err(e)
  } noraise {
    value => {
      let tensors = value.list_tensors()
      assert_eq(tensors.length(), 1)
      let spec = tensors[0]
      assert_true(spec.dtype is U8)
      assert_eq(spec.shape(), [spec.element_count])
      assert_eq(
        (spec.data_offset, spec.byte_length),
        (0UL, payload.length().to_uint64()),
      )
      Ok((spec.name, spec.element_count))
    }
  }
  assert_eq(result, header)
  assert_eq(source.reads(), [
    { offset: 0UL, requested: 8UL, returned: 8UL, },
    { offset: 8UL, requested: n, returned: n, },
  ])
  let input = @testsupport.RecordingSource::new(@source.BytesSource::new(i))
  let index_limits = {
    ..@index.IndexLimits::default(),
    max_entries: if slot is Duplicate {
      2UL
    } else {
      1UL
    },
  }
  let parsed = try @index.parse_index(input, limits=index_limits) catch {
    Json(position~, ..) => Err(@index.Json(position~, reason=""))
    e => Err(e)
  } noraise {
    value => {
      let entries = value.iter_entries().collect()
      assert_eq(entries.length(), 1)
      assert_eq(entries[0].1, "a")
      Ok((entries[0].0, value.total_size()))
    }
  }
  assert_eq(parsed, index)
  let size = i.length().to_uint64()
  assert_eq(input.reads(), [{ offset: 0UL, requested: size, returned: size, }])
  let resolver : Resolver = { opened: [], first: source, second: source, }
  try
    @shard.ShardedCheckpoint::open(
      @source.BytesSource::new(i),
      resolver,
      index_limits~,
    )
  catch {
    Index(Json(position~, ..)) =>
      assert_true(index is Err(@index.Json(position=p, ..)) && p == position)
    Index(e) => assert_eq(Err(e), index)
    _ => fail(id)
  } noraise {
    _ => assert_true(index is Ok(_))
  }
  assert_eq(resolver.opened, [])
  println("Q3 \{id}")
}

///|
test "Q3-01..05 shared raw fragments, independent header and index outcomes" {
  for
    (id, key, name) in [
      ("internal", b" \t\n\"x\"\r ", "x"),
      ("quotes", b"\"a\\\"b\\\\c\"", "a\"b\\c"),
      ("unicode", b"\"\\u4e2d\"", "中"),
      ("pair", b"\"\\ud83d\\ude00\"", "😀"),
    ] {
    check_fragment(id, Key, key, Ok((name, 1UL)), Ok((name, 1UL)))
  }
  for
    (id, key) in [
      ("bad-escape", b"\"\\q\""),
      ("control", b"\"a\x01\""),
      ("lone-surrogate", b"\"\\ud800\""),
    ] {
    check_fragment(
      id,
      Key,
      key,
      Err(Json(position=1, reason="")),
      Err(Json(position=43, reason="")),
    )
  }
  check_fragment(
    "unterminated",
    Unclosed,
    b"\"abc",
    Err(Json(position=1, reason="")),
    Err(Json(position=43, reason="")),
  )
  check_fragment("utf8", Key, b"\"\xff\"", Err(Utf8), Err(Utf8))
  check_fragment(
    "decoded-duplicate",
    Duplicate,
    b"\"\\u0078\"",
    Err(DuplicateKey(position=53, key="x", tensor=None)),
    Err(DuplicateKey(position=51, key="x")),
  )
  let one = ("x", 1UL)
  let start = @format.InvalidHeader(
    tensor=None,
    field="header",
    reason="header must begin with '{'",
  )
  check_fragment("leading", Before, b" \r\n", Err(start), Ok(one))
  check_fragment("bom", Before, b"\xef\xbb\xbf", Err(start), Ok(one))
  check_fragment("spaces", After, b"  ", Ok(one), Ok(one))
  check_fragment(
    "newline",
    After,
    b"\n",
    Err(Json(position=53, reason="")),
    Ok(one),
  )
  check_fragment(
    "unsafe",
    Filename,
    b"\"../a\"",
    Ok(("../a", 1UL)),
    Err(UnsafeShardName(tensor="x", shard="../a", reason="path separator")),
  )
  let unknown = @format.InvalidHeader(
    tensor=Some("x"),
    field="extra",
    reason="unknown tensor field",
  )
  check_fragment(
    "unknown",
    Unknown,
    b"\"extra\"",
    Err(unknown),
    Err(InvalidIndex(field="extra", reason="unknown index field")),
  )
  for depth in [32, 33] {
    let raw = b"[".repeat(depth) + b"0" + b"]".repeat(depth)
    check_fragment(
      "depth-\{depth}",
      Extension,
      raw,
      Err(unknown),
      if depth == 32 {
        Ok(one)
      } else {
        Err(Limit(resource="metadata depth", actual=33UL, maximum=32UL))
      },
    )
  }
  check_fragment("zero", Number, b"0", Ok(("x", 0UL)), Ok(("x", 0UL)))
  for
    (id, num, offset) in [
      ("leading-zero", b"01", 0),
      ("dot", b"1.", 2),
      ("exp-sign", b"1e+", 3),
    ] {
    check_fragment(
      id,
      Number,
      num,
      Err(Json(position=28 + offset, reason="")),
      Err(Json(position=26 + offset, reason="")),
    )
  }
  let reason = "expected an unsigned JSON integer"
  for
    (id, num) in [
      ("negative", b"-1"),
      ("fraction", b"1.5"),
      ("exponent", b"1e2"),
    ] {
    check_fragment(
      id,
      Number,
      num,
      Err(InvalidHeader(tensor=Some("x"), field="shape", reason~)),
      Err(InvalidIndex(field="total_size", reason~)),
    )
  }
  check_fragment(
    "max",
    Number,
    b"18446744073709551615",
    Err(
      InvalidLayout(
        tensor=Some("x"),
        offset=Some(0UL),
        reason="offset length does not match dtype and shape",
      ),
    ),
    Ok(("x", 18446744073709551615UL)),
  )
  check_fragment(
    "overflow",
    Number,
    b"18446744073709551616",
    Err(
      InvalidLayout(
        tensor=Some("x"),
        offset=None,
        reason="shape dimension exceeds UInt64",
      ),
    ),
    Err(InvalidIndex(field="total_size", reason="value exceeds UInt64")),
  )
  check_fragment(
    "rank-over",
    NextDimension,
    b"1",
    Err(Limit(resource="rank", actual=2UL, maximum=1UL, tensor=Some("x"))),
    Ok(one),
  )
  check_fragment(
    "rank-before-number",
    NextDimension,
    b"01",
    Err(Limit(resource="rank", actual=2UL, maximum=1UL, tensor=Some("x"))),
    Err(Json(position=26, reason="")),
  )
  check_fragment(
    "entry-limit",
    NextEntry,
    b"\"y\"",
    Err(Limit(resource="tensors", actual=2UL, maximum=1UL, tensor=None)),
    Err(Limit(resource="index entries", actual=2UL, maximum=1UL)),
  )
  check_fragment(
    "entry-before-value",
    NextValue,
    b"null",
    Err(Limit(resource="tensors", actual=2UL, maximum=1UL, tensor=None)),
    Err(Limit(resource="index entries", actual=2UL, maximum=1UL)),
  )
  check_fragment(
    "entry-before-key",
    NextEntry,
    b"\"\\q\"",
    Err(Json(position=53, reason="")),
    Err(Limit(resource="index entries", actual=2UL, maximum=1UL)),
  )
}
