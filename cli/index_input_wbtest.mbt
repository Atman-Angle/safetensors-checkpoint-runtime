///|
priv struct IndexTailFailure {
  error : @source.ReadError
}

///|
impl @source.ByteSource for IndexTailFailure with fn size(_) {
  Ok(16UL)
}

///|
impl @source.ByteSource for IndexTailFailure with fn read_range(self, offset, _) {
  if offset == 0UL {
    Ok(b"{       ")
  } else {
    Err(self.error)
  }
}

///|
impl @source.ByteSource for IndexTailFailure with fn read_range_into(
  self,
  _,
  _,
  _,
) {
  Err(self.error)
}

///|
test "an index tail I/O failure still accounts for the transferred prefix" {
  let meter = @meter.Meter::new()
  let input = IndexInput::{
    file: IndexTailFailure::{
      error: @source.Io(offset=8UL, requested=8UL, size=16UL, reason="failed"),
    },
    binary: false,
    tail_io: None,
  }
  let source = meter.watch(input, index=true)
  assert_true(
    source.read_range(0UL, 16UL)
    is Err(ShortRead(offset=0UL, requested=16UL, returned=8UL)),
  )
  guard input.tail_io is Some(cause) else { fail("missing tail error") }
  assert_eq(
    read_error(cause),
    Json::object({
      "offset": @json.to_json(8UL),
      "requested": @json.to_json(8UL),
      "size": @json.to_json(16UL),
      "category": @json.to_json("Io"),
      "code": @json.to_json("read_failed"),
      "message": @json.to_json("failed"),
    }),
  )
  assert_eq(
    meter.json(),
    Json::object({
      "range_reads": @json.to_json(1UL),
      "requested_bytes": @json.to_json(16UL),
      "returned_bytes": @json.to_json(8UL),
      "payload_bytes": @json.to_json(0UL),
    }),
  )
}
