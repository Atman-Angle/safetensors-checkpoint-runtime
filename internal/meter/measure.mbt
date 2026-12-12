///|
struct Meter {
  mut reads : UInt64
  mut requested : UInt64
  mut returned : UInt64
  mut payload : UInt64
  mut unclassified : UInt64
  ranges : Array[Json]
}

///|
pub fn Meter::new() -> Meter {
  {
    reads: 0UL,
    requested: 0UL,
    returned: 0UL,
    payload: 0UL,
    unclassified: 0UL,
    ranges: [],
  }
}

///|
pub fn Meter::requested(self : Meter) -> UInt64 {
  self.requested
}

///|
pub fn Meter::json(self : Meter) -> Json {
  Json::object({
    "range_reads": @json.to_json(self.reads),
    "requested_bytes": @json.to_json(self.requested),
    "returned_bytes": @json.to_json(self.returned),
    "payload_bytes": @json.to_json(self.payload),
  })
}

///|
pub fn Meter::trace(self : Meter) -> Json {
  Json::object({
    "ranges": Json::array(self.ranges.copy()),
    "truncated": @json.to_json(self.reads != self.ranges.length().to_uint64()),
    "unclassified_bytes": @json.to_json(self.unclassified),
  })
}

///|
priv struct MeasuredSource {
  inner : &@source.ByteSource
  meter : Meter
  shard : String?
  index : Bool
  mut boundary : UInt64?
}

///|
pub fn Meter::watch(
  self : Meter,
  inner : &@source.ByteSource,
  index~ : Bool = false,
  shard? : String,
) -> &@source.ByteSource {
  MeasuredSource::{ inner, meter: self, shard, index, boundary: None, }
}

///|
// Decode the on-wire length independently of the parser and its read sizes.
// Never issue a probe read or retain the payload buffer.
fn MeasuredSource::prefix(
  self : MeasuredSource,
  byte : (Int32) -> Byte,
) -> Unit {
  let mut size = 0UL
  for i in 0..<8 {
    size = (size << 8) | byte(7 - i).to_uint64()
  }
  self.boundary = Some(8UL + size.min(0xffff_ffff_ffff_fff7UL))
}

///|
fn add_count(a : UInt64, b : UInt64) -> UInt64 {
  a + b.min(0xffff_ffff_ffff_ffffUL - a)
}

///|
// Count the suffix beginning at the data boundary without adding offset + n.
fn suffix(offset : UInt64, n : UInt64, start : UInt64) -> UInt64 {
  if offset >= start {
    n
  } else {
    n - n.min(start - offset)
  }
}

///|
fn MeasuredSource::record(
  self : MeasuredSource,
  offset : UInt64,
  length : UInt64,
  result : Result[UInt64, @source.ReadError],
) -> Unit {
  if length == 0UL || result is Err(Destination(..)) {
    return
  }
  let returned = match result {
    Ok(n)
    | Err(ShortRead(returned=n, ..))
    | Err(SourceChanged(returned=n, ..)) => n
    _ => 0UL
  }
  let m = self.meter
  m.reads += 1UL
  m.requested = add_count(m.requested, length)
  m.returned = add_count(m.returned, returned)
  if !self.index {
    match self.boundary {
      Some(start) =>
        m.payload = add_count(m.payload, suffix(offset, returned, start))
      None =>
        m.unclassified = add_count(
          m.unclassified,
          suffix(offset, returned, 8UL),
        )
    }
  }
  // Bound diagnostics independently of the number of shards. Keep counting.
  if m.ranges.length() < 512 && !(self.shard is Some(s) && s.length() > 512) {
    m.ranges.push(
      Json::object({
        "shard": match self.shard {
          Some(name) => @json.to_json(name)
          None => Json::null()
        },
        "offset": @json.to_json(offset),
        "requested": @json.to_json(length),
        "returned": @json.to_json(returned),
      }),
    )
  }
}

///|
impl @source.ByteSource for MeasuredSource with fn size(self) {
  self.inner.size()
}

///|
impl @source.ByteSource for MeasuredSource with fn read_range(
  self,
  offset,
  length,
) {
  let result = self.inner.read_range(offset, length)
  if !self.index && offset == 0UL && result is Ok(bytes) && bytes.length() >= 8 {
    self.prefix(i => bytes[i])
  }
  self.record(offset, length, result.map(bytes => bytes.length().to_uint64()))
  result
}

///|
impl @source.ByteSource for MeasuredSource with fn read_range_into(
  self,
  offset,
  length,
  destination,
) {
  let result = self.inner.read_range_into(offset, length, destination)
  if !self.index &&
    offset == 0UL &&
    result is Ok(stats) &&
    stats.returned_bytes >= 8UL {
    self.prefix(i => destination[i])
  }
  self.record(offset, length, result.map(stats => stats.returned_bytes))
  result
}
