///|
struct Meter {
  mut reads : UInt64
  mut requested : UInt64
  mut returned : UInt64
}

///|
fn Meter::record(
  self : Meter,
  length : UInt64,
  result : Result[UInt64, @source.ReadError],
) -> Unit {
  if length == 0UL {
    return
  }
  self.reads += 1UL
  self.requested += length
  self.returned += match result {
    Ok(returned)
    | Err(ShortRead(returned~, ..))
    | Err(SourceChanged(returned~, ..)) => returned
    _ => 0UL
  }
}

///|
fn Meter::json(self : Meter) -> Json {
  Json::object({
    "range_reads": @json.to_json(self.reads),
    "requested_bytes": @json.to_json(self.requested),
    "returned_bytes": @json.to_json(self.returned),
    "payload_bytes": @json.to_json(0UL),
  })
}

///|
struct MeasuredSource {
  inner : &@source.ByteSource
  meter : Meter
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
  self.meter.record(length, result.map(bytes => bytes.length().to_uint64()))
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
  if !(result is Err(Destination(..))) {
    self.meter.record(length, result.map(stats => stats.returned_bytes))
  }
  result
}

///|
struct LocalResolver {
  index_path : String
  meter : Meter
}

///|
#warnings("-result_error_return")
impl @shard.ShardResolver for LocalResolver with fn open_shard(self, name) {
  let path = @native.sibling_path(self.index_path, name)
  try @native.FileSource::open(path) catch {
    FileMissing => Err(@shard.Missing(shard=name))
    NotRegularFile =>
      Err(
        @shard.Failed(
          shard=name,
          reason="shard must be a regular file without a link",
        ),
      )
    FileIo => Err(@shard.Failed(shard=name, reason="could not open shard"))
  } noraise {
    source => Ok(MeasuredSource::{ inner: source, meter: self.meter, })
  }
}
