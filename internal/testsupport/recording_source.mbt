///|
/// One forwarded, nonempty request, including failed transfers.
#derive(Eq, @debug.Debug)
pub(all) struct RangeRead {
  offset : UInt64
  requested : UInt64
  returned : UInt64
}

///|
/// Records logical range-read attempts in order. Calls to size, empty ranges,
/// and destination capacity failures contribute no entries.
struct RecordingSource {
  inner : &@source.ByteSource
  reads : Array[RangeRead]
}

///|
pub fn RecordingSource::new(inner : &@source.ByteSource) -> RecordingSource {
  { inner, reads: [], }
}

///|
/// Returns a snapshot of the log, in request order.
pub fn RecordingSource::reads(self : RecordingSource) -> Array[RangeRead] {
  self.reads.copy()
}

///|
/// Totals saturate at UInt64's maximum. Individual entries retain exact counts.
pub fn RecordingSource::stats(self : RecordingSource) -> @source.ReadStats {
  let mut requested_bytes = 0UL
  let mut returned_bytes = 0UL
  for read in self.reads {
    requested_bytes = saturating_add(requested_bytes, read.requested)
    returned_bytes = saturating_add(returned_bytes, read.returned)
  }
  {
    range_reads: self.reads.length().to_uint64(),
    requested_bytes,
    returned_bytes,
  }
}

///|
fn saturating_add(total : UInt64, count : UInt64) -> UInt64 {
  let max = 0xffff_ffff_ffff_ffffUL
  total + count.min(max - total)
}

///|
fn RecordingSource::record(
  self : RecordingSource,
  offset : UInt64,
  requested : UInt64,
  returned : UInt64,
) -> Unit {
  if requested != 0 {
    self.reads.push({ offset, requested, returned, })
  }
}

///|
fn bytes_on_error(error : @source.ReadError) -> UInt64 {
  match error {
    ShortRead(returned~, ..) | SourceChanged(returned~, ..) => returned
    _ => 0UL
  }
}

///|
pub impl @source.ByteSource for RecordingSource with fn size(self) {
  self.inner.size()
}

///|
pub impl @source.ByteSource for RecordingSource with fn read_range(
  self,
  offset,
  length,
) {
  let result = self.inner.read_range(offset, length)
  let returned = match result {
    Ok(bytes) => bytes.length().to_uint64()
    Err(error) => bytes_on_error(error)
  }
  self.record(offset, length, returned)
  result
}

///|
pub impl @source.ByteSource for RecordingSource with fn read_range_into(
  self,
  offset,
  length,
  destination,
) {
  let capacity = destination.length().to_uint64()
  if length > capacity {
    return Err(Destination(offset~, required=length, capacity~))
  }
  let result = self.inner.read_range_into(offset, length, destination)
  let returned = match result {
    Ok(stats) => stats.returned_bytes
    Err(error) => bytes_on_error(error)
  }
  self.record(offset, length, returned)
  result
}
