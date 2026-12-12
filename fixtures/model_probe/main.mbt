///|
#borrow(data)
extern "C" fn stream_bytes(data : Bytes, length : Int32) -> Int32 = "probe_stream"

///|
// One process per operation so a named read cannot inherit warm shard headers.
fn run() -> Unit raise {
  let args = @env.args()
  guard args.length() == 2 || args.length() == 3 else {
    fail("expected INDEX [TENSOR]")
  }
  if args.length() == 3 && args[1] == "--snapshot" {
    return snapshot(args[2])
  }
  let profile = args.length() == 3 && args[1] == "--profile"
  let stream = args.length() == 3 && args[1] == "--stream"
  let path = if profile || stream { args[2] } else { args[1] }
  let before = handles()
  let meter = @meter.Meter::new()
  let checkpoint = @shard.ShardedCheckpoint::open(
    meter.watch(@native.FileSource::open(path), index=true),
    @meter.LocalResolver::{ index_path: path, meter, },
    cache_limits={ max_shards: 5UL, max_total_file_bytes: 300_000_000UL, },
  )
  let report : Map[String, Json] = Map([])
  if args.length() == 3 && !profile && !stream {
    let name = args[2]
    let spec = checkpoint.tensor(name)
    guard spec.element_count <= 4096UL else {
      fail("probe limited to 4096 values")
    }
    let raw = checkpoint.read_raw(name)
    let values = FixedArray::make(spec.element_count.to_int(), (0.0 : Float))
    guard @decode.decode_into(spec.dtype, raw[:], values) is Ok(n) &&
      n == values.length() else {
      fail("incomplete decode")
    }
    report["name"] = @json.to_json(spec.name)
    report["dtype"] = @json.to_json(spec.dtype.code())
    report["shape"] = @json.to_json(spec.shape())
    report["raw"] = @json.to_json([ for b in raw => b.to_int() ])
    report["words"] = @json.to_json(
      [
        for v in values => v.reinterpret_as_uint()
      ],
    )
  } else {
    let mut total = 0UL
    let mut high = before
    for entry in checkpoint.index.iter_entries() {
      let raw = checkpoint.read_raw(entry.0)
      if stream && stream_bytes(raw, raw.length()) != 1 {
        fail("could not write tensor frame")
      }
      total += raw.length().to_uint64()
      if profile {
        high = high.max(handles())
      }
    }
    if profile {
      report["baseline_handles"] = @json.to_json(before)
      report["sampled_handles"] = @json.to_json(high)
      report["peak_bytes"] = @json.to_json(peak_bytes())
    }
    report["full_bytes"] = @json.to_json(total)
  }
  report["read_trace"] = meter.trace()
  report["read_stats"] = meter.json()
  println(Json::object(report).stringify())
}

///|
fn main {
  run() catch {
    err => {
      eprintln(@debug.to_string(err))
      @env.exit(1)
    }
  }
}
