///|
// One process per operation so a named read cannot inherit warm shard headers.
fn run() -> Unit raise {
  let args = @env.args()
  guard args.length() == 2 || args.length() == 3 else {
    fail("expected INDEX [TENSOR]")
  }
  let path = args[1]
  let meter = @meter.Meter::new()
  let checkpoint = @shard.ShardedCheckpoint::open(
    meter.watch(@native.FileSource::open(path), index=true),
    @meter.LocalResolver::{ index_path: path, meter, },
    cache_limits={ max_shards: 5UL, max_total_file_bytes: 300_000_000UL, },
  )
  let report : Map[String, Json] = Map([])
  if args.length() == 3 {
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
    for entry in checkpoint.index.iter_entries() {
      total += checkpoint.read_raw(entry.0).length().to_uint64()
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
