///|
extern "C" fn handles() -> Int32 = "probe_handles"

///|
extern "C" fn peak_bytes() -> UInt64 = "probe_peak_bytes"

///|
extern "C" fn wait_for_writer() -> Int32 = "probe_wait"

///|
fn read_sparse(path : String, meter : @meter.Meter) -> Unit raise {
  let checkpoint = @runtime.Checkpoint::open(
    meter.watch(@native.FileSource::open(path)),
  )
  guard checkpoint.read_raw("tail") == b"TAIL" else {
    fail("incorrect high offset")
  }
  let action = wait_for_writer()
  if action == 87 {
    // Windows denies the attempted write.
    guard checkpoint.read_raw("tail") == b"TAIL" else {
      fail("snapshot changed")
    }
  } else if action == 80 {
    // POSIX permits an append or overwrite. A stale snapshot must now fail.
    try checkpoint.read_raw("tail") catch {
      Source(error=SourceChanged(returned=0UL, ..), ..) => ()
      e => raise e
    } noraise {
      _ => fail("accepted changed file")
    }
  } else {
    fail("missing writer response")
  }
}

///|
fn snapshot(path : String) -> Unit raise {
  let meter = @meter.Meter::new()
  let before = handles()
  read_sparse(path, meter)
  let after = handles()
  let report : Json = {
    "before": @json.to_json(before),
    "after": @json.to_json(after),
    "trace": meter.trace(),
    "stats": meter.json(),
  }
  println(report.stringify())
}
