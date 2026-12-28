///|
/// Keep the scan order and the failing position in sync, even for interleaved shards.
pub fn group(entries : Iter[(String, String)]) -> Map[String, Array[String]] {
  let by_shard : Map[String, Array[String]] = Map([])
  for entry in entries {
    let (tensor, shard) = entry
    match by_shard.get(shard) {
      Some(names) => names.push(tensor)
      None => by_shard[shard] = [tensor]
    }
  }
  by_shard
}
