///|
let max_uint64 : UInt64 = 0xffff_ffff_ffff_ffffUL

///|
// The fixed length prefix every shard header starts with.
let prefix_bytes : UInt64 = 8UL

///|
/// Why a resolver could not open a shard.
#derive(Eq, @debug.Debug)
pub(all) suberror ResolveError {
  Missing(shard~ : String)
  Failed(shard~ : String, reason~ : String)
}

///|
/// Opens a validated shard name as an independent source. The name is always
/// a plain file name that passed the index name checks.
pub(open) trait ShardResolver {
  fn open_shard(Self, String) -> Result[&@source.ByteSource, ResolveError]
}

///|
/// Errors from the sharded path. Mapping and consistency failures keep the
/// Index category so callers can tell them from payload failures.
#derive(@debug.Debug)
pub(all) suberror ShardError {
  Index(@index.IndexError)
  TensorNotFound(tensor~ : String)
  ShardFormat(shard~ : String, tensor~ : String, error~ : @format.FormatError)
  Payload(shard~ : String, tensor~ : String, error~ : @runtime.CheckpointError)
}

///|
/// What a complete consistency check confirmed.
#derive(Eq, @debug.Debug)
pub struct ConsistencyReport {
  shards : UInt64
  tensors : UInt64
  total_size : UInt64
}

///|
/// A validated index bound to a resolver. Shard headers are opened on demand
/// and cached as metadata only.
pub struct ShardedCheckpoint {
  index : @index.ShardIndex
  priv resolver : &ShardResolver
  priv limits : @format.Limits
  priv shards : Map[String, @runtime.Checkpoint]
}

///|
/// Reads and validates the index. Opens no shard.
pub fn ShardedCheckpoint::open(
  index_source : &@source.ByteSource,
  resolver : &ShardResolver,
  limits~ : @format.Limits = @format.Limits::default(),
  index_limits~ : @index.IndexLimits = @index.IndexLimits::default(),
  budget~ : @format.ReadBudget = @format.ReadBudget::default(),
) -> ShardedCheckpoint raise ShardError {
  let index = @index.parse_index(index_source, limits=index_limits, budget~) catch {
    error => raise Index(error)
  }
  { index, resolver, limits, shards: Map([]), }
}

///|
/// Returns the cached shard metadata, opening and validating the shard on
/// first use. The returned counter is the budget consumed by this operation.
fn ShardedCheckpoint::shard_checkpoint(
  self : ShardedCheckpoint,
  tensor : String,
  shard : String,
  budget : @format.ReadBudget,
  consumed : UInt64,
) -> (@runtime.Checkpoint, UInt64) raise ShardError {
  if self.shards.get(shard) is Some(checkpoint) {
    return (checkpoint, consumed)
  }
  // A shard header starts with the fixed prefix. Reject an exhausted budget
  // before asking the resolver to open a shard that cannot be read.
  let remaining_total = budget.max_total_bytes - consumed
  if budget.max_range_bytes < prefix_bytes {
    raise ShardFormat(
      shard~,
      tensor~,
      error=@format.Limit(
        resource="range bytes",
        actual=prefix_bytes,
        maximum=budget.max_range_bytes,
        tensor=None,
      ),
    )
  }
  if remaining_total < prefix_bytes {
    raise ShardFormat(
      shard~,
      tensor~,
      error=@format.Limit(
        resource="total bytes",
        actual=prefix_bytes,
        maximum=remaining_total,
        tensor=None,
      ),
    )
  }
  let source = match self.resolver.open_shard(shard) {
    Ok(source) => source
    Err(Missing(_)) => raise Index(@index.MissingShard(tensor~, shard~))
    Err(Failed(reason~, ..)) =>
      raise Index(@index.UnresolvedShard(tensor~, shard~, reason~))
  }
  let remaining : @format.ReadBudget = {
    max_range_bytes: budget.max_range_bytes,
    max_total_bytes: remaining_total,
  }
  let checkpoint = @runtime.Checkpoint::open(
    source,
    limits=self.limits,
    budget=remaining,
  ) catch {
    error => raise ShardFormat(shard~, tensor~, error~)
  }
  self.shards[shard] = checkpoint
  // Opening a checkpoint requests exactly its prefix and header.
  (checkpoint, consumed + checkpoint.header.layout.data_offset)
}

///|
/// Opens only the shard that holds the tensor and returns its specification.
pub fn ShardedCheckpoint::tensor(
  self : ShardedCheckpoint,
  name : String,
  budget~ : @format.ReadBudget = @format.ReadBudget::default(),
) -> @format.TensorSpec raise ShardError {
  guard self.index.shard_of(name) is Some(shard) else {
    raise TensorNotFound(tensor=name)
  }
  let (checkpoint, _) = self.shard_checkpoint(name, shard, budget, 0UL)
  guard checkpoint.header.tensor(name) is Some(spec) else {
    raise Index(@index.MissingFromShard(tensor=name, shard~))
  }
  spec
}

///|
/// Reads exactly the named tensor's bytes. The budget covers the shard header
/// opened by this call and the payload.
pub fn ShardedCheckpoint::read_raw(
  self : ShardedCheckpoint,
  name : String,
  budget~ : @format.ReadBudget = @format.ReadBudget::default(),
) -> Bytes raise ShardError {
  guard self.index.shard_of(name) is Some(shard) else {
    raise TensorNotFound(tensor=name)
  }
  let (checkpoint, consumed) = self.shard_checkpoint(name, shard, budget, 0UL)
  guard checkpoint.header.tensor(name) is Some(_) else {
    raise Index(@index.MissingFromShard(tensor=name, shard~))
  }
  let remaining : @format.ReadBudget = {
    max_range_bytes: budget.max_range_bytes,
    max_total_bytes: budget.max_total_bytes - consumed,
  }
  checkpoint.read_raw(name, budget=remaining) catch {
    error => raise Payload(shard~, tensor=name, error~)
  }
}

///|
/// Traverses every mapping, checks the index against the shard headers in
/// both directions, and compares the declared total_size with the payload
/// bytes of all mapped tensors. Opens every distinct shard.
pub fn ShardedCheckpoint::check_consistency(
  self : ShardedCheckpoint,
  budget~ : @format.ReadBudget = @format.ReadBudget::default(),
) -> ConsistencyReport raise ShardError {
  let mut consumed = 0UL
  let mut total = 0UL
  let mut tensors = 0UL
  for entry in self.index.iter_entries() {
    let (tensor, shard) = entry
    let (checkpoint, updated) = self.shard_checkpoint(
      tensor, shard, budget, consumed,
    )
    consumed = updated
    guard checkpoint.header.tensor(tensor) is Some(spec) else {
      raise Index(@index.MissingFromShard(tensor~, shard~))
    }
    if spec.byte_length > max_uint64 - total {
      raise Index(
        @index.InvalidIndex(
          field="total_size",
          reason="sum of mapped payload bytes exceeds UInt64",
        ),
      )
    }
    total += spec.byte_length
    tensors += 1UL
  }
  for shard, checkpoint in self.shards {
    for spec in checkpoint.header.iter_tensors() {
      match self.index.shard_of(spec.name) {
        None => raise Index(@index.MissingFromIndex(tensor=spec.name, shard~))
        Some(mapped) if mapped != shard =>
          raise Index(
            @index.ShardMismatch(tensor=spec.name, shard~, mapped_to=mapped),
          )
        Some(_) => ()
      }
    }
  }
  if total != self.index.total_size() {
    raise Index(
      @index.TotalSizeMismatch(declared=self.index.total_size(), actual=total),
    )
  }
  { shards: self.shards.length().to_uint64(), tensors, total_size: total, }
}
