///|
let max_uint64 : UInt64 = 0xffff_ffff_ffff_ffffUL

///|
// The fixed length prefix every shard header starts with.
let prefix_bytes : UInt64 = 8UL

///|
// The smallest JSON header is an empty object, in addition to the prefix.
let min_header_bytes : UInt64 = prefix_bytes + 2UL

///|
/// Why a resolver could not open a shard.
#derive(Eq, @debug.Debug)
pub(all) suberror ResolveError {
  Missing(shard~ : String)
  Failed(shard~ : String, reason~ : String)
}

///|
/// Opens a validated shard name as an independent source. The name is always
/// a plain file name that passed the index name checks. Resolve all names and
/// repeated opens against the same checkpoint revision as the index.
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
/// Bounds the number and combined logical file size of cached shard sources.
/// A checkpoint can still read a shard that does not fit in the cache.
pub(all) struct ShardCacheLimits {
  max_shards : UInt64
  max_total_file_bytes : UInt64
}

///|
pub fn ShardCacheLimits::default() -> ShardCacheLimits {
  { max_shards: 32UL, max_total_file_bytes: 256UL * 1024UL * 1024UL, }
}

///|
/// A validated index bound to a resolver. Shard headers are opened on demand
/// and may be cached with the source snapshot used to validate them.
pub struct ShardedCheckpoint {
  index : @index.ShardIndex
  priv resolver : &ShardResolver
  priv limits : @format.Limits
  priv shards : Map[String, @runtime.Checkpoint]
  priv cache_limits : ShardCacheLimits
  priv mut cached_file_bytes : UInt64
}

///|
/// Reads and validates the index. Opens no shard.
pub fn ShardedCheckpoint::open(
  index_source : &@source.ByteSource,
  resolver : &ShardResolver,
  limits~ : @format.Limits = @format.Limits::default(),
  index_limits~ : @index.IndexLimits = @index.IndexLimits::default(),
  budget~ : @format.ReadBudget = @format.ReadBudget::default(),
  cache_limits~ : ShardCacheLimits = ShardCacheLimits::default(),
) -> ShardedCheckpoint raise ShardError {
  let index = @index.parse_index(index_source, limits=index_limits, budget~) catch {
    error => raise Index(error)
  }
  {
    index,
    resolver,
    limits,
    shards: Map([]),
    cache_limits,
    cached_file_bytes: 0UL,
  }
}

///|
fn ShardedCheckpoint::open_shard(
  self : ShardedCheckpoint,
  tensor : String,
  shard : String,
  budget : @format.ReadBudget,
) -> @runtime.Checkpoint raise ShardError {
  // Reject budgets that cannot fit even the smallest header before resolving.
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
  if budget.max_total_bytes < min_header_bytes {
    raise ShardFormat(
      shard~,
      tensor~,
      error=@format.Limit(
        resource="total bytes",
        actual=min_header_bytes,
        maximum=budget.max_total_bytes,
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
  @runtime.Checkpoint::open(source, limits=self.limits, budget~) catch {
    error => raise ShardFormat(shard~, tensor~, error~)
  }
}

///|
/// Returns the shard and the header bytes read for this call.
fn ShardedCheckpoint::shard_checkpoint(
  self : ShardedCheckpoint,
  tensor : String,
  shard : String,
  budget : @format.ReadBudget,
) -> (@runtime.Checkpoint, UInt64) raise ShardError {
  if self.shards.get(shard) is Some(checkpoint) {
    return (checkpoint, 0UL)
  }
  let checkpoint = self.open_shard(tensor, shard, budget)
  let layout = checkpoint.header.layout
  // A source can own the entire file, even when only its header was read.
  if !self.shards.contains(shard) &&
    self.shards.length().to_uint64() < self.cache_limits.max_shards &&
    layout.file_size <=
    self.cache_limits.max_total_file_bytes - self.cached_file_bytes {
    self.shards[shard] = checkpoint
    self.cached_file_bytes += layout.file_size
  }
  (checkpoint, layout.data_offset)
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
  let (checkpoint, _) = self.shard_checkpoint(name, shard, budget)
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
  let (checkpoint, consumed) = self.shard_checkpoint(name, shard, budget)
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
/// bytes of all mapped tensors. Uncached sources are used one shard at a time.
/// Opt in to larger declarations for exporters that count backing storage.
/// The report always contains the actual payload byte count.
pub fn ShardedCheckpoint::check_consistency(
  self : ShardedCheckpoint,
  budget~ : @format.ReadBudget = @format.ReadBudget::default(),
  allow_larger_declared_total~ : Bool = false,
) -> ConsistencyReport raise ShardError {
  self.visit_consistent_tensors(budget, allow_larger_declared_total, (_, _) => {
    ()
  })
}

///|
/// Compares metadata while checking the index and every referenced shard header
/// under one budget. A validation failure discards any comparison diagnostics.
/// No tensor payload is read.
pub fn ShardedCheckpoint::check_contract(
  self : ShardedCheckpoint,
  contract : @contract.Contract,
  policy~ : @contract.ContractPolicy = AllowExtra,
  budget~ : @format.ReadBudget = @format.ReadBudget::default(),
  allow_larger_declared_total~ : Bool = false,
) -> @contract.ContractReport[ShardError] {
  @contract.check_contract_stream(
    contract,
    observe => {
      let mut location : @contract.ValidationLocation? = None
      try
        self.visit_consistent_tensors(
          budget,
          allow_larger_declared_total,
          (spec, shard) => observe(spec, Some(shard)),
          on_total_overflow=(tensor, shard) => {
            location = Some({ tensor, shard, })
          },
        )
      catch {
        error => Err((error, location))
      } noraise {
        _ => Ok(())
      }
    },
    self.index.iter_entries().map(entry => (entry.0, Some(entry.1))),
    policy~,
  )
}

///|
fn ShardedCheckpoint::visit_consistent_tensors(
  self : ShardedCheckpoint,
  budget : @format.ReadBudget,
  allow_larger_declared_total : Bool,
  visit : (@format.TensorSpec, String) -> Unit,
  on_total_overflow~ : (String, String) -> Unit = (_, _) => (),
) -> ConsistencyReport raise ShardError {
  let by_shard : Map[String, Array[String]] = Map([])
  for entry in self.index.iter_entries() {
    let (tensor, shard) = entry
    match by_shard.get(shard) {
      Some(names) => names.push(tensor)
      None => by_shard[shard] = [tensor]
    }
  }
  let mut consumed = 0UL
  let mut total = 0UL
  for shard, names in by_shard {
    let checkpoint = match self.shards.get(shard) {
      Some(checkpoint) => checkpoint
      None => {
        let checkpoint = self.open_shard(names[0], shard, {
          max_range_bytes: budget.max_range_bytes,
          max_total_bytes: budget.max_total_bytes - consumed,
        })
        consumed += checkpoint.header.layout.data_offset
        checkpoint
      }
    }
    for tensor in names {
      guard checkpoint.header.tensor(tensor) is Some(spec) else {
        raise Index(@index.MissingFromShard(tensor~, shard~))
      }
      if spec.byte_length > max_uint64 - total {
        on_total_overflow(tensor, shard)
        raise Index(
          @index.InvalidIndex(
            field="total_size",
            reason="sum of mapped payload bytes exceeds UInt64",
          ),
        )
      }
      total += spec.byte_length
      visit(spec, shard)
    }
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
  let declared = self.index.total_size()
  if declared < total || (declared > total && !allow_larger_declared_total) {
    raise Index(@index.TotalSizeMismatch(declared~, actual=total))
  }
  {
    shards: by_shard.length().to_uint64(),
    tensors: self.index.tensor_count(),
    total_size: total,
  }
}

///|
/// Visits metadata in shard-scan order and validates the complete index.
/// A later shard or total-size error can invalidate entries already visited.
/// Consumers should publish their results only after successful completion.
pub fn ShardedCheckpoint::inspect(
  self : ShardedCheckpoint,
  visit : (@format.TensorSpec, String) -> Unit,
  budget~ : @format.ReadBudget = @format.ReadBudget::default(),
  allow_larger_declared_total~ : Bool = false,
) -> ConsistencyReport raise ShardError {
  self.visit_consistent_tensors(budget, allow_larger_declared_total, visit)
}
