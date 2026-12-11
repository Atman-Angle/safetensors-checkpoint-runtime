///|
/// Read errors retain the tensor name and the operation's payload statistics.
#derive(@debug.Debug)
pub(all) suberror CheckpointError {
  TensorNotFound(String)
  Limit(
    resource~ : String,
    actual~ : UInt64,
    maximum~ : UInt64,
    tensor~ : String,
    stats~ : @source.ReadStats,
  )
  Source(
    tensor~ : String,
    error~ : @source.ReadError,
    stats~ : @source.ReadStats,
  )
  Consumer(tensor~ : String, error~ : Error, stats~ : @source.ReadStats)
}

///|
/// One validated header bound to the source snapshot used to open it.
pub struct Checkpoint {
  header : @format.Header
  priv source : &@source.ByteSource
}

///|
/// Reads only the fixed prefix and JSON header under the supplied open budget.
pub fn Checkpoint::open(
  source : &@source.ByteSource,
  limits~ : @format.Limits = @format.Limits::default(),
  budget~ : @format.ReadBudget = @format.ReadBudget::default(),
) -> Checkpoint raise @format.FormatError {
  { header: @format.Header::open(source, limits~, budget~), source, }
}

///|
pub fn Checkpoint::tensor(
  self : Checkpoint,
  name : String,
) -> @format.TensorSpec raise CheckpointError {
  guard self.header.tensor(name) is Some(tensor) else {
    raise TensorNotFound(name)
  }
  tensor
}

///|
pub fn Checkpoint::list_tensors(self : Checkpoint) -> Array[@format.TensorSpec] {
  self.header.list_tensors()
}

///|
/// Checks the metadata already validated by open, with no source reads.
pub fn Checkpoint::check_contract(
  self : Checkpoint,
  contract : @contract.Contract,
  policy~ : @contract.ContractPolicy = AllowExtra,
) -> @contract.ContractReport[Unit] {
  @contract.check_contract(
    contract,
    name => self.header.tensor(name).map(spec => (spec, None)),
    self.header.iter_tensors().map(spec => (spec.name, None)),
    policy~,
  )
}

///|
let no_reads : @source.ReadStats = {
  range_reads: 0UL,
  requested_bytes: 0UL,
  returned_bytes: 0UL,
}

///|
// Successful reads are exact. Only the last attempted transfer can be partial.
fn record_read(
  stats : @source.ReadStats,
  requested : UInt64,
  returned : UInt64,
) -> @source.ReadStats {
  {
    range_reads: stats.range_reads + (if requested == 0UL { 0UL } else { 1UL }),
    requested_bytes: stats.requested_bytes + requested,
    returned_bytes: stats.returned_bytes + returned,
  }
}

///|
fn Checkpoint::read_payload(
  self : Checkpoint,
  spec : @format.TensorSpec,
  budget : @format.ReadBudget,
  stats : @source.ReadStats,
) -> (Bytes, @source.ReadStats) raise CheckpointError {
  let tensor = spec.name
  let requested = spec.byte_length
  if requested > budget.max_range_bytes {
    raise Limit(
      resource="range bytes",
      actual=requested,
      maximum=budget.max_range_bytes,
      tensor~,
      stats~,
    )
  }
  // The validated payload ranges are disjoint and each is visited at most once.
  let total = stats.requested_bytes + requested
  if total > budget.max_total_bytes {
    raise Limit(
      resource="total bytes",
      actual=total,
      maximum=budget.max_total_bytes,
      tensor~,
      stats~,
    )
  }
  // Offsets can be 64-bit, but one owned Bytes value has a signed 32-bit length.
  let max_bytes = 0x7fff_ffffUL
  if requested > max_bytes {
    raise Limit(
      resource="materialized tensor bytes",
      actual=requested,
      maximum=max_bytes,
      tensor~,
      stats~,
    )
  }
  // Header validation establishes data_offset + start + length <= file_size.
  let offset = self.header.layout.data_offset + spec.data_offset
  // A zero-length request still checks the source snapshot.
  match self.source.read_range(offset, requested) {
    Ok(bytes) => {
      let returned = bytes.length().to_uint64()
      let stats = record_read(stats, requested, returned)
      if returned != requested {
        raise Source(
          tensor~,
          error=@source.ShortRead(offset~, requested~, returned~),
          stats~,
        )
      }
      (bytes, stats)
    }
    Err(error) => {
      let returned = match error {
        ShortRead(returned~, ..) | SourceChanged(returned~, ..) => returned
        _ => 0UL
      }
      raise Source(
        tensor~,
        error~,
        stats=record_read(stats, requested, returned),
      )
    }
  }
}

///|
/// Reads exactly the named tensor's bytes. The budget covers this payload only.
pub fn Checkpoint::read_raw(
  self : Checkpoint,
  name : String,
  budget~ : @format.ReadBudget = @format.ReadBudget::default(),
) -> Bytes raise CheckpointError {
  let (bytes, _) = self.read_payload(self.tensor(name), budget, no_reads)
  bytes
}

///|
/// Reads and delivers one tensor at a time in header order, including empty
/// tensors. A failed read or callback ends the traversal. Statistics include
/// all payload reads attempted by this call and exclude work done during open.
pub fn Checkpoint::read_all(
  self : Checkpoint,
  consumer : (@format.TensorSpec, Bytes) -> Unit raise,
  budget~ : @format.ReadBudget = @format.ReadBudget::default(),
) -> @source.ReadStats raise CheckpointError {
  let mut stats = no_reads
  for spec in self.header.iter_tensors() {
    let (bytes, updated) = self.read_payload(spec, budget, stats)
    stats = updated
    consumer(spec, bytes) catch {
      error => raise Consumer(tensor=spec.name, error~, stats~)
    }
  }
  stats
}
