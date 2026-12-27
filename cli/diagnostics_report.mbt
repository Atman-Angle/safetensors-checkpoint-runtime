///|
// inspect stops just before delivering the tensor that would overflow the sum.
// Recover its location from the validated index only, without reopening shards.
fn locate_overflow(
  error : Json,
  index : @index.ShardIndex,
  visited : Int32,
) -> Unit {
  let mut skip = visited
  for shard, names in @scanorder.group(index.iter_entries()) {
    if skip < names.length() {
      ignore(located(error, "tensor", @json.to_json(names[skip])))
      ignore(located(error, "shard", @json.to_json(shard)))
      return
    }
    skip -= names.length()
  }
}

///|
// Keep only charged JSON entries. The public ContractReport remains unlimited.
// The inventory order is independent of both scan and requirement order.
priv struct Diagnostics {
  required : Array[@contract.TensorRequirement]
  entries : Map[String, Array[Int32]]
  seen : FixedArray[Bool]
  budget : OutputBudget
  mut overflow : Bool
  dtype : Array[(Int32, Json)]
  shape : Array[(Int32, Json)]
  missing : Array[Json]
  extras : Array[Json]
}

///|
fn Diagnostics::new(
  required : Array[@contract.TensorRequirement],
  budget : OutputBudget,
) -> Diagnostics {
  let entries : Map[String, Array[Int32]] = Map([])
  for i, req in required {
    match entries.get(req.name) {
      Some(group) => group.push(i)
      None => entries[req.name] = [i]
    }
  }
  {
    required,
    entries,
    seen: FixedArray::make(required.length(), false),
    budget,
    overflow: false,
    dtype: [],
    shape: [],
    missing: [],
    extras: [],
  }
}

///|
fn Diagnostics::accept(self : Diagnostics, item : Json) -> Bool {
  if self.overflow || !self.budget.add(item) {
    self.overflow = true
    return false
  }
  true
}

///|
fn Diagnostics::observe(
  self : Diagnostics,
  spec : @format.TensorSpec,
  shard : String?,
) -> Unit {
  guard !self.overflow && self.entries.get(spec.name) is Some(entries) else {
    return
  }
  let actual = spec.shape()
  for entry in entries {
    self.seen[entry] = true
    let req = self.required[entry]
    if spec.dtype != req.dtype {
      let item = Json::object({
        "entry": @json.to_json(entry),
        "name": @json.to_json(spec.name),
        "shard": optional_json(shard),
        "expected": @json.to_json(req.dtype.code()),
        "actual": @json.to_json(spec.dtype.code()),
      })
      guard self.accept(item) else { return }
      self.dtype.push((entry, item))
    }
    let expected = req.shape()
    if actual != expected {
      let item = Json::object({
        "entry": @json.to_json(entry),
        "name": @json.to_json(spec.name),
        "shard": optional_json(shard),
        "expected": @json.to_json(expected),
        "actual": @json.to_json(actual),
      })
      guard self.accept(item) else { return }
      self.shape.push((entry, item))
    }
  }
}

///|
fn Diagnostics::finish(
  self : Diagnostics,
  inventory : Iter[(String, String?)],
  policy : @contract.ContractPolicy,
) -> Json raise CliError {
  if self.overflow {
    raise output_limit()
  }
  for entry, req in self.required {
    if !self.seen[entry] {
      let item = Json::object({
        "entry": @json.to_json(entry),
        "name": @json.to_json(req.name),
        "dtype": @json.to_json(req.dtype.code()),
        "shape": @json.to_json(req.shape()),
      })
      guard self.accept(item) else { raise output_limit() }
      self.missing.push(item)
    }
  }
  if policy != AllowExtra {
    for pair in inventory {
      let (name, shard) = pair
      if !self.entries.contains(name) {
        let item = Json::object({
          "name": @json.to_json(name),
          "shard": optional_json(shard),
        })
        guard self.accept(item) else { raise output_limit() }
        self.extras.push(item)
      }
    }
  }
  fn ordered(items : Array[(Int32, Json)]) -> Json {
    items.sort_by((a, b) => a.0.compare(b.0))
    Json::array(items.map(item => item.1))
  }
  Json::object({
    "missing": Json::array(self.missing),
    "dtype_mismatches": ordered(self.dtype),
    "shape_mismatches": ordered(self.shape),
    "extra_warnings": Json::array(
      if policy == WarnExtra {
        self.extras
      } else {
        []
      },
    ),
    "extra_errors": Json::array(
      if policy == RejectExtra {
        self.extras
      } else {
        []
      },
    ),
  })
}
