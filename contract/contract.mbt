///|
/// The exact metadata required for one named tensor.
#derive(Eq, @debug.Debug)
pub struct TensorRequirement {
  name : String
  dtype : @format.DType
  priv dimensions : Array[UInt64]
}

///|
pub fn TensorRequirement::new(
  name : String,
  dtype : @format.DType,
  shape : Array[UInt64],
) -> TensorRequirement {
  { name, dtype, dimensions: shape.copy(), }
}

///|
/// Returns a copy of the required dimensions. An empty shape denotes a scalar.
pub fn TensorRequirement::shape(self : TensorRequirement) -> Array[UInt64] {
  self.dimensions.copy()
}

///|
/// Requirements are immutable and checked in declaration order.
pub struct Contract {
  priv required : Array[TensorRequirement]
  priv entries_by_name : Map[String, Array[Int32]]
}

///|
/// Repeated names are checked against each declared entry independently.
pub fn Contract::new(required : Array[TensorRequirement]) -> Contract {
  let entries_by_name : Map[String, Array[Int32]] = Map([])
  for entry, requirement in required {
    match entries_by_name.get(requirement.name) {
      Some(entries) => entries.push(entry)
      None => entries_by_name[requirement.name] = [entry]
    }
  }
  { required: required.copy(), entries_by_name, }
}

///|
pub fn Contract::requires(self : Contract, name : String) -> Bool {
  self.entries_by_name.contains(name)
}

///|
/// Policy for tensors that have no entry in the contract. The default is AllowExtra.
#derive(Eq, @debug.Debug)
pub(all) enum ContractPolicy {
  AllowExtra
  WarnExtra
  RejectExtra
}

///|
#derive(Eq, @debug.Debug)
pub struct MissingTensor {
  entry : Int32
  requirement : TensorRequirement
}

///|
/// A mismatch against the zero-based entry in the contract.
#derive(Eq, @debug.Debug)
pub struct TensorMismatch[Value] {
  entry : Int32
  name : String
  shard : String?
  expected : Value
  actual : Value
}

///|
#derive(Eq, @debug.Debug)
pub struct ExtraTensor {
  name : String
  shard : String?
}

///|
/// Identifies the triggering tensor when a validation error has no location.
#derive(Eq, @debug.Debug)
pub(all) struct ValidationLocation {
  tensor : String
  shard : String
}

///|
/// Metadata validation and contract diagnostics. All comparison diagnostics
/// are discarded when validation fails.
#derive(@debug.Debug)
pub struct ContractReport[ValidationError] {
  priv successful : Bool
  validation_error : ValidationError?
  validation_location : ValidationLocation?
  missing : Array[MissingTensor]
  dtype_mismatches : Array[TensorMismatch[@format.DType]]
  shape_mismatches : Array[TensorMismatch[Array[UInt64]]]
  extra_warnings : Array[ExtraTensor]
  extra_errors : Array[ExtraTensor]
}

///|
pub fn[ValidationError] ContractReport::incomplete(
  error : ValidationError,
  location~ : ValidationLocation? = None,
) -> ContractReport[ValidationError] {
  {
    successful: false,
    validation_error: Some(error),
    validation_location: location,
    missing: [],
    dtype_mismatches: [],
    shape_mismatches: [],
    extra_warnings: [],
    extra_errors: [],
  }
}

///|
/// Returns the outcome at the end of the check. Warnings do not affect it.
pub fn[ValidationError] ContractReport::is_success(
  self : ContractReport[ValidationError],
) -> Bool {
  self.successful
}

///|
/// Compares validated metadata. The lookup supplies the requested tensor and
/// its shard, if any. The inventory supplies names and optional shards in
/// checkpoint order and is only consumed when reporting extras.
pub fn check_contract(
  contract : Contract,
  lookup : (String) -> (@format.TensorSpec, String?)?,
  inventory : Iter[(String, String?)],
  policy~ : ContractPolicy = AllowExtra,
) -> ContractReport[Unit] {
  check_contract_stream(
    contract,
    observe => {
      for name, _ in contract.entries_by_name {
        if lookup(name) is Some((spec, shard)) {
          observe(spec, shard)
        }
      }
      Ok(())
    },
    inventory,
    policy~,
  )
}

///|
/// Compares descriptors as they arrive without retaining matching descriptors.
/// The scan synchronously emits checkpoint metadata and returns its validation
/// result. It invokes the observer only during the scan.
/// The inventory is consumed after a successful scan when reporting extras.
pub fn[ValidationError] check_contract_stream(
  contract : Contract,
  scan : ((@format.TensorSpec, String?) -> Unit) -> Result[
    Unit,
    (ValidationError, ValidationLocation?),
  ],
  inventory : Iter[(String, String?)],
  policy~ : ContractPolicy = AllowExtra,
) -> ContractReport[ValidationError] {
  let seen = FixedArray::make(contract.required.length(), false)
  let dtype_mismatches : Array[TensorMismatch[@format.DType]] = []
  let shape_mismatches : Array[TensorMismatch[Array[UInt64]]] = []
  let validation = scan((spec, shard) => {
    guard contract.entries_by_name.get(spec.name) is Some(entries) else {
      return
    }
    for entry in entries {
      if seen[entry] {
        continue
      }
      seen[entry] = true
      let requirement = contract.required[entry]
      if spec.dtype != requirement.dtype {
        dtype_mismatches.push({
          entry,
          name: spec.name,
          shard,
          expected: requirement.dtype,
          actual: spec.dtype,
        })
      }
      let actual = spec.shape()
      if actual != requirement.dimensions {
        shape_mismatches.push({
          entry,
          name: spec.name,
          shard,
          expected: requirement.shape(),
          actual,
        })
      }
    }
  })
  if validation is Err((error, location)) {
    return ContractReport::incomplete(error, location~)
  }
  let missing = []
  for entry, requirement in contract.required {
    if !seen[entry] {
      missing.push({ entry, requirement, })
    }
  }
  // Shard order can differ from the order of the requirements.
  dtype_mismatches.sort_by((a, b) => a.entry.compare(b.entry))
  shape_mismatches.sort_by((a, b) => a.entry.compare(b.entry))
  let extras = []
  if policy != AllowExtra {
    for item in inventory {
      let (name, shard) = item
      if !contract.requires(name) {
        extras.push({ name, shard, })
      }
    }
  }
  let extra_errors = if policy is RejectExtra { extras } else { [] }
  {
    successful: missing.is_empty() &&
    dtype_mismatches.is_empty() &&
    shape_mismatches.is_empty() &&
    extra_errors.is_empty(),
    validation_error: None,
    validation_location: None,
    missing,
    dtype_mismatches,
    shape_mismatches,
    extra_warnings: if policy is WarnExtra {
      extras
    } else {
      []
    },
    extra_errors,
  }
}
