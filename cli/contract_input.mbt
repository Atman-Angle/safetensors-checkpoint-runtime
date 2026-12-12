///|
let contract_byte_limit : UInt64 = 4UL * 1024UL * 1024UL

///|
fn contract_input_error(
  path : String,
  field : String,
  message : String,
) -> CliError {
  Failure(
    issue("Contract", "invalid_contract", message, fields={
      "file": @json.to_json(path),
      "field": @json.to_json(field),
    }),
  )
}

///|
fn load_contract(path : String) -> @contract.Contract raise CliError {
  let source = @native.FileSource::open(path) catch {
    error => raise Failure(file_error(path, error))
  }
  let reader : &@source.ByteSource = source
  let bytes = match reader.size() {
    Err(error) =>
      raise Failure(located(read_error(error), "file", @json.to_json(path)))
    Ok(length) => {
      if length > contract_byte_limit {
        raise Failure(
          located(
            limit_error("contract bytes", length, contract_byte_limit),
            "file",
            @json.to_json(path),
          ),
        )
      }
      let prefix_length = length.min(8UL)
      let prefix = read_contract_range(reader, path, 0UL, prefix_length)
      for byte in prefix {
        if byte == b'\x00' {
          raise contract_input_error(
            path, "contract", "expected a UTF-8 JSON contract",
          )
        }
      }
      if length == prefix_length {
        prefix
      } else {
        prefix +
        read_contract_range(reader, path, prefix_length, length - prefix_length)
      }
    }
  }
  let text = @utf8.decode(bytes[:], ignore_bom=true) catch {
    _ =>
      raise contract_input_error(path, "contract", "expected a UTF-8 contract")
  }
  let doc = @json.parse(
    text[:],
    reject_duplicate_keys=true,
    preserve_number_repr=true,
  ) catch {
    _ =>
      raise contract_input_error(
        path, "contract", "invalid JSON or duplicate keys",
      )
  }
  guard doc is Object(root) &&
    root.length() == 1 &&
    root.get("required") is Some(Array(entries)) else {
    raise contract_input_error(
      path, "required", "expected an object with a required array",
    )
  }
  let required = []
  for index, entry in entries {
    let field = "required[\{index}]"
    guard entry is Object(fields) && fields.length() == 3 else {
      raise contract_input_error(path, field, "expected name, dtype and shape")
    }
    guard fields.get("name") is Some(String(name)) else {
      raise contract_input_error(path, field + ".name", "expected a string")
    }
    guard fields.get("dtype") is Some(String(dtype)) && !dtype.is_empty() else {
      raise contract_input_error(
        path,
        field + ".dtype",
        "expected a nonempty dtype code",
      )
    }
    guard fields.get("shape") is Some(Array(dimensions)) else {
      raise contract_input_error(path, field + ".shape", "expected an array")
    }
    if dimensions.length() > @format.Limits::default().max_rank.to_int() {
      raise contract_input_error(
        path,
        field + ".shape",
        "contract rank exceeds 64",
      )
    }
    let shape = []
    for dimension, value in dimensions {
      let location = field + ".shape[\{dimension}]"
      let digits = match value {
        String(digits) | Number(_, repr=Some(digits)) => digits
        _ =>
          raise contract_input_error(
            path, location, "expected a UInt64 dimension",
          )
      }
      guard decimal_digits(digits) else {
        raise contract_input_error(
          path, location, "expected an unsigned decimal integer",
        )
      }
      let size = @string.parse_uint64(digits[:], radix=10) catch {
        _ =>
          raise contract_input_error(path, location, "dimension exceeds UInt64")
      }
      shape.push(size)
    }
    required.push(
      @contract.TensorRequirement::new(
        name,
        @format.DType::from_code(dtype),
        shape,
      ),
    )
  }
  @contract.Contract::new(required)
}

///|
fn read_contract_range(
  reader : &@source.ByteSource,
  path : String,
  offset : UInt64,
  length : UInt64,
) -> Bytes raise CliError {
  match reader.read_range(offset, length) {
    Ok(bytes) => bytes
    Err(error) =>
      raise Failure(located(read_error(error), "file", @json.to_json(path)))
  }
}

///|
fn[E] report_json(report : @contract.ContractReport[E]) -> Json raise CliError {
  let budget : OutputBudget = { remaining: output_maximum, }
  let missing = [
    for item in report.missing => {
      budget.require(
        Json::object({
          "entry": @json.to_json(item.entry),
          "name": @json.to_json(item.requirement.name),
          "dtype": @json.to_json(item.requirement.dtype.code()),
          "shape": @json.to_json(item.requirement.shape()),
        }),
      )
    }
  ]
  let dtype = [
    for item in report.dtype_mismatches => {
      budget.require(
        Json::object({
          "entry": @json.to_json(item.entry),
          "name": @json.to_json(item.name),
          "shard": optional_json(item.shard),
          "expected": @json.to_json(item.expected.code()),
          "actual": @json.to_json(item.actual.code()),
        }),
      )
    }
  ]
  let shape = [
    for item in report.shape_mismatches => {
      budget.require(
        Json::object({
          "entry": @json.to_json(item.entry),
          "name": @json.to_json(item.name),
          "shard": optional_json(item.shard),
          "expected": @json.to_json(item.expected),
          "actual": @json.to_json(item.actual),
        }),
      )
    }
  ]
  fn extra(item : @contract.ExtraTensor) -> Json raise CliError {
    budget.require(
      Json::object({
        "name": @json.to_json(item.name),
        "shard": optional_json(item.shard),
      }),
    )
  }
  Json::object({
    "missing": Json::array(missing),
    "dtype_mismatches": Json::array(dtype),
    "shape_mismatches": Json::array(shape),
    "extra_warnings": Json::array(
      [
        for item in report.extra_warnings => extra(item)
      ],
    ),
    "extra_errors": Json::array(
      [
        for item in report.extra_errors => extra(item)
      ],
    ),
  })
}
