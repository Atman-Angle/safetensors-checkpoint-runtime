///|
fn tensor_json(spec : @format.TensorSpec, shard : String?) -> Json {
  Json::object({
    "name": @json.to_json(spec.name),
    "dtype": @json.to_json(spec.dtype.code()),
    "shape": @json.to_json(spec.shape()),
    "data_offset": @json.to_json(spec.data_offset),
    "byte_length": @json.to_json(spec.byte_length),
    "element_count": @json.to_json(spec.element_count),
    "shard": optional_json(shard),
  })
}

///|
fn inspect_or_check(
  args : Arguments,
  meter : @meter.Meter,
  response : Map[String, Json],
) -> Int32 raise CliError {
  let native = @native.FileSource::open(args.path) catch {
    error => raise Failure(file_error(args.path, error))
  }
  let contract = match args.contract_path {
    Some(path) => Some(load_contract(path))
    None => None
  }
  let output_budget : OutputBudget = { remaining: output_maximum, }
  if args.sharded {
    let input = IndexInput::{ file: native, binary: false, tail_io: None, }
    let resolver = @meter.LocalResolver::{ index_path: args.path, meter, }
    let checkpoint = @shard.ShardedCheckpoint::open(
      meter.watch(input, index=true),
      resolver,
      limits=args.limits,
      index_limits=args.index_limits,
      budget=args.budget,
    ) catch {
      error => {
        if input.tail_io is Some(cause) {
          raise Failure(read_error(cause))
        }
        if input.binary {
          raise Failure(
            index_error(
              @index.InvalidIndex(
                field="index",
                reason="expected a JSON index, found a binary prefix (try --kind single)",
              ),
            ),
          )
        }
        raise Failure(shard_error(error, args.path))
      }
    }
    let budget = {
      ..args.budget,
      max_total_bytes: args.budget.max_total_bytes - meter.requested(),
    }
    let allow_larger_declared_total = args.allow_larger_declared_total
    if contract is Some(contract) {
      let report = Diagnostics::new(contract, output_budget)
      let mut visited = 0
      ignore(
        checkpoint.inspect(
          (spec, shard) => {
            visited += 1
            report.observe(spec, Some(shard))
          },
          budget~,
          allow_larger_declared_total~,
        ) catch {
          error => {
            let diagnostic = shard_error(error, args.path)
            if error
              is @shard.Index(@index.InvalidIndex(field="total_size", ..)) {
              locate_overflow(diagnostic, checkpoint.index, visited)
            }
            raise Failure(diagnostic)
          }
        },
      )
      finish_contract(
        response,
        report,
        checkpoint.index.iter_entries().map(item => (item.0, Some(item.1))),
        args.policy,
      )
    } else {
      let tensors = []
      let mut overflowed = false
      let summary = checkpoint.inspect(
        (spec, shard) => {
          if !overflowed {
            let tensor = tensor_json(spec, Some(shard))
            if output_budget.add(tensor) {
              tensors.push(tensor)
            } else {
              overflowed = true
            }
          }
        },
        budget~,
        allow_larger_declared_total~,
      ) catch {
        error => raise Failure(shard_error(error, args.path))
      }
      if overflowed {
        raise output_limit()
      }
      response["tensors"] = Json::array(tensors)
      response["shard_count"] = @json.to_json(summary.shards)
      response["total_size"] = @json.to_json(summary.total_size)
      0
    }
  } else {
    let checkpoint = @runtime.Checkpoint::open(
      meter.watch(native),
      limits=args.limits,
      budget=args.budget,
    ) catch {
      error => raise Failure(format_error(error))
    }
    if contract is Some(contract) {
      let report = Diagnostics::new(contract, output_budget)
      for name, _ in report.entries {
        if checkpoint.header.tensor(name) is Some(spec) {
          report.observe(spec, None)
        }
        if report.overflow {
          break
        }
      }
      finish_contract(
        response,
        report,
        checkpoint.header.iter_tensors().map(spec => (spec.name, None)),
        args.policy,
      )
    } else {
      response["tensors"] = Json::array(
        [
          for spec in checkpoint.header.iter_tensors() => {
            output_budget.require(tensor_json(spec, None))
          }
        ],
      )
      response["shard_count"] = @json.to_json(0UL)
      let layout = checkpoint.header.layout
      response["total_size"] = @json.to_json(
        layout.file_size - layout.data_offset,
      )
      0
    }
  }
}

///|
fn finish_contract(
  response : Map[String, Json],
  report : Diagnostics,
  inventory : Iter[(String, String?)],
  policy : @contract.ContractPolicy,
) -> Int32 raise CliError {
  response["report"] = report.finish(inventory, policy)
  if report.missing.is_empty() &&
    report.dtype.is_empty() &&
    report.shape.is_empty() &&
    (policy != RejectExtra || report.extras.is_empty()) {
    0
  } else {
    response["error"] = issue(
      "Contract",
      "contract_mismatch",
      "checkpoint does not match the contract",
      fields={ "file": response["checkpoint"] },
    )
    1
  }
}

///|
fn one_line_json(value : Json) -> String {
  let output = StringBuilder()
  for character in value.stringify() {
    match character.to_int() {
      0x7f..<=0x9f
      | 0xd800..<=0xdfff
      | 0x061c
      | 0x200e..<=0x200f
      | 0x2028..<=0x202e
      | 0x2066..<=0x2069 => {
        let hex = character.to_int().to_string(radix=16)
        output.write_string("\\u" + "0".repeat(4 - hex.length()) + hex)
      }
      _ => output.write_char(character)
    }
  }
  output.to_string()
}

///|
fn print_text(
  response : Map[String, Json],
  status : Int32,
) -> Unit raise OutputError {
  if response["checkpoint"] is String(path) {
    let label = if status == 0 { "OK" } else { "Failed" }
    write_line("\{label} \{one_line_json(@json.to_json(path))}")
  }
  if response.get("tensors") is Some(Array(tensors)) {
    for tensor in tensors {
      guard tensor is Object(fields) else { continue }
      let name = one_line_json(fields["name"])
      let dtype = one_line_json(fields["dtype"])
      let shape = match fields["shape"] {
        Array(dimensions) => {
          let values = dimensions.map(dimension => {
            match dimension {
              String(digits) => digits
              _ => one_line_json(dimension)
            }
          })
          "[" + values.join(",") + "]"
        }
        value => one_line_json(value)
      }
      let shard = match fields["shard"] {
        Null => ""
        value => " shard=\{one_line_json(value)}"
      }
      write_line("tensor \{name} dtype=\{dtype} shape=\{shape}\{shard}")
    }
  }
  if response.get("report") is Some(Object(report)) {
    for key, value in report {
      if value is Array(items) {
        for item in items {
          write_line("\{key} \{one_line_json(item)}")
        }
      }
    }
  }
  if response["error"] is Object(error) {
    // stderr bypasses stdio and may share the same pipe as stdout.
    guard flush_output(false) else { raise OutputFailed }
    write_line("error \{one_line_json(Json::object(error))}", to_stderr=true)
  }
  write_line("read statistics \{one_line_json(response["read_stats"])}")
}

///|
fn run() -> Int32 raise OutputError {
  let argv = @env.args()
  let command = argv.get(1).unwrap_or("")
  if command == "--help" ||
    command == "-h" ||
    (
      argv.length() == 3 &&
      (command == "inspect" || command == "check-contract") &&
      (argv[2] == "--help" || argv[2] == "-h")
    ) {
    write_line(usage)
    return 0
  }
  let raw = argv[argv.length().min(2):]
  let mut json = false
  for arg in raw {
    if arg == "--" {
      break
    }
    if arg == "--json" {
      json = true
    }
  }
  // A JSON-mode invocation with no command should still get a JSON diagnostic.
  if command == "--json" {
    json = true
  }
  let meter = @meter.Meter::new()
  let response : Map[String, Json] = {
    "schema_version": @json.to_json(1),
    "command": @json.to_json(command),
    "checkpoint": Json::null(),
    "error": Json::null(),
  }
  let status = try {
    let parsed = parse_args(command, raw)
    response["checkpoint"] = @json.to_json(parsed.path)
    response["kind"] = @json.to_json(
      if parsed.sharded {
        "sharded"
      } else {
        "single"
      },
    )
    inspect_or_check(parsed, meter, response)
  } catch {
    Failure(error) => {
      if error is Object(fields) &&
        !fields.contains("file") &&
        response["checkpoint"] is String(path) {
        fields["file"] = @json.to_json(path)
      }
      response["error"] = error
      if error is Object(fields) &&
        fields.get("category") is Some(String("Usage")) {
        2
      } else {
        1
      }
    }
  }
  bound_diagnostic(response["error"])
  response["ok"] = @json.to_json(status == 0)
  response["read_stats"] = meter.json()
  response["read_trace"] = meter.trace()
  if json {
    write_line(one_line_json(Json::object(response)))
  } else {
    print_text(response, status)
  }
  status
}

///|
fn main {
  let status = try {
    guard init_output() else { raise OutputFailed }
    let status = run()
    guard flush_output(false) && flush_output(true) else { raise OutputFailed }
    status
  } catch {
    OutputFailed => {
      ignore(emit_line("error: could not write CLI output", to_stderr=true))
      ignore(flush_output(true))
      1
    }
  }
  if status != 0 {
    @env.exit(status)
  }
}
