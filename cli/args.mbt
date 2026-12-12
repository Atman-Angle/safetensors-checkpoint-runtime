///|
let usage =
  #|Usage:
  #|  inspect CHECKPOINT [--json]
  #|  check-contract CHECKPOINT CONTRACT.json [--json] [--extra allow|warn|reject]
  #|
  #|CHECKPOINT is a SafeTensors file or a Hugging Face index ending in .json.
  #|Override detection with --kind single|sharded.
  #|For sharded input, --allow-larger-declared-total allows backing-storage totals.
  #|Limits: --max-header-bytes, --max-index-bytes, --max-tensors, --max-rank,
  #|        --max-elements, --max-range-bytes, --max-total-bytes.
  #|Use -- to pass filenames beginning with a dash.

///|
struct Arguments {
  path : String
  contract_path : String?
  sharded : Bool
  policy : @contract.ContractPolicy
  allow_larger_declared_total : Bool
  limits : @format.Limits
  index_limits : @index.IndexLimits
  budget : @format.ReadBudget
}

///|
fn usage_error(field : String, message : String) -> CliError {
  Failure(
    issue("Usage", "invalid_arguments", message, fields={
      "field": @json.to_json(field),
    }),
  )
}

///|
fn decimal_digits(value : String) -> Bool {
  if value.is_empty() {
    return false
  }
  for character in value {
    if character < '0' || character > '9' {
      return false
    }
  }
  true
}

///|
fn numeric_arg(option : String, value : String) -> UInt64 raise CliError {
  guard decimal_digits(value) else {
    raise usage_error(option, "expected an unsigned decimal integer")
  }
  @string.parse_uint64(value[:], radix=10) catch {
    _ => raise usage_error(option, "value exceeds UInt64")
  }
}

///|
fn parse_args(
  command : String,
  raw : ArrayView[String],
) -> Arguments raise CliError {
  guard command == "inspect" || command == "check-contract" else {
    raise usage_error("command", "expected inspect or check-contract")
  }
  let positional : Array[String] = []
  let mut options = true
  let mut kind = None
  let mut policy : @contract.ContractPolicy = AllowExtra
  let mut allow_larger_declared_total = false
  let mut limits = @format.Limits::default()
  let mut index_limits = @index.IndexLimits::default()
  let mut budget = @format.ReadBudget::default()
  for i = 0; i < raw.length(); i = i + 1 {
    let arg = raw[i]
    if !options || !arg.has_prefix("-") {
      positional.push(arg)
      continue
    }
    match arg {
      "--" => options = false
      "--json" => ()
      "--allow-larger-declared-total" => allow_larger_declared_total = true
      "--kind"
      | "--extra"
      | "--max-header-bytes"
      | "--max-index-bytes"
      | "--max-tensors"
      | "--max-rank"
      | "--max-elements"
      | "--max-range-bytes"
      | "--max-total-bytes" => {
        guard i + 1 < raw.length() && !raw[i + 1].has_prefix("--") else {
          raise usage_error(arg, "expected an option value")
        }
        let value = raw[i + 1]
        match arg {
          "--kind" =>
            kind = Some(
              match value {
                "single" => false
                "sharded" => true
                _ => raise usage_error(arg, "expected single or sharded")
              },
            )
          "--extra" => {
            if command != "check-contract" {
              raise usage_error(arg, "expected check-contract")
            }
            policy = match value {
              "allow" => AllowExtra
              "warn" => WarnExtra
              "reject" => RejectExtra
              _ => raise usage_error(arg, "expected allow, warn or reject")
            }
          }
          "--max-header-bytes" =>
            limits = { ..limits, max_header_bytes: numeric_arg(arg, value), }
          "--max-index-bytes" =>
            index_limits = {
              ..index_limits,
              max_index_bytes: numeric_arg(arg, value),
            }
          "--max-tensors" => {
            let count = numeric_arg(arg, value)
            limits = { ..limits, max_tensors: count, }
            index_limits = { ..index_limits, max_entries: count, }
          }
          "--max-rank" => {
            let rank = numeric_arg(arg, value)
            if rank > @format.Limits::default().max_rank {
              raise usage_error(arg, "CLI rank limit cannot exceed 64")
            }
            limits = { ..limits, max_rank: rank, }
          }
          "--max-elements" =>
            limits = { ..limits, max_elements: numeric_arg(arg, value), }
          "--max-range-bytes" =>
            budget = { ..budget, max_range_bytes: numeric_arg(arg, value), }
          _ => budget = { ..budget, max_total_bytes: numeric_arg(arg, value), }
        }
        continue i + 2
      }
      _ => raise usage_error(arg, "unknown option")
    }
  }
  let (path, contract_path) = match (command, positional[:]) {
    ("inspect", [path]) => (path, None)
    ("check-contract", [path, contract_path]) => (path, Some(contract_path))
    _ =>
      raise usage_error(
        "checkpoint", "expected a checkpoint path and, for check-contract, a contract path",
      )
  }
  let sharded = kind.unwrap_or(path.to_lower().has_suffix(".json"))
  {
    path,
    contract_path,
    sharded,
    policy,
    allow_larger_declared_total,
    limits,
    index_limits,
    budget,
  }
}
