///|
// Bound the memory and serialized output of untrusted inventories and reports.
// Charge a conservative upper bound, including escaping and container overhead.
let output_maximum : UInt64 = 8UL * 1024UL * 1024UL

///|
struct OutputBudget {
  mut remaining : UInt64
}

///|
fn OutputBudget::charge(self : OutputBudget, amount : UInt64) -> Bool {
  if amount > self.remaining {
    self.remaining = 0UL
    return false
  }
  self.remaining -= amount
  true
}

///|
fn OutputBudget::add(self : OutputBudget, item : Json) -> Bool {
  if !self.charge(32UL) {
    return false
  }
  match item {
    String(value) => self.charge(6UL * value.length().to_uint64())
    Object(fields) => {
      for key, value in fields {
        if !self.charge(6UL * key.length().to_uint64()) || !self.add(value) {
          return false
        }
      }
      true
    }
    Array(values) => {
      for value in values {
        if !self.add(value) {
          return false
        }
      }
      true
    }
    _ => true
  }
}

///|
fn OutputBudget::require(
  self : OutputBudget,
  item : Json,
) -> Json raise CliError {
  if !self.add(item) {
    raise output_limit()
  }
  item
}

///|
fn output_limit() -> CliError {
  Failure(
    issue(
      "Limit",
      "limit_exceeded",
      "checkpoint report exceeds its output budget",
      fields={
        "field": @json.to_json("report bytes"),
        "maximum": @json.to_json(output_maximum),
      },
    ),
  )
}
