"""Create an empty consumer and test the pinned Mooncakes release."""

from pathlib import Path
import subprocess
import tempfile

MODULE = "Atman-Angle/safetensors-checkpoint-runtime"
VERSION = "0.1.0"

TEST = r'''///|
test "named F16 scalar from the installed runtime" {
  let header = b"{\"value\":{\"dtype\":\"F16\",\"shape\":[],\"data_offsets\":[0,2]}}"
  let data = Bytes::from_array([header.length().to_byte(), 0, 0, 0, 0, 0, 0, 0]) +
    header + b"\x00\x3e"
  let checkpoint = @runtime.Checkpoint::open(@source.BytesSource::new(data))
  let contract = @contract.Contract::new([
    @contract.TensorRequirement::new("value", F16, []),
  ])
  assert_true(checkpoint.check_contract(contract, policy=RejectExtra).is_success())
  let wrong = @contract.Contract::new([
    @contract.TensorRequirement::new("value", F32, [1UL]),
  ])
  let report = checkpoint.check_contract(wrong)
  assert_false(report.is_success())
  assert_eq(report.dtype_mismatches.length(), 1)
  assert_eq(report.shape_mismatches.length(), 1)
  let spec = checkpoint.tensor("value")
  let raw = checkpoint.read_raw("value")
  assert_eq(raw, b"\x00\x3e")
  let output = FixedArray::make(1, (0.0 : Float))
  assert_true(@decode.decode_into(spec.dtype, raw[:], output) is Ok(1))
  assert_true(output[0] == 1.5)
}
'''


def create_consumer(root):
    (root / "moon.mod").write_text(
        'name = "consumer/verify"\nversion = "0.1.0"\n', encoding="utf8"
    )
    imports = "".join(f'  "{MODULE}/{pkg}",\n' for pkg in ("contract", "decode", "runtime", "source"))
    (root / "moon.pkg").write_text('import {\n' + imports + '} for "test"\n', encoding="utf8")
    (root / "installed_test.mbt").write_text(TEST, encoding="utf8")


def main():
    with tempfile.TemporaryDirectory(prefix="moon-consumer-") as directory:
        root = Path(directory).resolve()
        if any((p / "moon.work").exists() for p in root.parents):
            raise RuntimeError("choose a temporary directory outside MoonBit workspaces")
        print("Consumer", root, flush=True)
        create_consumer(root)
        subprocess.run(["moon", "add", f"{MODULE}@{VERSION}"], cwd=root, check=True)
        manifest = (root / "moon.mod").read_text(encoding="utf8")
        print(manifest, flush=True)
        if f'"{MODULE}@{VERSION}"' not in manifest:
            raise RuntimeError("unexpected dependency version")
        for target in ("native", "js"):
            subprocess.run(["moon", "test", "--target", target, "--deny-warn"],
                           cwd=root, check=True)


if __name__ == "__main__":
    main()
