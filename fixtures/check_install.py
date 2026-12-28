"""Create an empty consumer and test the pinned Mooncakes release."""

import argparse
import json
import shutil
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MODULE = "Atman-Angle/safetensors-checkpoint-runtime"
VERSION = "0.1.3"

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


def check_resolver(local):
    guide = (ROOT / "guides" / "usage.zh-CN.md").read_text(encoding="utf8")
    section = guide.split("### 自定义 ShardResolver\n")[1].split("\n## ")[0]

    def block(lang):
        return section.split("```" + lang + "\n")[1].split("```")[0]

    with tempfile.TemporaryDirectory(prefix="resolver-") as tmp:
        root = Path(tmp).resolve()
        if any((p / "moon.work").exists() for p in root.parents):
            raise RuntimeError("choose a temporary directory outside MoonBit workspaces")
        for name in ("model.safetensors.index.json", "weights-01.safetensors", "weights-02.safetensors"):
            shutil.copyfile(ROOT / "fixtures" / "acceptance" / name, root / name)
        (root / "blocked.safe").mkdir()
        manifest = root / "moon.mod"
        manifest.write_text('name = "demo/shards"\nversion = "0.1.0"\n', encoding="utf8")
        (root / "moon.pkg").write_text(block("text"), encoding="utf8")
        if local:
            checkout = json.dumps(ROOT.as_posix(), ensure_ascii=False)
            (root / "moon.work").write_text(f'members = [".", {checkout}]\n', encoding="utf8")
            with manifest.open("a", encoding="utf8") as stream:
                stream.write(f'import {{ "{MODULE}@{VERSION}" }}\n')
        else:
            subprocess.run(["moon", "add", f"{MODULE}@{VERSION}"], cwd=root, check=True)
        if f'"{MODULE}@{VERSION}"' not in manifest.read_text(encoding="utf8"):
            raise RuntimeError("unexpected dependency version")
        source = root / "resolver_test.mbt"
        code = block("moonbit")
        annotation = '#warnings("-result_error_return")\n'
        if code.count(annotation) != 1:
            raise RuntimeError("expected one local warning annotation")
        source.write_text(code.replace(annotation, ""), encoding="utf8")
        flags = ["--target", "native", "--deny-warn"]
        result = subprocess.run(["moon", "check", ".", *flags], cwd=root, capture_output=True)
        print(result.stderr.decode("utf8", "replace"), flush=True)
        if not result.returncode or not all(
            part in result.stderr for part in (b"[0078]", b"resolver_test.mbt", b"open_shard")
        ):
            raise RuntimeError("expected rc3 E0078 without the method annotation")
        source.write_text(code, encoding="utf8")
        # rc3 emits packages.json only for an unfiltered check.
        subprocess.run(["moon", "check", *flags], cwd=root, check=True)
        subprocess.run(["moon", "test", ".", *flags], cwd=root, check=True)
        packages = json.loads((root / "_build/native/debug/check/packages.json").read_bytes())
        paths = [Path(p["root-path"]).resolve() for p in packages["packages"]
                 if p["root"] == MODULE and p["rel"] == "shard"]
        expected = ROOT if local else root / ".mooncakes" / MODULE
        print("shard dependency", paths, flush=True)
        if paths != [(expected / "shard").resolve()]:
            raise RuntimeError("unexpected shard dependency")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-only", action="store_true", help="test the checkout resolver without registry access")
    if parser.parse_args().local_only:
        check_resolver(local=True)
        return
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

    check_resolver(local=False)
    check_resolver(local=True)


if __name__ == "__main__":
    main()
