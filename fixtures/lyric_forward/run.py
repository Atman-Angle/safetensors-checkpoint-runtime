"""Compare a fresh Mooncakes or local checkout consumer with a CPU reference."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from check_lyric import BASE, verify_files  # noqa: E402

PACKAGE = "Atman-Angle/safetensors-checkpoint-runtime@0.1.1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--local", action="store_true", help="Use the runtime in this checkout.")
    args = parser.parse_args()
    model = args.directory.resolve()
    verify_files(model, args.download)
    config = model / "config.json"
    if args.download and not config.exists():
        with urlopen(f"{BASE}/config.json", timeout=60) as response:
            data = response.read(65536)
        if (
            hashlib.sha256(data).hexdigest()
            != json.loads((HERE / "hashes.json").read_text())["config.json"]
        ):
            raise ValueError("config.json checksum mismatch")
        with config.open("xb") as output:
            output.write(data)
    if config.is_symlink() or not config.is_file():
        raise ValueError("missing or unsafe config.json")

    with tempfile.TemporaryDirectory(prefix="lyric-") as tmp:
        root = Path(tmp).resolve()
        if any((p / "moon.work").exists() for p in root.parents):
            raise RuntimeError("use a temp directory outside MoonBit workspaces")
        for name in ("main.mbt", "moon.pkg"):
            shutil.copyfile(HERE / (name + ".in"), root / name)
        for name in ("hashes.json", "reference.py", "compare.py"):
            shutil.copyfile(HERE / name, root / name)
        manifest = root / "moon.mod"
        manifest.write_text('name = "consumer/lyric_forward"\nversion = "0.1.0"\n')
        if args.local:
            checkout = json.dumps(HERE.parents[1].as_posix(), ensure_ascii=False)
            (root / "moon.work").write_text(f'members = [".", {checkout}]\n', encoding="utf-8")
            with manifest.open("a", encoding="utf-8") as stream:
                stream.write(f'import {{ "{PACKAGE}" }}\n')
        else:
            subprocess.run(["moon", "add", PACKAGE], cwd=root, check=True)
        if f'"{PACKAGE}"' not in manifest.read_text():
            raise RuntimeError("unexpected dependency version")
        subprocess.run(
            ["moon", "build", "--release", "--target", "native", "--deny-warn"],
            cwd=root,
            check=True,
        )
        build = root / "_build/native/release/build"
        if args.local:
            build = build / "consumer/lyric_forward"
        binary = build / "lyric_forward.exe"
        if not binary.exists():
            binary = build / "lyric_forward"
        binary = binary.resolve(strict=True)
        for script in ("reference.py", "compare.py"):
            command = [sys.executable, "-B", script, model]
            if script == "compare.py":
                command.append(binary)
            subprocess.run(
                command,
                cwd=root,
                check=True,
                env={**os.environ, "HF_HUB_OFFLINE": "1"},
            )
        output = HERE.parents[1] / "target" / ("lyric-forward-local" if args.local else "lyric-forward")
        output.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / "results.json", output / "results.json")
        print(output / "results.json")


if __name__ == "__main__":
    main()
