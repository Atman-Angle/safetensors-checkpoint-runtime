import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import safetensors
import torch
import transformers
from safetensors.torch import load_file
from transformers import LlamaConfig, LlamaForCausalLM

if not __debug__:
    raise RuntimeError("Assertions required")
d = Path(sys.argv[1]).resolve()
expected = json.loads(Path("hashes.json").read_text())
for name, digest in expected.items():
    with (d / name).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(name)
print(
    "All seven files verified",
    torch.__version__,
    transformers.__version__,
    safetensors.__version__,
    np.__version__,
)
torch.set_num_threads(4)
torch.manual_seed(0)
cfg = LlamaConfig.from_json_file(str(d / "config.json"))
cfg._attn_implementation = "eager"
model = LlamaForCausalLM(cfg).float().eval()
index = json.loads((d / "model.safetensors.index.json").read_bytes())
state = {}
for shard in sorted(set(index["weight_map"].values())):
    weights = load_file(str(d / shard), device="cpu")
    for name, value in weights.items():
        assert (
            index["weight_map"][name] == shard
            and name not in state
            and value.dtype == torch.bfloat16
        )
        state[name] = value
assert len(state) == 272 and cfg.tie_word_embeddings
state["lm_head.weight"] = state["model.embed_tokens.weight"]
print(model.load_state_dict(state, strict=True))
assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
tokens = torch.tensor([[0, 1234, 42, 8192]])
with torch.inference_mode():
    logits = model(input_ids=tokens, use_cache=False).logits[0].cpu().numpy()
    prefix = model(input_ids=tokens[:, :2], use_cache=False).logits[0].cpu().numpy()
assert logits.shape == (4, 49152) and np.isfinite(logits).all()
np.save("reference.npy", logits)
print(
    "input",
    tokens.tolist(),
    "shape",
    logits.shape,
    "top1",
    logits.argmax(-1).tolist(),
    "prefix error",
    float(abs(logits[:2] - prefix).max()),
)
with torch.inference_mode():
    control = (
        model(input_ids=torch.tensor([[0, 1234, 42, 17]]), use_cache=False)
        .logits[0]
        .cpu()
        .numpy()
    )
np.save("control.npy", control)
print("control top1", control.argmax(-1).tolist())
