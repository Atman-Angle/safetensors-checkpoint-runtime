# Third-party references

- SafeTensors format and reference behavior. https://github.com/huggingface/safetensors
- Hugging Face sharded checkpoint conventions. https://huggingface.co/docs/transformers/main/en/big_models
- Python safetensors fixtures used for compatibility tests. https://pypi.org/project/safetensors/
- NumPy reference values used for dtype comparison. https://numpy.org/
- modelhub GPT-2 layer and fixture at `ca8e991a6bc57a44b2ec53c651d0920594b07f20` (Apache-2.0). https://github.com/QUHONGYE-gif/moonkit-modelhub

The [reader comparison](guides/validation.md#reader-comparison) also cites
safetensors-toolkit, laya and webnn at the compared revisions. These references
guide compatibility tests and documentation. Their source code is not copied
into this repository.

The optional BF16 validation downloads [epode-ai/Lyric-135M at revision
42da228](https://huggingface.co/epode-ai/Lyric-135M/blob/42da22817c2ed3ade323bdef0f85f19ec62a49b3/README.md)
under Apache-2.0. The repository contains no model weights from this release.
