# Speech model provenance

- Model: `sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16-mobile`
- Source: <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16-mobile.tar.bz2>
- Source archive SHA-256: `fcb4d28973a13d8b32bb363df56e3b15b173c64c00837139b9ea3f212659d14c`
- Variant: root mobile model, batch size 1; INT8 encoder and joiner with FP32 decoder

Bundled runtime files:

| File | SHA-256 |
|---|---|
| `encoder-epoch-99-avg-1.int8.onnx` | `ed2932a455d69fb6555ee6a1badcc4b765bef60e426796b62fca18b36328b941` |
| `decoder-epoch-99-avg-1.onnx` | `89be509a83175261695bdef5fd1c7b9ab1129a663d1284e7ba9f8507b21e0906` |
| `joiner-epoch-99-avg-1.int8.onnx` | `bdda356d6f9b8c2d7cee9ee0e26075fa537490f7fd06520be408d287073667b9` |
| `tokens.txt` | `a8e0e4ec53810e433789b54a5c0134a7eaa2ffca595a6334d54c00da858841d3` |
