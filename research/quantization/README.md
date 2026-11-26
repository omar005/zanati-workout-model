# Quantization and artifact identity

The study converted the trained BF16 GGUF once to Q4_K_M using the pinned native
runtime commit `c7fc5094179bf8a9c73c18593db714f8da41a402`, with four threads.
The container's native operation was `llama quantize INPUT OUTPUT Q4_K_M 4`.
The private container/asset paths and launch orchestration are not distributed.

| Trained artifact | Bytes | SHA256 |
|---|---:|---|
| BF16 GGUF | 2,479,595,200 | `e8f3cb3bb64c01da5c85a0e01b5dab44f3b4624cfc08ef9340a9c8a03e0d056a` |
| Q4_K_M GGUF | 807,694,016 | `884b8e005ae5accc6a72eee41cbcd8dc7d55f7a1d32b0fa35411401ad2da10b9` |

The recorded validation required GGUF v3, Llama architecture, BF16 file type 32
and Q4_K_M file type 15; preserved tokenizer entries and tensor shapes; Q4_K
tensors present; and a compressed file below 60% of the BF16 size. These checks
concern artifact representation, not workout quality.

The trained file was 67.4264% smaller. Both observed Q4 comparison runs still
failed nine of eleven content screens. Quantization, run, date and hardware
effects on those scores were not separated.

`gguf_metadata.py` is the exact retained bounded metadata reader. To inspect your
own local GGUF without loading weights into a model:

```sh
python research/quantization/inspect_gguf.py /path/to/model.gguf
```

Weights and native binaries are not included. No conversion or inference is
performed by the offline repository checks. Metadata inspection does not execute
model code or establish licence compliance.
