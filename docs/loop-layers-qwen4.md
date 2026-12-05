# Looped layers on qwen4exp

Fork feature. Without `--loop-layers` the graph is stock.

## Flags

| Flag | Effect |
|---|---|
| `--loop-layers 12-28:T` | Run layers 12..27 `T` times. Each pass has its own attention cache and recurrent state. |
| `--loop-adapter FNAME` | Load the trained entry gate and cross-pass mixers (needs `--loop-layers`, qwen4exp). |
| `--loop-cd-omega W` | At the loop exit, move away from the first pass by `W` and restore each token's RMS. |
| `--loop-anchor A`, `--loop-delta-scale S` | Same as for qwen35moe. |

The range may not contain the n-gram (PLE) layer. The MTP layer is not looped.
DFlash drafts are not supported together with the loop on qwen4exp.

## Adapter

[Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)
(MIT) is trained for `--loop-layers 12-28:2` or `:3`. Convert the vLLM checkpoint once:

```
python3 convert_loop_adapter_to_gguf.py ckpt_best_alesha_v3.safetensors -o looped-qwen4-35b-adapter.gguf
```

The converter keeps the entry gate and the four mixers (layers 15, 19, 23, 27). It stops
if any layer LoRA is non-zero, since those are not implemented.

```
llama-server -m Qwen4-35B-A3B.gguf ... --loop-layers 12-28:2 --loop-adapter looped-qwen4-35b-adapter.gguf
```

## Cost

`T` passes run `40 + 16*(T-1)` layers instead of 40. Attention cache and recurrent state grow
with the extra layers. Weights are shared and not copied.

The author's benchmark numbers come from vLLM with FP8 weights. They were not reproduced here.
