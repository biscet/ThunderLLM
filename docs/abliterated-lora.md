# Abliterated LoRA for Qwen4 and Mistral 5 Nano

**English** · [Русский](abliterated-lora.ru.md)

Abliteration changes the model's tendency to refuse requests. It can also change ordinary answers and reduce safeguards. Use an unmodified base or a compatible fine-tune. Applying the same edit twice can degrade results.

## Run

Use `llama-server` or `llama-cli` from ThunderLLM v3.1.0 or later. Place one adapter beside the model or its first shard, using the exact filename below.

| Model family | GGUF architecture | Local filename | Rank | Target tensors |
| --- | --- | --- | ---: | ---: |
| Qwen4 35B A3B, including Swift 4 | `qwen4exp` | `Qwen4-35B-A3B-abliterated-LoRA.gguf` | 1 | 78 |
| Mistral 5 Nano 95B A7B Preview | `nemochonk` | `Mistral-5-Nano-95B-A7B-abliterated-LoRA.gguf` | 3 | 72 |

Set `MODEL` to the base GGUF or the first shard. Choose one command.

```sh
llama-server -m "$MODEL" --abliterated
llama-cli -m "$MODEL" --abliterated
llama-server -m "$MODEL" --abliterated-lora "$ADAPTER"
```

The first two commands use the architecture in the base GGUF header to select a filename. The last command accepts one explicit local path. Both options activate the regular LoRA loader at scale 1. The runtime checks the architecture and tensor shapes. Only the source of the adapter can establish what it was trained or edited to do.

Neither flag downloads files or rewrites weights. Omit both flags to leave the adapter off. A missing file, a non-LoRA GGUF, an architecture mismatch, the same adapter passed twice or `--lora-init-without-apply` causes startup to fail. For another strength use `--lora-scaled "${ADAPTER}:0.75"` on its own. Compatible older builds can use `--lora "$ADAPTER"`.

The same options work with the [CUDA profile launcher](../profiles/README.md) on `qwen4-256k`, `qwen4-512k-vision`, `qwen4-256k-dflash2`, `swift-512k` and both `mistral-nano-256k-*` profiles. The launcher prints the plan unless given `--execute`. It retains the existing checksums and hardware checks for the base and draft. On Swift, a distinct Fast correction LoRA still requires `--fast`. The abliterated LoRA works independently of that switch. The target receives the adapter. The draft and vision projector keep their existing weights.

```sh
python3 profiles/launch.py mistral-nano-256k-q3 --model "$MODEL" --server "$SERVER" \
    --devices "$RTX,$V100" --abliterated-lora "$ADAPTER"
```

The Nano profiles require the specific two-part GGUFs and checksums in the [profile guide](../profiles/README.md). For a single-file Nano GGUF, use the direct server command above.

When using `llama-cli --server-base`, enable the adapter on the server. On a running server, `GET /lora-adapters` shows the loaded paths and scales. The standard per-request `lora` array can override the scales. Specify all adapters you want active for that request.

## Build the adapters locally

The [converter](../scripts/prepare-abliterated-lora.py) reads pinned, hash-checked source files and writes FP16 GGUF adapters. It needs no GPU or base model. Run either pair of commands from the repository root with Python 3.10+ and the listed packages. Use an empty destination or move previous exports first.

```sh
python3 -m pip install ./gguf-py safetensors huggingface_hub
hf download mrfakename/Qwen4-35B-A3B-abliterated-GGUF abliteration-lora.gguf \
    --revision 7a50b8a1760eae9aa93269d309c1f199e142656a --local-dir source/qwen4
python3 scripts/prepare-abliterated-lora.py qwen4 source/qwen4 adapters

hf download OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored-LoRA adapter_model.safetensors \
    --revision 285521667b3f7a061e42ae0564ebd96aabf29896 --local-dir source/nano
python3 scripts/prepare-abliterated-lora.py nano source/nano adapters
```

* [mrfakename](https://huggingface.co/mrfakename/Qwen4-35B-A3B-abliterated-GGUF) supplies the Qwen4 edit under [Apache 2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE). All 24 groups of 256 routed experts remain intact. The repeated B factors compress well in a ZIP. Extract the GGUF before loading.
* [OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored-LoRA) supplies the Nano edit under the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md). The PEFT layer indices already match the GGUF blocks. The converter maps attention output, latent expert up and shared expert down projections.

Keep each source's attribution and license with its distribution. Quantization, additional adapters and reasoning settings can affect the outcome. Results reported for the original checkpoints do not establish behavior on another quant.
