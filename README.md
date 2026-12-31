# will-it-fit

Estimate whether a local LLM fits in your RAM or VRAM before you download it.

## Quick start

You need Python 3.10 or newer. There is nothing to install.

```
git clone https://github.com/Souradip121/will-it-fit
cd will-it-fit
python willitfit.py --params 8 --bits 4.5 --context 8192 --layers 32 --hidden 4096 --heads 32 --kv-heads 8 --memory 8
```

Run the tests:

```
python -m unittest -v
```

If your system has no `python` command, use `python3`.

## Example output

The command above describes an 8B model at 4.5 bits per weight on a machine with 8 GiB. It prints:

```
Weights         4.19 GiB
KV cache        1.00 GiB  (8192 tokens at 128.0 KiB each)
Overhead        0.50 GiB
Total           5.69 GiB
Memory          8.00 GiB  (71.1% used)

Fits: yes
Largest context that fits: 27107 tokens
Largest context for a yes: 20554 tokens
```

## Options

| Option | Meaning | Default |
| --- | --- | --- |
| `--params` | Parameters in billions | required |
| `--bits` | Average bits per weight | required |
| `--context` | Context length in tokens | required |
| `--layers` | Number of layers | required |
| `--hidden` | Hidden size | required |
| `--heads` | Attention heads | required |
| `--kv-heads` | Key/value heads | same as `--heads` |
| `--head-dim` | Size of one head | hidden / heads |
| `--kv-bits` | Bits per KV cache value | 16 |
| `--overhead` | Extra memory in GiB | 0.5 |
| `--memory` | Available RAM or VRAM in GiB | required |

For many models on Hugging Face, `config.json` lists the shape values as `num_hidden_layers`, `hidden_size`, `num_attention_heads`, `num_key_value_heads` and sometimes `head_dim`. If `head_dim` is there, pass it.

The exit code is 0 for yes or tight, 1 for no, and 2 for bad input.

## How it works

1. weights = params x 1,000,000,000 x bits / 8 bytes
2. head size = hidden / heads, unless you set `--head-dim`
3. KV cache per token = 2 x layers x kv heads x head size x kv bits / 8 bytes
4. KV cache = KV cache per token x context
5. total = weights + KV cache + overhead
6. The answer is yes up to 90% of memory, tight up to 100%, and no above that.
7. largest context = (memory - weights - overhead) / KV cache per token, rounded down
8. 1 GiB is 1,073,741,824 bytes, and 1 KiB is 1,024 bytes.

## What it does not do

- It has no model database. You supply the numbers.
- It does not detect your hardware or how much memory is already in use. Pass the amount that is really free.
- It does not measure overhead. The default 0.5 GiB is a rough allowance, and real use varies by runtime, batch size and context.
- It does not know the context limit a model was trained for. The largest context is only about memory.
- It does not model sliding window attention, compressed KV caches, state space layers, or splitting a model between RAM and VRAM.
- It does not estimate speed.

## Credits

Made by Souradip Pal ([@Souradip3000](https://x.com/Souradip3000))

MIT licence
