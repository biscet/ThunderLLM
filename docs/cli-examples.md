# ThunderLLM CLI examples

**English** · [Русский](cli-examples.ru.md) · [Startup screen](../README.md#command-line) · [All CLI flags](../tools/cli/README.md#usage)

These examples use Qwen3-0.6B Q8_0 on an Apple M4 CPU. The screenshots reproduce a local terminal session. The timing lines describe that session only.

## Chat with a model

Run this from the build directory's parent with the GGUF in your current directory.

```sh
build/bin/llama-cli -m Qwen3-0.6B-Q8_0.gguf --offline -c 2048 -t 4 \
  --reasoning off --temp 0 --seed 41 -n 160 --show-timings
```

The example asks in Russian for a Python function that squares a number. The model returns the function and three sample calls.

![Python square_number function and examples for 5, 10 and 0](../media/cli/dialogue.png)

## Read a file

Save this as `demo.py` in the directory where you started the CLI.

```python
def squares(n):
    return [i * i for i in range(1, n + 1)]

print(squares(5))
```

Clear the previous conversation, add the file and ask for a generator expression.

```text
/clear
/read demo.py
Rewrite squares(n) as a generator expression. Python code only.
```

![The CLI loads demo.py and the model returns a generator expression](../media/cli/read-file.png)

`/read` includes the file contents in the next request. If you connect with `--server-base`, that server receives the text. The original file stays unchanged.

## Narrow terminals

At 80 columns, the CLI uses a narrower lightning bolt. Below 79 columns it switches to a single-line title. Below 59 columns each command's description moves to the next line.

![ThunderLLM at 80 columns with the smaller lightning bolt](../media/cli/launch-80.png)

![ThunderLLM at 48 columns with descriptions below the commands](../media/cli/launch-48.png)

Use `--color off` for plain text. Type `/exit` to leave the chat.
