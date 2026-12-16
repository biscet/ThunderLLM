#!/usr/bin/env python3
"""Prepare the optional Swift MTP token IDs and Russian chat template locally.

Install the reader from the repository root with pip install -e ./gguf-py.
For a split GGUF, supply the first shard containing the tokenizer metadata.
"""

import argparse
import re
import struct
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path

VOCAB_SIZE = 248_320
PREFIX_END = 95_744
ASCII_START = 148_000
TAIL_START = 246_720
RUSSIAN = re.compile("[а-яА-ЯёЁ]")

# Reverse the byte-to-Unicode mapping used by the GGUF tokenizer.
_DIRECT = {*range(33, 127), *range(161, 173), *range(174, 256)}
_BYTES = {b: b for b in _DIRECT}
_BYTES.update(enumerate((b for b in range(256) if b not in _DIRECT), 256))


def decode_token(token: str) -> str:
    try:
        return bytes(_BYTES[ord(char)] for char in token).decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        # A token may contain only part of a UTF-8 character.
        return ""


def draft_ids(tokens: Sequence[str]) -> bytes:
    if len(tokens) != VOCAB_SIZE:
        raise ValueError(f"Expected {VOCAB_SIZE} tokens in the Swift vocabulary")

    selected = set(range(PREFIX_END))
    selected.update(range(TAIL_START, VOCAB_SIZE))
    for i in range(PREFIX_END, TAIL_START):
        text = decode_token(tokens[i])
        # Empty strings (including incomplete byte sequences) qualify as short ASCII.
        keep_ascii = i >= ASCII_START and text.strip().isascii() and (
            len(text) <= 4 or not any(c.isalpha() for c in text)
        )
        if RUSSIAN.search(text) or keep_ascii:
            selected.add(i)

    # Pad the projection to a multiple of 32 rows using the lowest missing IDs.
    for i in range(PREFIX_END, TAIL_START):
        if len(selected) % 32 == 0:
            break
        selected.add(i)

    if len(selected) > 160_000:
        raise ValueError("Selected vocabulary exceeds the Swift draft projection limit")
    return struct.pack(f"<{len(selected)}i", *sorted(selected))


ORDER = "{%- set order = namespace(messages=[], call_ids=[], pending=[], unresolved=false) -%}"
GUIDANCE = """{%- set swift_roles = namespace(explicit=false, has_user=false) -%}
{%- for item in messages -%}
    {%- if item.get('role') in ('system','developer') -%}
        {%- set swift_roles.explicit = true -%}
    {%- elif item.get('role') == 'user' -%}
        {%- set swift_roles.has_user = true -%}
    {%- endif -%}
{%- endfor -%}
{%- if swift_roles.has_user and not swift_roles.explicit and (swift_guidance | default(true)) -%}
    {%- set messages = [{'role':'system','content':'Пиши на языке задания, если не просят другой. Точно соблюдай формат и объём. Если работаешь с источником, для каждого утверждения найди подтверждение в нём. Неизвестные подробности не добавляй. Когда пишешь по-русски, строй короткие естественные фразы. Следи за тем, кто совершает каждое действие, согласуй с ним глагол и местоимение. Проверь род, число и падеж связанных слов. В рассказе сохрани одну ясную линию событий без лишних персонажей. Проверь черновик молча и выдай только готовый ответ.'}] + messages -%}
{%- endif -%}
"""


def russian_template(template: str) -> bytes:
    if template.count(ORDER) != 1 or "swift_roles" in template:
        raise ValueError("Unsupported or already modified Swift chat template")
    return template.replace(ORDER, GUIDANCE + ORDER).encode("utf-8")


def prepare(model: Path, ids_file: Path, template_file: Path | None = None) -> None:
    try:
        from gguf import GGUFReader, GGUFValueType, Keys
    except ImportError as exc:
        raise ValueError("Install the GGUF reader with pip install -e ./gguf-py") from exc

    if template_file is not None and template_file.resolve() == ids_file.resolve():
        raise ValueError("Use separate output files for the draft IDs and template")
    for path in (ids_file, template_file):
        if path is not None and (path.exists() or path.is_symlink()):
            raise FileExistsError(f"Refusing to overwrite {path}")

    reader = GGUFReader(model, mode="r")
    arch = reader.get_field(Keys.General.ARCHITECTURE)
    if arch is None or arch.contents() != "qwen4exp":
        raise ValueError("Expected a Qwen4Exp model")
    tokens = reader.get_field(Keys.Tokenizer.LIST)
    if tokens is None or tokens.types != [GGUFValueType.ARRAY, GGUFValueType.STRING]:
        raise ValueError("Missing or invalid tokenizer vocabulary. Supply the first GGUF shard")
    outputs = [(ids_file, draft_ids(tokens.contents()))]
    if template_file is not None:
        template = reader.get_field(Keys.Tokenizer.CHAT_TEMPLATE)
        if template is None or template.types != [GGUFValueType.STRING]:
            raise ValueError("Missing or invalid tokenizer.chat_template")
        outputs.append((template_file, russian_template(template.contents())))

    # Open exclusively even after preflight. Roll back only our own new files.
    with ExitStack() as cleanup:
        for path, data in outputs:
            with path.open("xb") as out:
                cleanup.callback(path.unlink, missing_ok=True)
                out.write(data)
        cleanup.pop_all()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Swift GGUF or its first shard")
    parser.add_argument("--draft-ids", type=Path, required=True, help="New binary file for THUNDER_SWIFT_DRAFT_IDS")
    parser.add_argument("--ru-template", type=Path, help="New Jinja file with optional Russian guidance")
    args = parser.parse_args(argv)
    try:
        prepare(args.model, args.draft_ids, args.ru_template)
    except (OSError, ValueError, IndexError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
