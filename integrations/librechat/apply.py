"""Check or apply the ThunderLLM integration to the pinned LibreChat checkout."""
import argparse
import difflib
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
BASE = 'e8f3be08623663d4ad7f7241e693c94469b63bb0'


def integration_patch():
    patch = bytearray((HERE / 'librechat-v0.8.8.patch').read_bytes())
    for name in ('qwen-latency.cjs', 'preload.cjs'):
        lines = (HERE / 'overlay' / name).read_text().splitlines(keepends=True)
        path = 'api/server/controllers/agents/' + name
        patch.extend(f'diff --git a/{path} b/{path}\nnew file mode 100644\n'.encode())
        patch.extend(''.join(difflib.unified_diff([], lines, '/dev/null', 'b/' + path)).encode())
    return bytes(patch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path)
    parser.add_argument('--apply', action='store_true', help='write the checked changes')
    args = parser.parse_args()
    git = ['git', '-C', str(args.checkout)]
    head = subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip()
    if head != BASE:
        parser.exit(1, f'This integration expects LibreChat v0.8.8 ({BASE}).\n')
    patch = integration_patch()
    # The source contains a nested patch. Blank context lines in it have a space.
    command = git + ['apply', '--whitespace=nowarn']
    if subprocess.run(command + ['--reverse', '--check', '-'], input=patch,
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        print('The complete integration is already applied.')
        return
    subprocess.run(command + ['--check', '-'], input=patch, check=True)
    if args.apply:
        subprocess.run(command + ['-'], input=patch, check=True)
        print('Applied the LibreChat integration.')
    else:
        print('The complete integration applies cleanly.')


if __name__ == '__main__':
    main()
