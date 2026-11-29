#!/usr/bin/env python3
"""Download the pinned tiny-gpt2 files to the local Docker build context."""
import os
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent / 'tiny-gpt2'
BASE = 'https://huggingface.co/sshleifer/tiny-gpt2/resolve/5f91d94bd9cd7190a9f3216ff93cd1dd95f2c7be/'
FILES = ('config.json', 'merges.txt', 'pytorch_model.bin', 'special_tokens_map.json', 'tokenizer_config.json', 'vocab.json')
ROOT.mkdir(exist_ok=True)
for name in FILES:
    target = ROOT / name
    tmp = target.with_suffix(target.suffix + '.part')
    print('Downloading', name, flush=True)
    try:
        with urllib.request.urlopen(BASE + name, timeout=60) as response, tmp.open('wb') as out:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                out.write(block)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
print('Model files ready:', ROOT)
