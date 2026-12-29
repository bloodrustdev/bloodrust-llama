#!/usr/bin/env python3
"""Compare generated IDs against llama.cpp's debug token stream, fail closed."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time


def oracle_ids(log, count):
    pairs = re.findall(r'n_gen = (\d+), n_remaining = -?\d+, next token:\s+(\d+)', log)
    if not pairs or len(pairs) > count or [int(n) for n, _ in pairs] != list(range(1, len(pairs) + 1)):
        raise ValueError(f'expected {count} consecutive oracle tokens, found {len(pairs)}')
    tokens = [int(token) for _, token in pairs]
    eog = {int(x) for x in re.findall(r'EOG token\s*=\s*(\d+)', log)}
    for block in re.findall(r'printing all EOG tokens:\n((?:[^\n]*load:\s+- [^\n]*\n)+)', log):
        eog.update(int(x) for x in re.findall(r'load:\s+- (\d+)', block))
    if len(tokens) != count and tokens[-1] not in eog:
        raise ValueError('short oracle generation without validated EOG token')
    return tokens


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('--binary', default='target/release/bloodrust-llama')
    p.add_argument('--oracle', default='/opt/homebrew/bin/llama-cli')
    p.add_argument('--output', required=True)
    p.add_argument('--tokens', type=int, default=32)
    p.add_argument('--prompt-index', type=int, choices=range(3))
    p.add_argument('--oracle-batch-size', type=int)
    p.add_argument('--oracle-f32-kv', action='store_true')
    p.add_argument('--oracle-no-flash', action='store_true')
    args = p.parse_args()
    if args.oracle_batch_size is not None and args.oracle_batch_size < 2:
        p.error('oracle batch size must be at least two')
    oracle_settings = []
    if args.oracle_batch_size is not None:
        oracle_settings += ['-b', str(args.oracle_batch_size), '-ub', str(args.oracle_batch_size)]
    if args.oracle_f32_kv:
        oracle_settings += ['-ctk', 'f32', '-ctv', 'f32']
    if args.oracle_no_flash:
        oracle_settings += ['-fa', 'off']
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    prompts = ['The capital of France is', 'Explain why the sky appears blue.',
               'Read the following notes carefully. ' + 'The garden contains apple trees, a stone wall, and a small pond. ' * 24 + 'Summarise the garden in one paragraph.']
    results = []
    for i, prompt in enumerate(prompts):
        if args.prompt_index is not None and i != args.prompt_index:
            continue
        common = ['-m', args.model, '-p', prompt, '-n', str(args.tokens), '-c', '2048',
                  '-ngl', '99', '--temp', '0', '--repeat-penalty', '1', '-st',
                  '--simple-io', '--reasoning', 'off', '--chat-template',
                  "{{ messages[-1]['content'] }}", '-v']
        common += oracle_settings
        started = time.monotonic()
        (out / f'{i}-oracle.started').write_text(str(started))
        reference = subprocess.run([args.oracle, *common], input='', text=True, capture_output=True, timeout=1800)
        (out / f'{i}-oracle.log').write_text(reference.stdout + reference.stderr)
        (out / f'{i}-oracle.elapsed').write_text(str(time.monotonic() - started))
        reference.check_returncode()
        expected = oracle_ids(reference.stdout + reference.stderr, args.tokens)
        oracle_prompt = subprocess.run(['/opt/homebrew/bin/llama-tokenize', '-m', args.model,
                                        '-p', prompt, '--ids', '--no-bos'], text=True, capture_output=True, check=True, timeout=1800)
        expected_prompt = json.loads(oracle_prompt.stdout)
        counts = re.findall(r'"prompt_n":(\d+)', reference.stdout + reference.stderr)
        if not counts or int(counts[-1]) != len(expected_prompt):
            raise ValueError('oracle evaluated prompt count differs from tokenized raw prompt')
        our_prompt = subprocess.run([args.binary, 'tokenize', args.model, prompt, '--ids'],
                                    text=True, capture_output=True, check=True, timeout=1800)
        actual_prompt = [int(x) for x in our_prompt.stdout.split()]
        if actual_prompt != expected_prompt:
            raise ValueError(f'prompt token mismatch: {actual_prompt} != {expected_prompt}')
        started = time.monotonic()
        (out / f'{i}-bloodrust.started').write_text(str(started))
        run = subprocess.run([args.binary, 'run', args.model, '--metal', '--token-ids',
                              '--context-size', '2048', '--prompt', prompt, '--max-tokens', str(args.tokens),
                              '--temp', '0', '--repeat-penalty', '1'],
                             text=True, capture_output=True, timeout=1800)
        (out / f'{i}-bloodrust.log').write_text(run.stdout + run.stderr)
        (out / f'{i}-bloodrust.elapsed').write_text(str(time.monotonic() - started))
        run.check_returncode()
        actual = json.loads(run.stdout)
        mismatch = next((j for j, pair in enumerate(zip(expected, actual)) if pair[0] != pair[1]), None)
        if len(expected) != len(actual) and mismatch is None:
            mismatch = min(len(expected), len(actual))
        results.append(dict(oracle_settings=oracle_settings, prompt=prompt, prompt_ids=expected_prompt, expected=expected, actual=actual, mismatch=mismatch))
        (out / 'parity.json').write_text(json.dumps(results, indent=2))
    if any(r['mismatch'] is not None for r in results):
        raise SystemExit('token parity failed; see parity.json')


if __name__ == '__main__':
    main()
