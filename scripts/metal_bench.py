#!/usr/bin/env python3
"""Interleaved Metal CLI measurements; RSS is explicitly not unified footprint."""
import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('--binary', default='target/release/bloodrust-llama')
    p.add_argument('--output', required=True)
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--tokens', type=int, default=32)
    p.add_argument('--prompt-repeats', type=int, default=24)
    args = p.parse_args()
    if args.prompt_repeats < 1:
        p.error('prompt repeats must be positive')
    if args.runs < 3:
        p.error('at least three measured runs required')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    prompt = 'The garden contains apple trees, a stone wall, and a small pond. ' * args.prompt_repeats + 'Summarise the garden.'
    commands = {
        'bloodrust': [args.binary, 'run', args.model, '--metal', '--context-size', '2048',
                      '--prompt', prompt, '--max-tokens', str(args.tokens), '--temp', '0', '--stats'],
        'llama-default': ['/opt/homebrew/bin/llama-cli', '-m', args.model, '-p', prompt,
                         '-n', str(args.tokens), '-c', '2048', '--temp', '0', '--repeat-penalty', '1', '-st', '--simple-io',
                         '--reasoning', 'off', '--chat-template', "{{ messages[-1]['content'] }}", '-v'],
    }
    commands['llama-tuned'] = commands['llama-default'] + ['-ngl', '99', '-b', '512', '-ub', '512', '-ctk', 'f32', '-ctv', 'f32']
    rows = []
    for iteration in range(args.runs + 1):
        for name in (list(commands) if iteration % 2 == 0 else list(reversed(commands))):
            started = time.monotonic()
            (out / f'{iteration}-{name}.started').write_text(str(started))
            run = subprocess.run(['/usr/bin/time', '-l', 'nice', *commands[name]],
                                 input='', text=True, capture_output=True, timeout=1800)
            log = run.stdout + run.stderr
            (out / f'{iteration}-{name}.log').write_text(log)
            (out / f'{iteration}-{name}.elapsed').write_text(str(time.monotonic() - started))
            run.check_returncode()
            rss = re.search(r'(\d+)\s+maximum resident set size', log)
            footprint = re.search(r'(\d+)\s+peak memory footprint', log)
            if name == 'bloodrust':
                match = re.search(r'prefill: ([\d.]+) tok/s \((\d+) tok\), decode: ([\d.]+) tok/s \((\d+) tok\)', log)
                if not match:
                    raise ValueError('missing bloodrust timing')
                prefill, prompt_n, decode, generated_n = map(float, match.groups())
                ttft = re.search(r'compute TTFT: ([\d.]+) ms', log)
                if not ttft:
                    raise ValueError('missing bloodrust TTFT')
                ttft_ms = float(ttft[1])
                gpu = re.search(r'Metal allocated: (\d+) bytes', log)
                gpu_bytes = int(gpu[1]) if gpu else None
            else:
                timings = re.findall(r'"timings":(\{[^}]+\})', log)
                if not timings:
                    raise ValueError('missing oracle timing')
                timing = json.loads(timings[-1])
                prefill, decode = timing['prompt_per_second'], timing['predicted_per_second']
                prompt_n, generated_n = timing['prompt_n'], timing['predicted_n']
                ttft_ms = timing['prompt_ms']
                gpu_bytes = None
            rows.append(dict(metal_allocated_bytes=gpu_bytes, engine=name, warmup=iteration == 0, prefill_tok_s=prefill,
                             decode_tok_s=decode, prompt_tokens=prompt_n, generated_tokens=generated_n,
                             peak_rss_bytes=int(rss[1]) if rss else None,
                             peak_phys_footprint_bytes=int(footprint[1]) if footprint else None, ttft_compute_ms=ttft_ms))
            (out / 'runs.json').write_text(json.dumps(rows, indent=2))
    counts = {(r['prompt_tokens'], r['generated_tokens']) for r in rows}
    if len(counts) != 1 or any(r['generated_tokens'] != args.tokens for r in rows):
        raise ValueError(f'not comparable: prompt/generated token counts {counts}')
    summary = {}
    for name in commands:
        samples = [r for r in rows if r['engine'] == name and not r['warmup']]
        summary[name] = {key: dict(median=statistics.median(r[key] for r in samples),
                                  minimum=min(r[key] for r in samples), maximum=max(r[key] for r in samples))
                         for key in ('prefill_tok_s', 'decode_tok_s', 'peak_rss_bytes', 'peak_phys_footprint_bytes', 'ttft_compute_ms')}
    summary['limitations'] = ['RSS does not establish full unified memory footprint.',
                              'Shared-machine contention was not inspected per restart instructions.']
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
