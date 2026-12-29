#!/usr/bin/env python3
"""Compare little-endian f32 logit files with an explicit absolute tolerance."""
import argparse
import json
import math
from pathlib import Path
import struct


def compare(actual, expected, tolerance):
    if not actual or len(actual) != len(expected):
        raise ValueError('logit vectors must be nonempty and equal length')
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('invalid tolerance')
    if not all(math.isfinite(x) for x in actual + expected):
        raise ValueError('nonfinite logits')
    errors = [abs(a - b) for a, b in zip(actual, expected)]
    worst = max(range(len(errors)), key=errors.__getitem__)
    return dict(passed=errors[worst] <= tolerance, tolerance=tolerance,
                count=len(errors), max_absolute_error=errors[worst],
                rms_error=math.sqrt(sum(x * x for x in errors) / len(errors)),
                worst_index=worst, actual=actual[worst], expected=expected[worst])


def read(path):
    data = Path(path).read_bytes()
    if len(data) % 4:
        raise ValueError('truncated f32 logit file')
    return list(struct.unpack('<' + 'f' * (len(data) // 4), data))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('actual')
    p.add_argument('expected')
    p.add_argument('--tolerance', required=True, type=float)
    args = p.parse_args()
    result = compare(read(args.actual), read(args.expected), args.tolerance)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
