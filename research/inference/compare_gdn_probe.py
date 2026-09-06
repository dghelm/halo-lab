#!/usr/bin/env python3
"""Compare same-host GDNPRB01 full-logit captures; fail on any byte mismatch."""
import argparse
import hashlib
import json
import struct
from pathlib import Path


def read_capture(path):
    path = Path(path)
    size = path.stat().st_size
    if not 28 <= size <= 1100 * 1024 * 1024:
        raise ValueError(f"{path}: invalid capture size")
    data = path.read_bytes()
    if data[:8] != b"GDNPRB01":
        raise ValueError(f"{path}: invalid magic")
    vocab, tokens, batch, steps, passes = struct.unpack_from("=5I", data, 8)
    if not (0 < vocab <= 1024 * 1024 and 0 < tokens <= 16384
            and 0 < batch <= 512 and 0 < steps <= 64 and 0 < passes <= 4):
        raise ValueError(f"{path}: invalid header")
    offset = 28 + tokens * 4
    record_size = 4 * (vocab + 1)
    pass_size = record_size * (steps + 1)
    if len(data) != offset + passes * pass_size:
        raise ValueError(f"{path}: truncated capture or trailing data")
    reset_exact = all(data[offset:offset + pass_size] ==
                      data[offset + p * pass_size:offset + (p + 1) * pass_size]
                      for p in range(1, passes))
    top1 = [struct.unpack_from("=I", data, offset + n * record_size)[0]
            for n in range(passes * (steps + 1))]
    if any(token >= vocab for token in top1):
        raise ValueError(f"{path}: top1 outside vocabulary")
    return data, {
        "path": str(path.resolve()), "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data), "vocabulary": vocab, "prompt_tokens": tokens,
        "batch": batch, "decode_steps": steps, "reset_passes": passes,
        "reset_exact": reset_exact, "top1": top1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    args = parser.parse_args()
    try:
        baseline, b = read_capture(args.baseline)
        candidate, c = read_capture(args.candidate)
        metadata_equal = baseline[:28] == candidate[:28]
        prompt_end = 28 + b["prompt_tokens"] * 4
        prompts_equal = metadata_equal and baseline[28:prompt_end] == candidate[28:prompt_end]
        exact = baseline == candidate
        passed = exact and b["reset_exact"] and c["reset_exact"]
        print(json.dumps({"status": "PASS" if passed else "FAIL", "baseline": b,
                          "candidate": c, "metadata_equal": metadata_equal,
                          "prompt_tokens_equal": prompts_equal,
                          "top1_equal": metadata_equal and b["top1"] == c["top1"],
                          "full_capture_byte_equal": exact}, sort_keys=True))
        return 0 if passed else 1
    except (OSError, ValueError, struct.error) as error:
        print(json.dumps({"status": "ERROR", "error": str(error)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
