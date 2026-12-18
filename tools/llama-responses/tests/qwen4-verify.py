"""Local Qwen4 single-slot regression for short verification batches.

Start the server once without speculation and once with it. Use --record
for the first run and --compare for the second, pointing at the same file.
See ../docs/qwen4-vancouver-invariance.md for the tested configuration.
"""

import argparse
import http.client
import json
import math
import os
from pathlib import Path

VANCOUVER = "Describe Vancouver."
PREFIX = [53, 19847, 369, 449, 24302, 919, 314, 5440]


def cases():
    yield "plain", VANCOUVER, 26, [], 192
    yield "an", VANCOUVER, 26, PREFIX[:4], 32
    # Put the last forced input at the given zero-based position. Each line
    # of filler costs ten tokens under this tokenizer and chat template.
    for position in (255, 511, 1024, 2048, 2051, 3200):
        size = position - 7
        lines, remainder = divmod(size - 28, 10)
        filler = "Log entry. Event completed. Region unknown.\n" * lines
        prompt = filler + " x" * (remainder + 1) + "\n" + VANCOUVER
        yield f"pos{position}", prompt, size, PREFIX, 24


def call(port, path, body):
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("LLAMA_API_KEY"):
        headers["Authorization"] = "Bearer " + key.split(",")[0]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        conn.request("POST", path, json.dumps(body), headers)
        response = conn.getresponse()
        raw = response.read()
        if response.status != 200:
            raise RuntimeError((response.status, raw[:500]))
        return json.loads(raw)
    finally:
        conn.close()


def capture(args):
    results = {}
    for name, text, size, forced, cap in cases():
        chat = dict(messages=[dict(role="user", content=text)],
                    chat_template_kwargs=dict(enable_thinking=False))
        template = call(args.port, "/apply-template", chat)["prompt"]
        tokens = call(args.port, "/tokenize", dict(content=template, add_special=True, parse_special=True))["tokens"]
        if len(tokens) != size:
            raise ValueError(f"{name} expected {size} input tokens, saw {len(tokens)}")
        body = dict(chat, model=args.model, temperature=0, seed=9876, cache_prompt=False,
                    top_p=0.95, top_k=20, min_p=0, max_tokens=cap, logprobs=True,
                    top_logprobs=10, post_sampling_probs=False)
        if forced:
            body["grammar"] = "root ::= " + " ".join(f"<[{i}]>" for i in forced) + " <[0-248319]>*"
        result = call(args.port, "/v1/chat/completions", body)
        timing = result["timings"]
        choice = result["choices"][0]
        rows = choice["logprobs"]["content"]
        ids = [r["id"] for r in rows]
        if timing["cache_n"] or timing["prompt_n"] != size or timing["predicted_n"] != len(ids):
            raise ValueError(f"{name} prompt, cache or output count mismatch {timing}")
        if bool(timing.get("draft_n", 0)) != bool(args.compare):
            raise ValueError(f"{name} unexpected speculation status")
        if ids[:len(forced)] != forced or len(ids) <= max(len(forced), 3):
            raise ValueError(f"{name} incomplete prefix or missing decision row")
        if any(len(r["top_logprobs"]) != 10 for r in rows):
            raise ValueError(f"{name} incomplete pre-sampling scores")
        results[name] = dict(prompt=tokens, request=body, message=choice["message"],
                             finish=choice["finish_reason"], scores=rows)
        decision = rows[len(forced)] if forced else rows[3]
        top = [(t["token"], round(math.exp(t["logprob"]), 6)) for t in decision["top_logprobs"][:2]]
        print(name, len(ids), top)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18195)
    parser.add_argument("--model", default="qwen4-35b-a3b-local")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", type=Path)
    mode.add_argument("--compare", type=Path)
    args = parser.parse_args()
    rows = capture(args)
    if args.record:
        with args.record.open("x") as out:
            json.dump(rows, out)
        return
    reference = json.loads(args.compare.read_text())
    if rows != reference:
        for name, row in rows.items():
            if row != reference[name]:
                pairs = zip(row["scores"], reference[name]["scores"])
                first = next((i for i, (a, b) in enumerate(pairs, 1) if a != b), "length or metadata")
                print(name, "first disagreement", first)
        raise SystemExit(1)
    print(f"Matched {len(rows)} messages and {sum(len(r['scores']) for r in rows.values())} score records")


if __name__ == "__main__":
    main()
