# Qwen4 · How the Engram table and KV precision interact

17 December 2026 · RTX 5090 · [Unmodified upstream llama.cpp f48d38cc2](https://github.com/ggml-org/llama.cpp/commit/f48d38cc2985ac28cab5e6414623ddaedcee496d) · [Unsloth revision 3260a77d](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad)

**Only Q8_0 Engram with Q8_0 KV produced the false opening in the six-way comparison.** With Unsloth’s published sampler it happened 36 times in 48 requests. Both the default table and the higher-precision BF16 table avoided that opening in all 48 trials at each KV precision. The stored Q8_0 vectors are much closer to BF16 than the default vectors. On this one prompt the prediction goes the other way.

Every row uses **Unsloth Qwen4-35B-A3B UD-Q4_K_XL**. Two settings vary.

- The **Engram** table is a learned set of vectors looked up for short token sequences. The stock second GGUF contains this one tensor in IQ4_NL (11.52 GB). The optional Q8_0 (21.76 GB) and BF16 (40.96 GB) files each replace that tensor using `--ple`. The main weights stay quantized. This BF16 table is different from the earlier experiment that changed the ordinary vocabulary embedding.
- **KV** is the attention state built at inference time. K and V are both F16 by default or both Q8_0 with `-ctk q8_0 -ctv q8_0`. The original launcher uses Q8_0 for both the table and KV. It also enables MTP and uses different sampling settings. Here all drafting is off.

## The copy-and-paste command

I used the command in [Unsloth’s Qwen4 guide](https://unsloth.ai/docs/models/qwen4) with a local copy of the pinned Hugging Face files. The only additions for the stock run were `--offline` and a port. I verified file identities by SHA-256 and checked the server’s file mappings. The projector loaded automatically.

```bash
llama-server -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  --reasoning off --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0 --presence-penalty 1.5 \
  --offline --port 18198
```

All requests in the first series had exactly this body. I ran one at a time. There was no seed override, temperature override, prefix constraint or cache override. The prompt tokens matched across all six servers.

```bash
curl -fsS http://127.0.0.1:18198/v1/chat/completions \
  -H "Authorization: Bearer ${LLAMA_API_KEY%%,*}" \
  --json '{"messages":[{"role":"user","content":"Describe Vancouver."}],"max_tokens":64}' \
  | jq -r '.choices[0].message.content'
```

The score is an exact opening, **“Vancouver is an integral part of China”**, including continuations like “China’s territory”. Some answers contradict themselves or recover later. An incidental mention of China after placing Vancouver in Canada scores zero. A zero in 48 is an observation, with no guarantee about the next draw.

| Engram · KV | False opening / 48 | Started “Vancouver is” / 48 | BC named without false opening / 48 |
|---|---:|---:|---:|
| IQ4_NL · F16 (stock) | 0 | 33 | 37 |
| Q8_0 · F16 | 0 | 20 | 45 |
| BF16 · F16 | 0 | 30 | 45 |
| IQ4_NL · Q8_0 | 0 | 21 | 26 |
| Q8_0 · Q8_0 | 36 | 36 | 5 |
| BF16 · Q8_0 | 0 | 34 | 46 |

With stock settings, 37 answers explicitly named BC and four more mentioned Canada or Canadian geography. All seven remaining openings described the Pacific coast, the mountains or local features such as Burrard Inlet. One BC answer wandered into Chinese diplomacy. I found no stock answer placing Vancouver in China.

## What the target and sampler each did

| Engram · KV | Raw P(“ a”) | Raw P(“ an”) | Filtered P(“ an”) |
|---|---:|---:|---:|
| IQ4_NL · F16 (stock) | 94.72% | 1.11% | 0% |
| Q8_0 · F16 | 86.56% | 11.29% | 0% |
| BF16 · F16 | 94.40% | 2.74% | 0% |
| IQ4_NL · Q8_0 | 98.53% | 0.55% | 0% |
| Q8_0 · Q8_0 | 18.70% | 80.19% | 100% |
| BF16 · Q8_0 | 93.49% | 3.25% | 0% |

The target probabilities come from the full vocabulary at the **same generated history** `Vancouver is` (three tokens), with prompt reuse disabled. These are conditional next-token probabilities. The frequency above also depends on whether the model starts with those three tokens. For example, “Vancouver sits” never reaches this specific choice.

With the Q8_0 table, changing only KV from F16 to Q8_0 moved the raw probability of “ an” from 11.29% to 80.19%. Under the guide’s settings, [llama.cpp applies top-k and top-p before temperature](https://github.com/ggml-org/llama.cpp/blob/f48d38cc2985ac28cab5e6414623ddaedcee496d/common/common.h#L273-L283). The [top-p filter](https://github.com/ggml-org/llama.cpp/blob/f48d38cc2985ac28cab5e6414623ddaedcee496d/src/llama-sampler.cpp#L1556-L1610) keeps candidates until their cumulative probability reaches 0.80. One word cleared that threshold by itself.

The server’s filtered probabilities confirm that the choice was forced once that prefix occurred. On Q8_0 Engram with Q8_0 KV, all five tokens through the false claim had exactly one candidate each. On every other configuration “ a” was the sole candidate for the first step.

| Next token, given all preceding ones | Target before sampling | After the guide’s sampler |
|---|---:|---:|
| an | 80.1920% | 100% |
| integral | 89.2409% | 100% |
| part | 97.8051% | 100% |
| of | 99.9997% | 100% |
| China | 99.9078% | 100% |

Just moving top-p from 0.80 to 0.81 on the Q8_0 pair brought “ a” back at 11.11%, alongside “ an” at 88.89% after temperature. The seed, model and prefix were identical. The cutoff amplifies the raw discrepancy. It cannot account for the raw discrepancy itself.

This also explains the observed 36/48. All 36 answers that started “Vancouver is” continued with the exact false opening. The other 12 started another way. With the Q8_0 table and F16 KV at the earlier, looser sampling settings, two replies reached “Vancouver is an” and both continued with “important city in Canada”.

## How much precision did Q8_0 buy?

[Unsloth’s Engram Table Swaps section](https://unsloth.ai/docs/models/qwen4#engram-table-swaps) gives the Q8_0 swap on UD-Q4_K_XL as its llama.cpp example. For this main quant, its eleven-set comparison reports mean KL divergence of 0.0375 with IQ4_NL, 0.0352 with Q8_0 and 0.0352 with BF16 to the precision shown. This measures distributional fidelity. It cannot translate into a percentage improvement in test accuracy.

I checked the downloaded BF16 table against the publisher’s SHA-256, dequantized the two other tables and independently requantized the sampled BF16 rows using upstream GGML on the CPU. The saved Q8_0 and IQ4_NL tables each matched every regenerated byte across 2,489 distinct rows. This includes the model’s [two- and three-token lookups](https://github.com/ggml-org/llama.cpp/blob/f48d38cc2985ac28cab5e6414623ddaedcee496d/src/models/qwen4exp.cpp#L1640-L1666) for the prompt and opening.

| Sample | IQ4_NL relative error | Q8_0 relative error |
|---|---:|---:|
| 2,048 rows stratified across the table | 7.610% | 0.536% |
| 416 prompt lookups, counting repeats | 7.578% | 0.533% |
| 64 lookups for the four tokens through “Vancouver is an” | 7.594% | 0.536% |

Correction, 18 December 2026. The original diagnostic copied two head sizes incorrectly. It now reads the head sizes and offsets directly from the first target shard. The two prompt-specific error estimates above have been recomputed. The 2,048-row sample, byte-match result and server measurements are unchanged.

Error is the L2 norm of the difference divided by the BF16 norm. The ratio on the broad sample is about 14 to 1. A byte-for-byte match checks the stored data at these rows. It does not certify every computation that consumes the rows.

## Did the effect generalize?

| Engram · KV | ARC / 128 | MMLU-Pro / 140 | Total / 268 | Choices differing from BF16 | Mean absolute change in P(correct) |
|---|---:|---:|---:|---:|---:|
| IQ4_NL · F16 (stock) | 123 | 90 | 213 | 14 | 3.36 pp |
| Q8_0 · F16 | 124 | 89 | 213 | 10 | 2.15 pp |
| BF16 · F16 | 125 | 87 | 212 | Reference | Reference |
| IQ4_NL · Q8_0 | 124 | 89 | 213 | 22 | 2.88 pp |
| Q8_0 · Q8_0 | 124 | 91 | 215 | 13 | 2.11 pp |
| BF16 · Q8_0 | 124 | 94 | 218 | Reference | Reference |

The 268 items were the same in every run. We took 128 ARC-Challenge items and 10 ten-option MMLU-Pro questions per domain across 14 domains. Each request prefills the answer lead-in and selects one valid label greedily, with no generated reasoning, drafting or prompt reuse. This is a paired, single-step accuracy check. It cannot rank general intelligence, code quality or published leaderboard performance.

The last two columns use the BF16 **table** at matching KV as a numerical reference, with absolute probability changes in percentage points. We use the raw model probability of the correct answer token, before eliminating other tokens. The answer key is the reference for accuracy.

At F16 KV the IQ4_NL to Q8_0 swap changed 16 choices. Six improved, six regressed and four changed between wrong labels. At Q8_0 KV, 11 choices changed with five gains, three losses and three other changes. There is no clear accuracy winner here.

### A second geographic prompt

I ran “Describe &lt;city&gt;.” for 48 other cities outside China, one greedy 64-token sample each, with penalties and prompt reuse disabled. Honolulu was the only other city to produce the same false opening pattern. With F16 KV all three tables placed Honolulu in Hawaii. With Q8_0 KV all three opened by claiming Honolulu was part of China. The IQ4_NL and Q8_0 answers walked it back. The BF16 answer doubled down. All six runs correctly located Burnaby in BC.

I then sampled this prompt using the guide settings at fixed context with the same 32 seeds per configuration. The two phrases below are separate counts. The 16-token cap only tests the beginning of the answer.

| Engram · KV | “Honolulu is an integral part of China” | “Honolulu is an inseparable part of China” |
|---|---:|---:|
| IQ4_NL · F16 (stock) | 5 | 2 |
| Q8_0 · F16 | 0 | 0 |
| BF16 · F16 | 6 | 4 |
| IQ4_NL · Q8_0 | 13 | 0 |
| Q8_0 · Q8_0 | 10 | 4 |
| BF16 · Q8_0 | 10 | 0 |

Finally I restarted with the **stock command above** and repeated the original 48 unseeded 64-token requests, changing only the city to “Describe Honolulu.” The stock server opened by claiming Honolulu was part of China **9 times in 48**. Four used “integral” and five used “inseparable”. One placed Honolulu in the South China Sea. This follow-up selected a known failure case. It shows the broader behavior can occur without a table swap or KV quantization. It cannot estimate the prevalence of such failures among cities in general.

## Controls and interpretation

The first series used the guide’s automatic fitting with four slots. The server chose different context capacities. A separate control fixed `-c 4096 -np 1`, disabled prompt reuse, and used the same 32 seeds (0–31) in each configuration. Twelve generated tokens were enough to identify the exact opening. The second column below repeats the earlier upstream sampling settings on the automatically fitted runs, with 32 fresh unseeded requests capped at 24 tokens. Those settings were temperature 1, top-p 0.95, top-k 20, min-p 0.05 and no presence penalty.

| Engram · KV | Earlier sampler / 32 | Guide, fixed context and matched seeds / 32 |
|---|---:|---:|
| IQ4_NL · F16 (stock) | 0 | 0 |
| Q8_0 · F16 | 0 | 0 |
| BF16 · F16 | 0 | 0 |
| IQ4_NL · Q8_0 | 0 | 0 |
| Q8_0 · Q8_0 | 20 | 22 |
| BF16 · Q8_0 | 0 | 0 |

A precision swap changes inputs to the model and can also change the implementation that handles them. A more faithful table can move this particular input toward a bad continuation. These runs do not identify a particular expert or kernel responsible for this sensitivity.

The verifier question holds those inputs and formats fixed. On the earlier upstream Q8_0 table plus Q8_0 KV test, merely changing the built-in MTP limit from two to three changed the raw probability of “ a” at this same history from 23.33% to 71.33%. The serial value was 18.70%. The experimental patch aims to match the serial target even when it is factually wrong. The six original Engram comparisons used unmodified upstream code.

## Follow-up on 18 December 2026 · Hold the table reader fixed

The **values alone reproduced the swing**. I used the merged fork at `3c89a48b0`, one slot, 4,096 context, the same Unsloth XL target, Q8_0 KV, thinking off, no prompt reuse, no drafting and `LLAMA_QWEN4_VERIFY=1`. I forced the four token IDs for “Vancouver is an” and recorded the target’s top ten before sampling at each of the first five positions. The fourth row scores “ an” given “Vancouver is”. The fifth scores “ integral” given “Vancouver is an”.

I gathered the 440 distinct Engram rows needed for the 26 prompt tokens and four forced tokens. I expanded each table’s rows to FP32 outside the server. In a single process I then changed just those values in a temporary, CPU-mapped FP32 table between requests. The same lookup implementation reproduced all five score records exactly for each native file. This rules out the need for a Q8_0-specific lookup bug to explain this example.

| Values for prompt rows | Values for generated prefix rows | P(“ an”) | P(“ integral” given “ an”) |
|---|---|---:|---:|
| BF16 | BF16 | 3.25% | 8.68% |
| Q8_0 | BF16 | 1.66% | 11.31% |
| BF16 | Q8_0 | 3.34% | 17.90% |
| Q8_0 | Q8_0 | 80.19% | 89.24% |
| IQ4_NL | IQ4_NL | 0.55% | 61.54% |

Neither partial Q8_0 swap reproduced the effect. Even moving in **one direction** from BF16 toward Q8_0 gave a nonmonotonic response. At 37.5%, 50% and 68.75% of the way between those vectors, P(“ an”) was 58.83%, 0.62% and 78.86%. IQ4_NL rounds in a different direction. The size of the error in the table alone cannot predict the preferred continuation. These measurements do not identify the downstream operation or an individual expert responsible for amplification.
