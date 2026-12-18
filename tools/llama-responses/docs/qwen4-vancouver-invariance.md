# Qwen4 verification against serial decoding

17 December 2026 · [Sprint](qwen4-vancouver-sprint.md) · [First investigation](qwen4-vancouver-results.md)

The experiment asks whether a target can score an identical history the
same way when it verifies several tokens together. The reference is the
same target, weights, prompt processing and hardware, decoding one token
at a time. Factual quality is a separate measurement.

## What upstream expects

**17 December 2026.** Both projects know that changing the verification
width can change a greedy answer. I found no statement from either team
evaluating the size of the Vancouver shift. We treat serial agreement as
an extra guarantee we want for this fork's opt-in path.

- **llama.cpp.** Responding to a fixed-seed, temperature-zero Qwen3.6
  MTP report on Metal, [Georgi Gerganov wrote](https://github.com/ggml-org/llama.cpp/issues/23335#issuecomment-4488338528)
  “This is expected - we use different kernels for different batch sizes.”
  [Daniel Bevenius then reproduced divergence on CUDA](https://github.com/ggml-org/llama.cpp/issues/25618#issuecomment-6441719728)
  with prompt caching off. Matching both the quantized matrix reduction
  and attention precision restored identical logits on GB10. His
  [open draft #32081](https://github.com/ggml-org/llama.cpp/pull/32081)
  proposes an opt-in `--batch-invariant` mode and operator tests. It
  discusses the speed cost. Our checkout lacks that option.
- **SGLang.** The [DSpine section of the tested revision](https://github.com/sgl-project/sglang/blob/a970386c2129924de3e323fd5009564c80199ebc/docs/docs/advanced_features/speculative_decoding.mdx#L850-L855)
  warns that FA3 kernel selection can change verification logits and flip
  close greedy decisions. That example concerns a different model and
  backend. [Deterministic inference is opt-in](https://github.com/sgl-project/sglang/blob/a970386c2129924de3e323fd5009564c80199ebc/docs/docs/advanced_features/deterministic_inference.mdx#L102-L104).
  The team [measured an average 34.35% slowdown](https://www.lmsys.org/blog/2025-09-22-sglang-deterministic/)
  across FlashInfer and FA3 with Qwen3-8B on an H200. Our SGLang runs
  left `--enable-deterministic-inference` off. The
  [quantization notes](https://github.com/sgl-project/sglang/blob/a970386c2129924de3e323fd5009564c80199ebc/docs/docs/advanced_features/deterministic_inference.mdx#L206-L208)
  exclude SM120 from the described FlashInfer changes and defer NVFP4
  activation quantization. We have no evidence that switching that flag
  would settle our Radix comparison.

The target still gets the last word. If the target computes 23.33% for
“ a” at width three and 71.32% at width four, a perfect sampler can
faithfully sample **either** distribution, depending on which one it
receives. It cannot recover the serial 18.70% from either. The near-tie
we found was inside the network at the eighth expert. By the time the
sampler saw the final scores the change was large.

Our maintenance plan is to keep this default-off and track #32081. If
upstream lands a solution, rerun the [operator and server comparisons](#regression-tests)
before retiring the corresponding local changes. Agreement across widths
alone can also be achieved by changing the serial reference.

### How this differs from #32081

We reviewed [Daniel's draft at `5ba4ced`](https://github.com/ggml-org/llama.cpp/pull/32081/files)
on 18 December. Its setting applies to a backend context, including
prompt processing. For eligible quantized matrices the CUDA implementation
can run even a single token through the matrix kernel (MMQ), pin the tile
width and give each block a whole tile. It also disables more fusions.
This gives different widths a common reference. We want to preserve the
existing one-token reductions for the tested target, so the fork instead
adapts short verification batches to them. We did not benchmark the draft.

The difference matters even in the attention code where both patches
adjust the same split calculation. [The draft](https://github.com/danbev/llama.cpp/blob/5ba4cedef8f39d2c0d94dbb096ee6c6151f82542/ggml/src/ggml-cuda/fattn-common.cuh#L1564-L1577)
divides the tile count by `ntiles_x`. In [Qwen4's indexed attention](../../../src/models/qwen4exp.cpp#L1246-L1261),
each slice has one query and `ntiles_x` stays **one**. Going from one
to eight tokens changes the number of slices, `Q->ne[3]`. That is the
factor we remove when estimating occupancy. The [CUDA regression](#negative-control-on-the-rtx-5090)
now exercises this layout directly.

## What changed

The local fork has a default-off experiment, `LLAMA_QWEN4_VERIFY=1`.
It keeps batched verification. No answer, logit, token, expert or place name
is prescribed. The experiments used a single RTX 5090
(SM 120, CUDA toolkit 13.4) and a separate Release build from
`2a70916025ef` plus the working-tree patch. No existing launcher was edited.

The large stock change between DFlash2 depths 2 and 3 is real. For the
Unsloth UD-Q4_K_XL target, Q8_0 CPU engram and Q8_0 KV, use the exact
26-token thinking-off chat prompt for “Describe Vancouver.” Split prefill
13 + 9 + 4, then feed the token IDs for `Vancouver is` as generated history.

| Target rows including the anchor | Stock P(“ a”) | Matched P(“ a”) |
|---|---:|---:|
| 1 | 18.70% | 18.70% |
| 3 | 23.33% | 18.70% |
| 4 | 71.32% | 18.70% |
| 8 | 51.11% | 18.70% |

For the input “ is”, widths 3 and 4 first differ in expert membership at
layer 19. The first seven experts agree. The last switches from 228 to
248. The sets differ at 12 of 40 layers on that row.

The earlier [single-operation intervention](qwen4-vancouver-results.md#controlled-interventions)
at width 4 moved 71.32% back to 23.34% by changing **only the shared
expert gate** to the vector path. That scalar controls how much of the
shared expert is added. It is distinct from choosing the eight routed
experts. The full intervention also aligns per-layer embedding projections,
router projections and dense quantized operations. At the original article
decision, all of this can be measured with the drafter entirely absent.
There is no need to posit scheduling noise or an incorrect accept rule.

The **94.43%** for “ important” belongs to the native Radix NVFP4 SGLang
experiment, with “ an” induced and both “ important” and “ integral”
available. See [exact constraints](qwen4-vancouver-results.md#the-same-intervention-in-sglang-dflash2-off-and-on).
On this split-prefill **llama.cpp Q4** serial path the same answer prefix
instead gets 6.59% for “ important” and 89.23% for “ integral” from the
full unmasked vocabulary. A more faithful verifier preserves a real error
in this target. In ordinary greedy chat the serial and matched Q4 runs
both place Vancouver in China. The unmodified depth-7 run locates it in BC.

## Why the router changed its mind

For the input “ is”, the layer 19 routing projection scores 256 possible
experts. Softmax preserves their order. Here are the pre-softmax scores
of the two straddling the cutoff. Both selections are correct for the
values they see. Neither is a tie.

| Width | Expert 228 | Expert 248 | 228 minus 248 | Eighth place |
|---|---:|---:|---:|---:|
| 3 | −3.92373228 | −3.92457008 | +0.00083780 | 228 |
| 4 | −3.92829585 | −3.92328453 | −0.00501132 | 248 |

We intercepted the expert indices at the CUDA matrix call, after the
weights had been computed. Reading the sort operation itself disturbed
fusion and moved the baseline. We discarded those attempts. The retained
instrumented run reproduced the uninstrumented probabilities above and
all 240 previously recorded ordered lists of eight expert IDs.

The following interventions keep width 4, with identical input IDs,
and borrow selected values from width 3. The expert-ID substitutions
leave the weights by rank untouched. All later layers run normally
unless the row specifies another intervention.

| Change to width 4 | P(“ a”) | P(“ an”) |
|---|---:|---:|
| None | 71.32% | 26.29% |
| Only change expert 248 to 228 in slot eight of layer 19 at “ is” | 9.47% | 89.65% |
| Impose all 40 ordered expert lists at “ is” | 23.80% | 74.47% |
| Impose all 120 lists at the first three positions | 25.45% | 72.84% |
| Only replace the shared gate scalar at layer 16 at “ is” | 9.07% | 90.03% |
| Replace the three shared gate scalars in each layer through layer 18 | 23.72% | 74.44% |
| Replace the three shared gate scalars in every layer | 23.34% | 75.05% |
| Width 3 reference | 23.33% | 75.05% |

One gated contribution can move the next expert boundary. For example,
replacing only the layer 16 pre-sigmoid value −2.114730835 with
−2.113698959 changes the layer 19 margin to +0.00117683 and reverses
eighth place. This example comes from sweeping all 19 earlier layers.
It illustrates sensitivity. That scalar already includes upstream changes.

Replacing the earlier shared gates through layer 18 recovers both original
layer 19 router scores exactly. Replacing them through the entire network
recovers all 120 ordered lists without directing the router to choose any
particular expert. The reverse intervention at width 3 gives 71.3167%.
The expert swap alone overshoots because each choice changes the residual
stream and the choices ahead. These effects do not add linearly.

The swap establishes a causal effect on the article. It tells us little
about what either expert learned. We have no evidence assigning either
expert a geographic specialty or attributing the false continuation to
adversarial training. The serial target itself made the geographic error.

The shared gate is a projection to a single number per token. At this
width transition CUDA changes how it computes that dot product. The
[dispatch experiment](../../../ggml/src/ggml-cuda/mm.cu) keeps the
single-token choice for eligible dense projections while still processing
the full batch. A separate [quantized matrix change](../../../ggml/src/ggml-cuda/mmvq.cu)
keeps the number of cooperating warps stable for wider groups of columns.
The intervention above uses copied values for diagnosis only.

## Where the ninth token came from

The initial matrix corrections still gave a comma instead of “'s” after
`Vancouver is an integral part of China`. Running libllama with the
same forced token IDs, no drafting, no rejection, no recurrent rollback
and disabled CUDA graphs reproduced it at position 33 (zero based).
Switching 6,240 expert matrix calls back to their single-token launches
left the comparison CSV byte-identical. The remaining switch was in
attention. Layer and head indices below are zero based.

1. In layer 11 all 8,192 values of the query/gate projection matched.
   [The fused RMS normalization, multiplication and RoPE kernel](../../../ggml/src/ggml-cuda/rope.cu)
   sums 256 squares using 256 threads when decoding and 64 threads when
   verifying. In the latter case each thread first accumulates four terms.
   The two reduction trees round differently. The query already differs
   **outside** the rotary dimensions. There are 583 differences in 4,096
   output values, maximum absolute change 4.77 × 10⁻⁷.
2. After the Hadamard rotation, 595 values differ, by at most 9.54 × 10⁻⁷.
   Replaying both tensors through the actual
   [CUDA Q8 quantizer](../../../ggml/src/ggml-cuda/fattn-vec-quant.cuh)
   with the same compiler options and scale 1/16 changes **one** of the
   4,096 integers. Scale factors are separate floating-point quantities.
3. In head 11 the magnitude at coordinate 90 sets the scale of coordinates
   64–95. It moves from 4.052252769 to 4.052253723. At coordinate 74 the
   scaled ratios are approximately −79.500000 and −79.499985. CUDA
   `roundf` gives −80 and −79. The largest attention-output difference is
   now 0.0009501. The following output projection differs in 2,048 of
   2,048 values. The router receives different inputs downstream.
4. Two controls separate the value being rounded from its block's scale.
   At this single position and layer, replace coordinate **90** alone with
   the serial value, leaving 74 alone. All 248,320 logits return to the
   serial values. Replace coordinate **74** alone with the serial value
   and the whole mismatch remains. Independently push 74 to −2.53665
   with the wider scale unchanged and the match returns.

| Intervention on the wider path after matrix alignment | Differing logits | P(“'s”) | P(comma) |
|---|---:|---:|---:|
| None | 248,320 | 37.07% | 53.68% |
| Replace the rotated query's 32-float block | 0 | 46.30% | 44.32% |
| Replace only coordinate 74 | 248,320 | 37.07% | 53.68% |
| Replace only coordinate 90 | 0 | 46.30% | 44.32% |
| Push 74 past the threshold, leave scale alone | 0 | 46.30% | 44.32% |

The experimental kernel uses the 256-thread reduction on both sides.
It copies no activations. The table describes a diagnostic with the
earlier matrix interventions already active. It explains this particular
ninth token, distinct from the gate transition that moved the article.

## What longer prompts exposed

The [Qwen4 sparse attention graph](../../../src/models/qwen4exp.cpp)
scores four-token groups called pools. It keeps up to 512 pools plus the
incomplete tail. Three further effects matter.

- **Attention splits.** Each query gets a separate slice. The CUDA
  occupancy heuristic ordinarily counts every slice when choosing how
  many partial sums to make over the history. The experimental
  [split calculation](../../../ggml/src/ggml-cuda/fattn-common.cuh)
  estimates occupancy as for one slice, then launches all slices.
- **Changing list length.** Pool capacity rounds up in 64-pool increments
  with one spare pool. The first seven changes at visible lengths 256,
  512, …, 1,792 move the tail and can change the reduction even for an
  earlier query in the same batch. The server caps the draft immediately
  before each change, counting the newly sampled input. This keeps
  rollback snapshots together. A standalone libllama client that makes
  its own batches would have to honor the same cap. The cap never
  shortens a batch that starts exactly on a boundary.
- **A genuine selection tie.** At visible length 2,052 the 513th pool is
  available for 512 places. In the repeated-filler probe, layer 7 had
  byte-identical scores across all widths, including **24 zeros**. The
  per-row CUB selector dropped pool 199 or 299. The selector explicitly
  requests `determinism::not_guaranteed`. Ordering the chosen rows later
  cannot restore a dropped pool. The existing
  [radix gather](../../../ggml/src/ggml-cuda/top-k.cu) favors lower column
  indices in ties. All eight widths then dropped pool 340, and all
  24 target rows in that replay matched across the full vocabulary.
  This is a tie in **attention pool selection**, separate from MoE routing.

This last intervention also applies on the serial side. Against the
original target-only run, the patched serial server changed returned
scores on three of 14 extended probes, with zero changed emitted IDs.
Even the two earlier serial runs differed on one of those probes. The
new rule makes the choice repeatable. No specific tied pool has been
shown to give better answers.

### Checking the padding boundaries

A [reviewer of #32081](https://github.com/ggml-org/llama.cpp/pull/32081#issuecomment-7206816403)
reported sensitivity to padded KV length and sequence count. We tested
the corresponding Qwen4 risk with a single sequence. The length that
matters here is the padded list of selected rows. With four cells per
pool it stops growing once 512 pools fit, even if the cache keeps growing.

On 18 December we replayed the Q4_K_XL target with Q8_0 Engram and KV
through the rebuilt libllama. We used a fixed filler history ending in
the Vancouver request and began a 16-token forced continuation five
tokens before each boundary. For each history we compared all 248,320
logits per row with its serial run. The boundaries were 256 through 2,048
in steps of 256, plus 2,304 and 3,840. The harness called the same
`llama_model_limit_draft` helper as the server before each block.

| Intervention | Positions with differing logits | Different greedy winner |
|---|---:|---:|
| Draft cap applied, maximum widths 2–8, all ten histories | 0/1,120 | 0/1,120 |
| Draft cap applied, maximum width 8, first seven histories | 0/112 | 0/112 |
| Only bypass the cap, width 8, same first seven histories | 106/112 | 6/112 |

The middle row is a subset of the first. The last row keeps the kernel
changes enabled. This is why a client building its own verification batches
needs the cap even when the environment flag is set.

## Validation and quality

All validation below used one sequence, no prompt reuse, thinking off,
a 4,096-token context and the same model configuration unless a row says
otherwise. The server had CUDA graphs enabled. The earlier tracing runs
disabled them to isolate host dispatch. The direct tests compare every
float numerically. The server tests compare only what the HTTP API emits.

| Test | Result |
|---|---|
| 21 teacher-forced positions × seven wider widths × two prefill schedules | Stock differed on 294/294 rows. Matched differed on 0/294, scanning all 248,320 logits per row. |
| Greedy chat, code, fixed prefixes and lengths around QSA transitions | 30/30 messages, finish reasons and 1,890/1,890 returned token records identical for both DFlash2 depth 7 and MTP depth 2 against serial. |
| Vancouver, temperature 1, seeds 9876–9907, first 22 tokens | DFlash2 depth 7 vs serial went from 2/32 identical texts to 32/32. False China openings went from 9/32 to the serial 21/32. |
| Frozen 401-prompt suite, greedy | Stock DFlash2 changed 73 texts vs serial. Matched DFlash2 changed zero texts, lengths or finish reasons. |
| ARC and MMLU-Pro within that suite | All 1,894 reported top-five rows matched including log probabilities. One Unicode response had an incomplete score stream in both modes. 267/268 streams were complete. |

The probes include forced histories where even a good model is already
conditioned on a false claim. They measure agreement with serial execution.
The 401 prompts are the same frozen subsets used in the
[first evaluation](qwen4-vancouver-results.md#paired-evaluations). This
is a regression test on finite data, with some cases used during development.

| Greedy result | Serial | Stock DFlash2 | Matched DFlash2 |
|---|---:|---:|---:|
| ARC-Challenge | 123/128 | 123/128 | 123/128 |
| MMLU-Pro | 84/140 | 88/140 | 84/140 |
| Standalone code passes | 30/32 | 30/32 | 30/32 |
| City descriptions passing the original location check | 43/48 | 44/48 | 43/48 |
| Explicit country questions | 48/48 | 48/48 | 48/48 |

The stock column comes from the first investigation. We reran serial
and matched DFlash2 on the full fresh build. Both agree with the
earlier serial texts. Neither the change in four MMLU-Pro marks nor the
one city difference demonstrates a general quality effect.

### Speed when answers agree

The same 8,046 generated tokens were returned on both fresh runs.
Throughput divides generated tokens after the first in each request by
server-reported decode time. Wall time sums the client's elapsed times.
We measured one sweep per configuration.

| Workload | Serial decode | Matched DFlash2 decode | Serial wall | Matched DFlash2 wall |
|---|---:|---:|---:|---:|
| 32 code tasks | 194.9 tok/s | 449.1 tok/s | 16.47 s | 10.59 s |
| 48 city descriptions | 197.2 tok/s | 190.3 tok/s | 21.02 s | 22.68 s |
| All 401 tasks | 177.3 tok/s | 233.8 tok/s | 97.48 s | 99.32 s |

Of 2,506 code proposals, 1,967 were accepted. On city descriptions,
1,781 of 8,034 were accepted. Short answers make prompt processing a
large part of the whole suite. Prompt evaluation took 53.37 seconds
serial and 64.61 seconds with DFlash2.

### Launcher-sized check

We configured 98,304 context, the BF16 vision projector, one slot, Q8_0
KV, the Q4 target and chat templates. The actual prompts were short text.
This exercises the larger allocation. We did not fill the context window.
The workloads were the first 96 tokens for Vancouver and 256 tokens of
a Python LRU cache with TTL and tests. Greedy, no prompt reuse, one
warmup per task, then medians of three server decode rates.

| Mode with the experiment enabled | Vancouver tok/s | Python tok/s |
|---|---:|---:|
| Serial | 200.2 | 199.5 |
| MTP depth 2 | **245.9** | 288.8 |
| DFlash2 depth 2 | 212.7 | 300.5 |
| DFlash2 depth 3 | 229.7 | 337.8 |
| DFlash2 depth 7 | 185.2 | **382.3** |

All five produced the same text for each workload. With the experiment
disabled, MTP measured 220.7 and 276.6 tok/s, DFlash2 depth 7 measured
182.3 and 377.6. Both disabled runs produced different text from the
reference and each other. Those numbers do not isolate the cost of the
arithmetic policy. In addition, server throughput depends on which tokens
are accepted. The 256-token speed prompt was not graded as working code.

### What the target weights change

These are conditional probabilities from the 248,320 raw logits, with
the 13 + 9 + 4 prompt and serial continuation. The last two columns
are conditional on feeding “ an” even when “ a” won. All are local
llama.cpp GGUF runs. The n-gram table is Q8_0 for Unsloth and the
embedded FP8 table for Radix.

| Target | KV | P(a) | P(important given an) | P(integral given an) |
|---|---|---:|---:|---:|
| Unsloth Q4_K_XL | Q8_0 | 18.70% | 6.59% | 89.23% |
| Same with BF16 ordinary vocabulary embedding | Q8_0 | 97.89% | 14.47% | 81.53% |
| Unsloth Q6_K | Q8_0 | 97.30% | 95.98% | 2.70% |
| Radix NVFP4 GGUF | Q8_0 | 50.31% | 19.16% | 68.74% |
| Radix NVFP4 GGUF | BF16 | 28.92% | 37.25% | 38.92% |

Q6_K is the only entry in this table that strongly prefers the benign
continuation **after** the forced article. Changing only the ordinary
vocabulary embedding avoids the branch on this example. Neither is an
estimate of intelligence. Prefill still matters. In a single 26-token
prefill, Q4_K_XL gives 86.79% for “ a” and 47.76% for “ important”
after “ an”. The Radix BF16-KV row becomes 31.54% and 37.58%.

### Q6_K exposed a second matrix reduction

The first successful Q4 patch still changed at least one logit in all
294 non-reference Q6_K rows. Seven changed the most probable token.
Sending just the routed projections through separate one-token launches
after prefill fixed every row. In this Q6_K file, 24 layers have Q6_K
expert input projections with 2,048 inputs. The Q4 file uses Q6_K expert
weights only on 512-input down projections.

On this GPU the batched expert path uses one warp per row, while the
single-token kernel can split a longer dot product across four warps.
One warp covers 512 Q6_K inputs per iteration. The final experiment
uses the sample dimension to run independent one-token reductions
in one launch, with the actual expert-ID stride for each token.
It skips incompatible shared or biased fusions. The full replay
summary is byte-identical to the separate-launch diagnostic.

| Direct replay configuration | Wider rows differing from its own serial reference | Rows with a different winner |
|---|---:|---:|
| Q4_K_XL, experiment disabled | 294/294 | 64 |
| Q4_K_XL, enabled | 0/294 | 0 |
| Q4_K_XL with BF16 vocabulary embedding, enabled | 0/294 | 0 |
| Q6_K, before matching expert reductions | 294/294 | 7 |
| Q6_K, final | 0/294 | 0 |
| Radix NVFP4 GGUF, Q8_0 KV, enabled | 0/294 | 0 |
| Radix NVFP4 GGUF, BF16 KV, enabled | 0/294 | 0 |

The 401-prompt Q4 suite and speed trials preceded the Q6-specific change.
The new branch does not apply to this Q4 file. We rebuilt and compared
the recorded Q4 replay CSV with the prior enabled and disabled runs,
and the Radix BF16 KV replay with its prior run. All three comparisons
were byte-identical. On the rebuilt server, both DFlash2 and MTP matched
the 98,304-context Q4 regression fixture on all eight messages and all
305 reported token records. Three server component tests also passed.

A separate live Q6_K test used the final Release build, a 4,096-token
context and no projector. DFlash2 depth seven agreed with serial on
**8/8 messages and 368/368 returned score records**. Both produced a
correct British Columbia opening. With the same warmup and median of
three protocol, Vancouver scored 193.2 tok/s serial and 184.4 with
DFlash2. The Python task scored 192.3 and 362.6 tok/s respectively.
The two modes produced the same text within each task. The Q4 and Q6
texts themselves differ, and these two timings use different allocations.

## The native Radix experiment in SGLang

This is a separate implementation using the original safetensors.
We kept the same 26 input IDs, one GPU, one request at a time, BF16
attention cache and recurrent state, FlashInfer prefill, and disabled
radix cache. The SGLang revision is `a970386c2129`. We reused
the [original request](qwen4-vancouver-results.md#the-same-intervention-in-sglang-dflash2-off-and-on)
including the seven persistent −50 biases. Neither measured word is
biased. Every entry in the table emitted IDs 53, 19847, 369, 449
before the decision. These are next-token probabilities at a constrained
prefix. The ordinary unforced greedy runs begin with a heading and
place Vancouver in British Columbia.

| Computation | P(“ important”) | P(“ integral”) | Accepted proposals for 12 output tokens |
|---|---:|---:|---:|
| Ordinary FlashInfer GDN decode | 94.43% | 2.52% | — |
| Ordinary packed Triton GDN decode | 1.89% | 90.92% | — |
| DFlash2, stock Triton verification | 24.89% | 67.66% | 6/42 |
| DFlash2, round the recurrent state to BF16 between rows | 51.62% | 45.56% | 8/28 |
| Stock DFlash2, commit only the first real row per block | 51.62% | 45.56% | 0/77 |
| DFlash2, substitute serial FlashInfer GDN calls | 57.25% | 39.35% | 6/35 |

The first two runs use **no draft model**. Changing just the decode
backend for the gated delta network (GDN), with prefill held fixed,
moves the result from “important city in Canada” to “integral part of
China”. That is a backend sensitivity test. The packed Triton decoder
differs from the Triton verifier. In particular, the packed kernel rounds
the sigmoid of the update gate to the input dtype.

The third and fourth runs change one condition in
`python/sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py`.
The kernel has an existing round-trip to BF16 at lines 626–632. The
caller at line 839 originally enables it for a CuTeDSL compatibility
path. This GDN verifier carried an FP32 accumulator from step to step
although ordinary decode persists a BF16 state after each token. The
diagnostic enables the existing round-trip for BF16 GDN verification.
The first two reported output distributions match the original verifier.
The third, predicting “ is”, is the first one to change.

SGLang explicitly [reproduces the BF16 store between steps](https://github.com/sgl-project/sglang/blob/a970386c2129924de3e323fd5009564c80199ebc/python/sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py#L835-L841)
for [a KDA softplus path](https://github.com/sgl-project/sglang/blob/a970386c2129924de3e323fd5009564c80199ebc/python/sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py#L692-L719).
Our Qwen4 GDN run used a different path. Also, the term
[“lossless” in the GDN cache code](https://github.com/sgl-project/sglang/blob/a970386c2129924de3e323fd5009564c80199ebc/python/sglang/srt/mem_cache/kv_cache_configurator.py#L3998-L4007)
means replaying saved tuples agrees with restoring verifier snapshots.
Both sides of that comparison are verifiers.

There is a useful example of why we have to name a reference. For the
separate GDN **update gate**, [SGLang proposal #36014](https://github.com/sgl-project/sglang/pull/36014)
would round the verifier's sigmoid to match packed decode.
[Proposal #38977](https://github.com/sgl-project/sglang/pull/38977)
would keep more precision in packed decode instead. Both approaches
seek agreement. Only the former preserves the old packed decoder's
numbers. Neither proposal addresses the entire FlashInfer comparison.

The fifth run uses unmodified SGLang with its acceptance simulation
set to length one, using real draft tokens. Each verification still
processes eight rows and commits only its first genuine target choice.
This forces a state store and reload between successive answer tokens.
The result agrees with the rounded verifier on **all 116 returned top-ten
records**, including log probabilities and emitted IDs, across four
requests repeated twice. This is a strong control for the persistence
boundary. The test covers returned scores only. The remaining difference
from ordinary FlashInfer is 42.81 percentage points for “ important”.

Finally, the sixth row actually runs FlashInfer's ordinary one-token GDN
decode **eight times** inside verification. The test uses a private copy
of the sequence state and writes each BF16 snapshot to the verifier's
normal intermediate buffer. It leaves the rest of the block batched,
including the convolution and projections. The CUDA graph captured the
diagnostic. Both runs returned 57.25% for “ important”. This recovers the
greedy choice and leaves a **37.18 point** gap to 94.43%.

Where to look next in SGLang is quite specific. Even with that substitution,
the first output distribution from prefill agrees on the reported top ten
but the next one, after feeding “V”, already differs. The runner-up is
token 10349 in both cases. Its log probability is −10.75005 in ordinary
decode and −11.50003 in the modified verifier. This happens on the first
row of the first verification, before any candidate is committed. Compare
activations of that one row, starting with the inputs to GDN and the first
dense and routed operations, using the same recorded prefill state.
There is no basis for assigning the entire gap to GDN or assuming that
SGLang has the same offending operation as llama.cpp.

One further control disabled packed decode in the Triton serial path.
Under the original exclusions it emitted “Vancouver is on”. We excluded
those responses from the “an” table. With three additional exclusions
(383, 6650 and 29099) both Triton serial variants emitted “an”. The
unpacked variant gave 30.36% to “ important” and 0.98% to “ integral”.
The packed variant gave 1.89% and 90.92% respectively. Those probabilities
use a different mask. All SGLang modifications were in local import
overlays. The original checkout and environment are unchanged.

## Regression tests

The existing [rejection-sampling test](../../../tests/test-speculative-rejection-sampling.cpp#L104-L113)
reuses a fixed row of target logits. We also need to test how the target
calculates that row. Use the following checks in a normal server build
with tests enabled. They require no network, server, trained weights or
drafter. CTest runs the fixture generator automatically.

```bash
cmake --build build --target test-qwen4-verify
# Also build this target in a linked CUDA build
cmake --build build --target test-qwen4-verify-cuda
ctest --test-dir build -L main -R '^test-qwen4-verify' --output-on-failure
```

1. **Flag and graph.** [The CPU test](../tests/test-qwen4-verify.cpp)
   uses [the upstream generator](../../../tests/test-llama-archs.cpp)
   to create a synthetic Qwen4 MoE (18.35 MiB in this build). It sets the 35B
   model's 2,048-token selection limit. Separate processes exercise
   `LLAMA_QWEN4_VERIFY=0` and `1`, including all seven padding transitions,
   the uncapped 2,048 boundary, serial selection, widths 2–8, width 9 and
   a last-logit-only prompt chunk. It inspects real target graphs without
   requiring the CPU to reproduce CUDA arithmetic.
2. **CUDA arithmetic.** [The operator test](../tests/test-qwen4-verify-cuda.cpp)
   sets the graph marks directly on synthetic tensors. It requires finite,
   exactly equal results for each column compared with its own single-token
   CUDA run. Expert IDs vary by token and use a padded stride. The indexed
   attention case uses 16 query heads, two KV heads and 1,024 Q8_0 rows
   with a different ordering per slice, where supported. A separate
   check compares the selected set of 512 pools when 24 scores tie at the
   cutoff. It allows any order within the set. The test skips if it finds
   no SM120. The target requires a linked CUDA backend and CUDA runtime.
3. **Whole model.** Keep the [local server replay](#using-the-fork-experiment)
   for real DFlash2 and MTP. It covers graph execution, attention splits,
   state handling and the server's use of the draft cap together. Run it
   after changes to those paths. A correct location or a matching text
   alone cannot establish agreement of the scores.

### Negative control on the RTX 5090

We ran the same compiled operator test twice, loading the unmodified
[`f48d38cc2` libraries](https://github.com/ggml-org/llama.cpp/tree/f48d38cc2985ac28cab5e6414623ddaedcee496d)
and then the fork libraries. Stock ignores the new tensor flag. Each cell
counts widths with at least one mismatch.

| Synthetic check | Widths | Stock | Fork |
|---|---|---:|---:|
| F32 shared gate, 2,048 inputs | 2–8 | 5/7 | 0/7 |
| Q6_K dense projection | 2–8 | 5/7 | 0/7 |
| Q6_K routed experts | 2–8 | 7/7 | 0/7 |
| RMS normalization, scale and RoPE | 2–8 | 7/7 | 0/7 |
| Indexed Q8_0 attention | 2–8 | 3/7 | 0/7 |
| QSA lower-index tie policy | 1–8 | 6/8 | 0/8 |

The stock shared gate first differed at width four, the same threshold
as in the real model. The CUDA test passed five consecutive runs with the
patch. Compute Sanitizer memcheck reported zero errors. The tie policy is
our choice. [Upstream's own test](https://github.com/ggml-org/llama.cpp/blob/f48d38cc2985ac28cab5e6414623ddaedcee496d/tests/test-backend-ops.cpp#L9347-L9364)
already exempts some CUDA shapes from deterministic tie checks. No test
requires stock to disagree, so an upstream improvement can pass.

## Using the fork experiment

The opt-in is read once per process. Set `LLAMA_QWEN4_VERIFY=1` when
starting a server built from these changes. Leave it unset or set it to
`0` for the original policy. The separate local `qwen4-verify.sh` enables
it by default, uses the private Release build, binds to 127.0.0.1 port
18195, and turns off prompt reuse. It uses Unsloth Q4_K_XL with the
Q8_0 CPU n-gram table, Q8_0 KV and BF16 projector. The default draft is
the Radix DFlash2 BF16 model at depth seven. The usual launchers and
original build remain unchanged.

For the Q6_K check, set `QWEN4_TARGET=q6` on both server invocations
and use a separate reference filename. This loads the retained local
Q6_K shard, a 4,096-token context and no vision projector. Set
`Q6_MODEL` to override the first shard's location. The model still
uses the same CPU Q8_0 n-gram table.

From the experiment's outputs directory, run one server at a time.
Use a second terminal in the fork for the [regression client](../tests/qwen4-verify.py).
Choose a fresh JSON filename for the reference.

```bash
# Reference server
DRAFT_TYPE=none ./qwen4-verify.sh

# Client in the fork
python3 tools/llama-responses/tests/qwen4-verify.py --record /tmp/qwen4-reference.json

# Stop the reference server, then launch one of these
./qwen4-verify.sh
DRAFT_TYPE=mtp DRAFT_MAX=2 ./qwen4-verify.sh

# Run against each speculative server separately
python3 tools/llama-responses/tests/qwen4-verify.py --compare /tmp/qwen4-reference.json
```

The client verifies the template length, cache count, drafting status,
forced prefixes, messages, finish reasons and pre-sampling top tens. The
full-vocabulary checks use a separate low-level libllama harness.

### Limits

- This is an experiment on one RTX 5090, one sequence and one GPU.
  The dense dispatch rule specifically targets SM120. Other GPU models,
  multi-slot inference, context shifts, routing and experts split across
  devices, and multimodal token streams were outside the test. Other
  quantizations can enable different fusions. In particular the tested
  Unsloth targets use different weight types for shared and routed gate/up
  projections, which excludes the combined same-type fusion.
- The graph flag applies to QWEN4EXP target batches of one to eight
  token IDs requesting a logit row for every input. This includes
  teacher forcing. It skips mixed batches and the MTP draft graph.
  The server applies the QSA boundary cap. Clients constructing their
  own batches must honor the same limit in `llama_model_limit_draft`.
- The experiment holds prompt processing fixed on both sides. It does
  not make different prefill schedules equivalent. Changing weights,
  engine, checkpointing or the format of the state can give a different
  reference. Same-seed agreement here covers only the recorded tests.
- Keep this opt-in while testing new model revisions. Exact agreement
  can restore a confidently wrong answer. Prefer judging code quality
  with executable tests and measuring speed on comparable completions.
