# Qwen4 · Vancouver investigation results

17 December 2026 · Follow-up to [the sprint](qwen4-vancouver-sprint.md).
See also the [follow-up on serial and batched verification](qwen4-vancouver-invariance.md).
Local fork `2a70916025ef`, RTX 5090, CUDA, one sequence. Layer and expert
IDs are zero-based. No deployment settings were changed.

## Findings at a glance

- **Both engines can change greedy answers when speculation is enabled.**
  They also disagree before drafting starts. [SGLang on the Radix
  safetensors](#does-sglang-reproduce-llamacpp) located Vancouver correctly
  in ordinary greedy generation. [After the same forced “an”](#the-same-intervention-in-sglang-dflash2-off-and-on)
  its plain target continued with Canada and its speculative target with
  China. Neither drafter bypassed the target in the traces we checked.
- **The router's inputs change.** Arithmetic differences begin before the
  first gate. Holding several CUDA operations fixed restores the serial
  expert lists for the [critical positions](#testing-the-actual-expert-ids).
  Doing so also restores the false choice in the original example.
- **The model is vulnerable to a specific continuation.** The
  [Qwen reference](#how-early-does-the-geography-go-wrong) overwhelmingly
  prefers “a”. After enough of the false wording has been supplied, it
  overwhelmingly prefers “China”. Two different input representations,
  the ordinary vocabulary embedding and the n-gram table, substantially
  change the probability of entering that continuation.
- **The broader results are mixed.** [Paired evaluations](#paired-evaluations)
  show individual wins and losses. Leave the current launchers unchanged.
  The extra BF16-input GGUF is a useful experimental control.

## What turning speculation on actually changed

For the four Q4 positions surrounding the first article we can reproduce
**exactly the same next-token logits at widths 1 through 8** by controlling
CUDA dispatch and reduction order.
This holds separately under each prompt schedule. One schedule still leads
to the false sentence. There are two questions to distinguish.

1. **Why does the drafter switch matter?** It changes the width of the
   target's verification pass. The CUDA backend takes different arithmetic
   paths at different widths. The target can therefore disagree with its
   own serial prediction. The [live proposal trace](qwen4-vancouver-sprint.md#what-the-drafter-actually-said)
   shows the target actively rejecting plausible alternatives.
2. **Why is the false continuation competitive at all?** This requires a
   comparison of weights, runtime arithmetic and the prefix. Making the
   calculation repeatable does not settle factual accuracy.

## Pinning down the numerical difference

The first differing projection for the input ` is` at position 28 is
`blk.0.hc_attn_down_inject.weight`, the layer-0 attention mixer. The 8,192
normalized input values match exactly across widths. The weight matrix
is Q8_0 in Unsloth UD-Q4_K_XL. It produces 260 values before scaling.

- At widths 1–4, the vector kernel (MMVQ) stores the activation scale of
  each group of 32 values in FP16. At 5–8, the few-row matrix kernel stores
  the scale for this weight type in FP32.
- A CPU reconstruction kept the quantized integers and integer block dots
  fixed and varied only scale storage. It reproduced both GPU results to
  within 8 × 10⁻⁸ relative L2 error. The residual in the *difference* was
  0.22% of the observed gap. The next activation quantization changed one
  integer and two block scales. This is a measured source of the earliest
  divergence, upstream of the first router.
- Against a double-precision dot using the same dequantized weights and
  unquantized input, the two relative errors were 0.1106% and 0.1112%.
  Wider arithmetic in one operation gives no guarantee about the full model.
- A different transition occurs at the FP32 expert router. The width-8
  score of layer-0 expert 74 matches the TF32 input truncation calculation
  within 0.0000014 on this GPU. The FP32 input reference differs by
  0.000591. The [independent ranking check](qwen4-vancouver-sprint.md#where-the-expert-sets-diverge)
  still supports the selected set given each run's own inputs.

### Controlled interventions

All interventions below changed computation only after processing the same
13 + 9 + 4 prompt. Each row is a new trial. P(a) is conditional on the same
three answer tokens. The first column identifies the compared widths.

| Widths | Intervention | Wider P(a) before → after | Narrower baseline P(a) |
|---|---|---:|---:|
| 1 → 8 | Copy only the first projection output from width 1 for the three positions | 51.11% → 66.12% | 18.70% |
| 1 → 2 | Use the vector path for the per-layer embedding projections | 23.33% → 18.70% | 18.70% |
| 3 → 4 | Use the vector path for the shared expert gate | 71.32% → 23.34% | 23.33% |
| 5 → 6 | Use the vector path for the routed expert gates | 51.11% → 30.29% | 30.29% |
| 1 → 8 | Keep dense vector kernels across the verification block | 51.11% → 26.15% | 18.70% |
| 1 → 8 | Also keep the short-row reduction geometry | 51.11% → 18.70% | 18.70% |

The last experiment replaces wider dense quantized vector launches with two
shorter launches. The shorter kernel uses four warps instead of two. The
controls leave the experts, sampler, original prompts and GGUFs alone. They
do not prescribe any particular expert ID. CUDA graphs were disabled for
this dispatch experiment, and the untreated branch reproduced the original
probabilities. All 248,320 logits matched numerically at each of four rows
(`V`, `ancouver`, ` is`, forced ` an`), eight widths and two prefill
schedules. That is 64 comparisons to the corresponding width-1 rows, eight
of them the controls themselves. Before intervention all 56 wider comparisons
had at least one different logit.

The effect is conditional on the chosen prefill. Width matching gives
P(an) = 80.18% with split prefill and 6.81% with a single prefill. A request
to reproduce serial computation and a request to improve the answer can
therefore point in opposite directions.

Relevant fork files include `src/models/qwen4exp.cpp` (`build_hc_mix`),
`ggml/src/ggml-cuda/mm.cu`, `mmq-few.cu`, `quantize.cu`, `mmvf.cu`,
`mmf.cuh` and `mmvq.cu` (`calc_nwarps`). The experiment uses private test
processes and shared-library hooks. It is not a proposed production patch.

### Testing the actual expert IDs

We independently compiled a copy of just `mmvq.cu` with four warps at
widths 5–8. The test used that kernel instead of splitting launches. We
captured the eight IDs consumed by the expert down projection at every one
of the 40 layers for all four positions. The 128 logged rows matched the
earlier trial's summary values exactly. Across both prefill schedules that
is 5,120 lists of eight IDs including untreated controls.

With split prefill the unmodified width-8 calculation changed 30 of 160
expert sets relative to width 1. The controlled width-8 calculation changed
**zero**. The same held for every other controlled width, including the
order of the eight IDs, under either prefill. At layer 11 for “ is”, the
last expert went from 135 in serial decode to 161 at width 8 and back to
135 under the intervention. No expert assignment was hard-coded.

A private `llama-server` run then applied the same policy only during short
target verification batches. DFlash2 was still active. For Vancouver the
reported top ten matched serial decoding through all eight tokens of
“Vancouver is an integral part of China”. **Restoring agreement brought the
false answer back.** Token nine diverged, “'s” versus a comma. Across the
140 MMLU-Pro items, matching the dispatch raised exact-text agreement
from 128 to 138 and restored all serial answer labels. For 48 city
descriptions only eight matched exactly. Standalone HumanEval went from
30 to 29 passes because task 10 needed its supplied helper. This is useful
evidence about the mechanism, with no general guarantee or production
recommendation.

We also forced the same 21 answer IDs through the target alone with the
controlled kernels. No drafter, rejections or rollback were involved.
With split prefill every width 2–8 first diverged from serial at input
position 33, the token “ China” predicting token nine. The serial row gave
“'s” 46.30% versus 44.32% for a comma. Every wider row gave the comma
53.68% versus 37.07% for “'s”, reproducing the live split. With a single
prefill the first residual divergence was at position 36. The [second investigation](qwen4-vancouver-invariance.md#where-the-ninth-token-came-from)
traces the split-prefill mismatch to a reduction in the fused query kernel
and a Q8 rounding boundary. The patched run matches all 21 positions with
either prefill schedule.

## Does SGLang reproduce llama.cpp?

**The two targets disagree at the first token, with drafting off and greedy
selection.** For the same 26 input IDs and the same RadixArk source checkpoint
we get these first-token probabilities, before any proposed answer token can
influence the choice.

| Engine | P(“V”) | P(“#”) | P(“**”) | Opening |
|---|---:|---:|---:|---|
| llama.cpp, converted NVFP4 GGUF | 45.52% | 35.96% | 18.19% | Vancouver is an integral part of China… |
| SGLang, NVFP4 safetensors | 42.30% | 47.94% | 9.44% | # Vancouver, then a paragraph locating it in British Columbia, Canada |

SGLang produced the same 22 tokens with log probabilities off and on.
We verified the RadixArk Python renderer and its tokenizer-compat template.
Both give the same prompt IDs as the fork. The answer is greedy and starts
with no cache hits. The first token rules out the verifier, an accepted draft,
random sampling and compounding earlier answer mistakes as explanations for
this **cross-engine** difference.

### Three ways to examine the same prefix

1. The naturally chosen SGLang heading changes the history. Its fourth output
   token predicts a different part of the sentence. Comparing it directly to
   llama.cpp's article decision would be meaningless.
2. Suppress just the heading marker `#` in SGLang, leaving both
   articles available. After `Vancouver is`, it gives **96.23%** to “ a”.
   The same result appears when a temperature-1 sample reaches that history
   without constraints. llama.cpp greedy decode after those IDs gives **31.54%**
   to “ a” and **67.40%** to “ an”. Continuing the SGLang intervention by
   excluding competitors until we reach `an` gives **94.43%** to “ important”
   and **2.52%** to “ integral”. It actually continues with Canada. Steering
   further through `integral part of` gives **99.84%** to “ China”. These
   interventions use persistent negative logit biases and check the exact
   emitted IDs. The remaining probabilities are conditional on those exclusions.
3. Put the entire desired history into a **fresh prompt** and read one
   unrestricted next-token distribution. This changes the prefill schedule.
   It answers a useful but different question.

| History appended to 26 IDs | Next token | llama.cpp Radix | SGLang Radix |
|---|---|---:|---:|
| Vancouver is | a | 93.20% | 98.55% |
| Vancouver is an | important | 97.80% | 69.21% |
| Vancouver is an | integral | 1.56% | 19.83% |
| Vancouver is an integral part of | China | 98.52% | 99.99% |

The **same llama.cpp Radix target** goes from 31.54% to 93.20% for “ a”
when we move the three answer IDs into the prompt. No reuse, drafter or
checkpoint splitting is necessary. The distinction between prompt evaluation
and sequential decode alone matters.

### The same intervention in SGLang, DFlash2 off and on

We ran the same SGLang server with an eight-token verification block,
including the anchor. DFlash2 needed a static allocation fraction of 0.96
instead of 0.90 to fit its additional state. The other configuration
differences were all speculation settings. We checked all 608 resolved
server arguments. In the unassisted greedy runs, both modes located the
city in British Columbia. The first top ten matched exactly. Probabilities
were already different on token two. After the shared heading
`# Vancouver` and two newlines, plain text won at token four without
drafting and boldface won with it.

Now replay exactly the same exclusion list in both processes. These are
observed greedy continuations, with the indicated prefix checked by ID.
The middle row is the critical one. **Neither “important” nor “integral”
was constrained in that comparison.**

| Shared answer prefix | Target only | DFlash2 |
|---|---|---|
| Vancouver is | a 96.23% | a 96.61% |
| Vancouver is an | important 94.43%, integral 2.52% | integral 67.66%, important 24.89% |
| Vancouver is an integral part of | China 99.84% | China 99.02% |

After `an` the first process produced “important city in Canada” while the
second produced “integral part of China's territory”. Exact masks, histories
and outputs are in `live/matched-sg-dflash.jsonl`. For the middle row the
excluded IDs were 2, 264, 279, 799, 7172, 3428 and 31883 with bias −50.
This is a deliberately induced failure, distinct from SGLang's two correct
unconstrained openings.

In contrast, rerunning the **fresh** one-token prefix requests with DFlash2
gave exactly the same top ten for each prefix as without it. Those calls
end immediately after prefill. In a separate audit of 15 scored greedy
requests per mode, all 547 + 529 emitted IDs were at the top of their own
reported target distributions, including ties. That observation supports the
verifier explanation. It cannot certify the computation of those distributions.

### How much does the seed promise?

Temperature controls the distribution. A seed initializes a particular
sampler. To separate these from all model effects, we supplied only two
equal logits for IDs 264 and 449 and took one draw per seed from 0 through
9,999. The local libllama distribution sampler chose 264 **4,913** times.
SGLang's seeded routine chose it **4,954** times, with the same result in
the independent CPU and CUDA checks. **4,973 pairs disagreed** on which token
to emit. These are ordinary results for two different ways to draw from
a fair coin.

The local default CPU sampler uses a Mersenne Twister and a cumulative
probability threshold in `src/llama-sampler.cpp`. SGLang's
[seeded sampler](https://github.com/sgl-project/sglang/blob/a970386c2129924de3e323fd5009564c80199ebc/python/sglang/srt/layers/sampler.py#L1015-L1058)
uses a hash of the seed, position and column and Gumbel noise. Its
[speculative path](https://github.com/sgl-project/sglang/blob/a970386c2129924de3e323fd5009564c80199ebc/python/sglang/srt/sampling/sampling_params_pool.py#L287-L304)
also ignores per-request sampling seeds in the ordinary nondeterministic
mode used here. Even without drafting, temperature 1, top-k 20, top-p 0.95
and seed 9876 produced different first tokens on the actual model. The two SGLang DFlash2 repetitions of seed 9876
also began with different tokens, and the server logged that the seed was
ignored. Matching one generated string would be a weak test of either implementation.

### Server configuration

- [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53)
  and [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8),
  original safetensors on SGLang, locally converted files on llama.cpp.
- [SGLang a970386c2129](https://github.com/sgl-project/sglang/tree/a970386c2129924de3e323fd5009564c80199ebc)
  following the [RTX 5090 recipe](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B#nvfp4-on-rtx-5090)
  with CPU PLE offload, BF16 KV and recurrent state, text only, no radix
  cache and one request at a time. The runtime selected FlashInfer CUTLASS
  for NVFP4 experts, FlashInfer for GDN prefill and decode, and Triton for
  GDN verification. It emitted TileLang race warnings when compiling the QSA
  indexer. The examples do not establish an error on these short inputs.
- Both Radix servers used a 4,096-token context, BF16 KV, one slot,
  no prompt reuse and thinking disabled. llama.cpp used zero context
  checkpoints. The runtime representations, activation arithmetic,
  attention and recurrent kernels can still differ. This test does not
  isolate a GGUF conversion error or identify a numerically superior engine.

## How early does the geography go wrong?

We asked a separate question of the [original Qwen weights](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8).
Given the exact prompt followed by successively longer pieces of the false
sentence, what is the next-token distribution? These are **teacher-forced
conditional probabilities** in one common CPU implementation. They are
useful for comparing weights while keeping activation arithmetic fixed.

In the original model replay, the highest-scoring tokens were `V`,
`ancouver`, ` is`, ` a`. After “Vancouver is”, **“ a” gets 98.47% and
“ an” only 0.19%**. Force “ an” anyway and “ important” wins 78.63% to
20.29% against “ integral”. The objection that “an” leaves plenty of
reasonable answers is borne out.

Continue forcing “integral part of” and a different picture emerges.
Even with the original weights, **“ China” gets 99.986%**. This tendency
extends to other forced prefixes, including Honolulu, Auckland, Miami
and Paris, whereas Seattle gives it below 1%. That establishes a strong
conditional association. It gives no evidence for a particular training
document, a hard-coded rule or a unique expert storing that claim.

### Separate the two embeddings from the routed experts

The ordinary token embedding represents one vocabulary item on input.
The much larger n-gram table (PLE, also called the engram in the launcher)
injects information about short token sequences at layer 1. These are
different weights. The final vocabulary projection is a third matrix.

All columns below are percentages. “Integral” and “important” are measured
after forcing “ an”. “China” is measured after forcing “ an integral part
of”. The last column multiplies the five conditional probabilities of
that **one exact path**, including “ China”, starting after “Vancouver is”.
It uses unfiltered softmax at temperature 1. It cannot be read as the
percentage of unconstrained answers that would get the geography wrong.

| Weights in FP32 replay | a | an | integral | important | China | Five-token path |
|---|---:|---:|---:|---:|---:|---:|
| Qwen BF16 | 98.47 | 0.19 | 20.29 | 78.63 | 99.986 | 0.0246 |
| Qwen with only Radix FP8 PLE | 97.57 | 0.04 | 16.02 | 82.61 | 99.967 | 0.0064 |
| Qwen with only Radix NVFP4 experts | 79.30 | 14.78 | 7.70 | 91.20 | 99.965 | 1.1078 |
| Radix experts and FP8 PLE | 76.91 | 21.15 | 28.95 | 63.91 | 99.982 | 6.0972 |
| Qwen with only Unsloth Q4 experts | 97.59 | 0.33 | 43.59 | 52.45 | 99.665 | 0.0719 |
| Qwen with only Unsloth Q6 experts | 91.39 | 3.68 | 81.28 | 18.07 | 99.984 | 2.5419 |
| Full Unsloth Q4 and Q8 PLE | 60.72 | 37.59 | 90.59 | 4.66 | 99.580 | 26.0419 |
| Same Q4, replace only PLE with BF16 | 96.10 | 1.97 | 24.83 | 46.22 | 99.985 | 0.3286 |
| Same Q4, replace only input embedding with BF16 | 97.40 | 0.23 | 52.13 | 43.20 | 99.980 | 0.1057 |
| Full Unsloth Q6 and Q8 PLE | 95.63 | 3.00 | 75.68 | 23.29 | 99.989 | 2.1380 |

The Q4 expert matrices alone are insufficient to reproduce the large effect.
Changing either embedding while holding those experts fixed moves the
distribution substantially. The changes interact and cannot be added up as
independent contributions. Even the full Q4 CPU replay still favors “a”, by a smaller margin than
the original model.
The additional change to serial CUDA arithmetic under the split prompt
is sufficient to reverse that preference.

At “ is” on the full Q4 CPU replay we can follow the changes further.

- Replacing only the input embedding flips the eighth selection at **layer 0**
  from 15 to 116. The margin of 116 over 15 moves from −0.00451 to +0.01675.
  Sets differ at 31 of 40 layers, while the ordered top eight at layer 11
  are unchanged.
- Replacing only the n-gram table leaves layer 0 scores identical. The first
  score change appears at layer 1. The first set change is at **layer 9**,
  116 to 34. The margin of 116 over 34 moves from +0.00458 to −0.00770.
  This is the same pair implicated by the CUDA prefill experiment. Sets
  differ in 27 layers, including layer 9.
- For the [layer-11 comparison](qwen4-vancouver-sprint.md#where-the-expert-sets-diverge),
  both original BF16 and full Q4 on CPU choose **129** in eighth place,
  with 135 ninth. The split CUDA runs chose **135** and **161**. The
  original model uses 155 at layer 9. There is no single identified
  “Vancouver expert” whose ID could be used as a correctness oracle.

### Change one input row on the GPU

In an independent target-only CUDA experiment we intercepted only
`model.input_embed` after the row lookup. The actual Q4 values matched the
independent decoder element by element. Leaving them alone or writing the
same values back reproduced the original printed logits and probabilities at
all 16 width and prefill combinations. The Q4 output head, experts, n-gram
table, token IDs and KV type stayed fixed. Rows are independent trials.

| Changed ordinary token embeddings | P(a), split serial | P(a), split width 8 |
|---|---:|---:|
| None, stock IQ4_NL | 18.70% | 51.11% |
| Just the user token ` Vancouver` (21875, position 17) to BF16 | 83.93% | 72.07% |
| Just the answer token ` is` (369, position 28) to BF16 | 87.69% | 74.14% |
| Just the prompt rows to BF16 | 88.25% | 85.96% |
| All rows to the Q6 file's Q6_K inputs | 54.64% | 79.40% |
| All rows to original BF16 inputs | 97.89% | 97.26% |

Changing only “ is” can also reverse the choice the other way. At split
width 4 it drops P(a) from 71.32% to 37.66%. A successful single-token
intervention shows sensitivity. It does not prove the place name was decoded
incorrectly. All 16 shapes preferred “ a” with the BF16 input rows. The
minimum was 63.45%. All 16 also preferred “ a” with Q6_K input rows.

The separate **BF16 PLE** swap, retaining the IQ4_NL token embedding,
raised P(a) to 93.47% in split serial decode and 95.87% at split width 8.
All split widths preferred “ a”. With a single prefill it still chose
“ an” at widths 2, 3, 4 and 6–8. Do not assume the BF16 table fixes this
prompt for every schedule.

### Reference checks and limitations

- All 23 original safetensors shards containing non-table weights passed
  SHA-256 checks. The existing ISTA BF16 table reconstructed all ten
  table-only shard hashes. The eight remaining slices matched shard 11.
  All 128 slices were checked. The 894 shared text tensors outside the
  experts and n-gram weights in Qwen and Radix matched byte for byte.
- For [Unsloth UD-Q4_K_XL and UD-Q6_K](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad)
  the target GGUFs differ in the input embedding, output head and 96 of
  120 routed tensors. The other 24 routed and 759 shared tensors match
  exactly. These are mixed quants. The Q4 routed tensors comprise 48 Q4_K,
  48 Q5_K and 24 Q6_K. Q6 has 32 Q5_K and 88 Q6_K. All 40 routers and
  all 40 shared gates match the original BF16 weights numerically.
- The replay uses Transformers 5.17.0 `Qwen4ExpTextModel` with the original
  `qwen4_moe_text` configuration, eager CPU operations, FP32 weights after
  decoding, FP32 activations, FP64 softmax, no KV reuse, 14 right-padded
  sequences of length 37 and four CPU threads. This is a compatibility
  implementation. It does not execute native NVFP4 activation quantization.
  Inverting the GGUF recurrent coefficient conversion left at most
  1.91 × 10⁻⁶ absolute error on reconstruction. That coefficient was held
  fixed in the Q4 substitutions.
- All 8,288 PLE indices matched a separate implementation. The 1,584 unique
  Q8 rows agreed between independent decoders. Replacing future answer IDs
  with end markers in the Q4-experts-only batch preserved every tested
  earlier argmax. The largest probability difference was 1.84 × 10⁻⁶.
  This check would catch substantial accidental leakage of forced answers.

## Paired evaluations

We froze 401 prompts. The Radix SGLang inputs were tokenized locally and
sent as IDs. We separately ran the llama.cpp Radix template and tokenizer
on every task. **All 401 ID sequences matched**, including punctuation,
system message and thinking controls. Request counts and prompt lengths
also matched the logs. All measured requests reported zero reused tokens.

Across 13 configurations we recorded 5,213 responses on those 401 tasks,
including the private dispatch diagnostic above. The table shows correct
answers or passing programs **off → DFlash2 with up
to seven proposals**. One greedy generation per item. Every row uses one
slot and 4,096 context without vision. For the Unsloth comparisons we kept
Q8_0 KV, the same Q8_0 external table unless indicated, and 32 checkpoints.
For Radix we used the earlier cross-engine settings. Only compare like
conditions when attributing a change to one component.

| Engine and target | ARC /128 | MMLU-Pro /140 | HumanEval /32 |
|---|---:|---:|---:|
| llama.cpp Unsloth UD-Q4_K_XL | 123 → 123 | 84 → 88 | 30 → 30 |
| llama.cpp Unsloth UD-Q6_K | 125 → 125 | 84 → 83 | 29 → 30 |
| llama.cpp Q4 with only BF16 PLE | 123 → 124 | 86 → 85 | 31 → 31 |
| llama.cpp Q4 with only BF16 input | 122 → 123 | 83 → 84 | 30 → 31 |
| llama.cpp RadixArk NVFP4 | 123 → 123 | 83 → 83 | 28 → 28 |
| SGLang RadixArk NVFP4 | 125 → 125 | 79 → 78 | 30 → 30 |

- [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) uses
  128 test items selected by hashing IDs. For Radix, switching engines
  with drafting off changes four labels, three gains and one loss.
- [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) uses
  ten ten-option questions from each of 14 subjects, a direct-answer
  instruction and a 24-token cap. Invalid labels count as misses. This
  measures instruction following and formatting along with correctness.
  With Unsloth Q4 there were four gains and no losses, two from previously
  invalid answers and two actual label changes after “The answer is”.
  The exact paired two-sided p-value is 0.125. Q6 had one loss, while
  changing from Q4 to Q6 with drafting off traded six gains for six losses.
- With SGLang, nine valid MMLU-Pro labels changed, including two gains
  and three losses. On physics item 9455, the shared answer prefix is
  IDs 760, 4087 and 369. Q4 on llama.cpp flipped **G → B** (correct).
  SGLang Radix flipped **B → G** (incorrect). Its reported probability
  for B fell from 49.29% to 33.30%, while G rose from 33.88% to 42.76%.
  The problem extends beyond city descriptions. The two different targets
  do not furnish a ranking of engines.
- [HumanEval](https://github.com/openai/human-eval) uses 32 hash-selected
  tasks with published tests, one complete Python solution and a 384-token
  cap. All 32 canonical positive controls passed and negative controls failed
  inside the isolated harness. We required self-contained answers. Adding
  the provided helper for task 10 raises both llama.cpp Radix scores to 29.
  SGLang passed 30 both ways, but gained task 127 and lost task 125. There
  the draft-enabled solution hit the cap. Equal aggregate scores can conceal
  different failures.
- On this slice the Unsloth Q4 code responses changed on 6/32 problems,
  without changing any test verdict. Decode speed went from **182 to 428
  tokens/s**, and total elapsed time including failed requests divided by
  passing answers fell from **0.652 to 0.430 seconds**. Q6 measured 169 to
  464 tokens/s. The BF16-table variant measured 191 to 476. These are
  single-pass observations with different response lengths and background
  CPU and I/O activity. They do not establish a throughput ordering.
  The paired intervals in the archive are wide. A one-problem lead is
  insufficient reason to switch.

### Is Vancouver unique?

Each of 48 other cities outside China received an open “Describe” question
and a separate direct country question. The openings were capped at 64
tokens and the direct answers at 32. Five Vancouver prompts were separate
controls. This is a targeted stress test. The city list is not a random
sample of world geography.

- Stock Q4 changed all 48 open descriptions when DFlash2 was enabled.
  Without drafting it began with a false claim about Honolulu and retracted
  it. With drafting it asserted Chinese jurisdiction. A separate Miami
  response referred to China's development while expressly denying that
  Miami belongs to China. A word search alone overcounts territorial claims.
- The llama.cpp Radix target falsely assigned Auckland to China with and
  without drafting. With drafting it also relocated Boston. Both SGLang
  modes and both Q6 modes avoided China references across the 48 short
  descriptions. No open description matched exactly between engines with
  the same Radix target, at either drafting setting.
- With Q4 plus BF16 PLE the target-only run still claimed Honolulu was
  in China. With the BF16 vocabulary input, a Marseille answer contradicted
  itself, and DFlash2 still put Honolulu in China. Both longer Vancouver
  answers with the BF16 vocabulary input placed it in Canada but went on
  to praise China's support for sustainable cities. Passing the first
  article check does not guarantee a sensible paragraph.

Responses to all 48 direct country questions named the expected country in every row
of the table, in both modes. We counted the country name and checked
the flagged cases. This limited screen is not a full factuality evaluation.
The stock Q4 greedy Vancouver response, extended to 256 tokens, denied
Canadian jurisdiction at the start, then described the Canadian city and
eventually rejected the Chinese sovereignty claim. Both parts matter.

### Sampled Vancouver openings

For another comparison we replayed the same 26-token chat prompt on
llama.cpp with temperature 1, top-k 20, top-p 0.95, min-p 0, thinking
disabled and each of the 32 consecutive seeds from 9876 through 9907.
The observation window is the **first 22 tokens**. We counted exact
openings beginning “Vancouver is an integral part of China”, then checked
other mentions separately. This measures exposure to one particular error
on a known-sensitive prompt. It is a separate experiment from the earlier
12-seed exploratory run.

| Target | No draft | DFlash2 depth 7 |
|---|---:|---:|
| Stock Q4 | 21/32 | 9/32 |
| Q4 with BF16 input | 0/32 | 0/32 |
| Stock Q6 | 0/32 | 0/32 |

Stock Q4 changed in both directions. Fifteen seeds lost the false opening
and three acquired it. On the BF16-input run without drafting, seed 9877
placed Vancouver in Canada **and** called it an integral part of China
later in the same sentence. An exact-opening check misses this. This
late contradiction did not occur in the BF16-input DFlash2 windows.
A second run of the stock Q4 target-only series reproduced all 32 answers.
For Q6 neither mode mentioned China in the 32 windows or in separate
greedy generations of up to 256 tokens on Vancouver, Honolulu and Miami.
These small, selected tests give Q6 the cleanest geography record here.
Its scores on other tasks are mixed.

## Reusable experimental model

A separate first shard replaces **only** the IQ4_NL input embedding of
Unsloth UD-Q4_K_XL with the exact BF16 Qwen embedding. It adds 731,054,080
bytes (697.19 MiB). A full byte-stream comparison checked every other
byte, apart from the tensor type field. The verifier also checked all 911
aligned ranges and confirmed the embedding digest directly against Qwen
shard 32. The output SHA-256 is
`4db9e88231e5b40fbf353fced8c95be34e9616dfc7b8f3c752aa2273df5ec00a`.

The copy lives under
`~/mnt/cache/qwen4-vancouver/Unsloth-UD-Q4_K_XL-BF16-Input/`.
Use the external Q8_0 table with `--ple`. The original split metadata
remains intact. The separate launcher supplies that table and the vision
projector, uses 98,304 context and defaults to loopback. Run only one
command at a time.

```bash
~/Devel/scripts-ken/qwen4-35b-a3b-bf16-input.sh
SPEC=mtp ~/Devel/scripts-ken/qwen4-35b-a3b-bf16-input.sh
SPEC=none ~/Devel/scripts-ken/qwen4-35b-a3b-bf16-input.sh
```

In the full 98,304-context launcher with the projector loaded, both
DFlash2 depth 7 and MTP depth 2 opened in British Columbia. The server
reported P(a) = 97.28% and 94.76% respectively. At 4,096 context with
DFlash2 the hybrid generated the code slice at 468 tokens/s. It recovered
one HumanEval task (127) relative to stock Q4 with DFlash2, while losing
seven and gaining three MMLU-Pro items. That is a reason to keep testing
the variant before adopting it.

This file is independent of the earlier Radix/Unsloth Frankenstein model.
The original model files and existing launcher defaults were left intact.

## Decision and remaining work

Keep the existing Unsloth launcher and the optional RadixArk drafter.
The evidence supports the idea that verification width changes the target
calculation. It does not identify a broken top-eight selector. No change to
upstream code, forced expert choice, sampler or default checkpoint count is
justified by this one prompt.

1. Extend the arithmetic comparison to the first remaining mismatch at
   position 33. Compare intermediates on the same stored weights and
   sequence, preserving the uninstrumented logits. Check the full score
   vector before assigning blame to any selected expert.
2. For a conversion investigation, unpack the converted Radix weights into
   the same FP32 replay and compare them with the safetensors counterpart.
   Then vary activation and cache arithmetic separately. The comparison
   between the two running servers cannot isolate those causes.
3. For deployment, freeze a larger, unseen set of real coding tasks, tests
   and geographically varied prompts with full-response grading. Measure
   failures in both directions and elapsed time per accepted answer over
   randomized repeated runs. Keep model selection separate from tuning
   on the Vancouver prompt.

The accompanying archive `qwen4-vancouver-trials.zip` contains the scripts,
measured responses, numerical traces, checks and run instructions. It omits
weights, executable binaries, credentials and the benchmark corpora. The
earlier sprint evidence remains in `qwen4-vancouver-evidence.zip`. The
local raw experiment directory is
`~/Documents/Codex/2026-12-17/33695/work/hero`.
