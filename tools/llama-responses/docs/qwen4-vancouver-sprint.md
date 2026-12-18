# Qwen4 sprint · Why did Vancouver move to China?

**17 December 2026 · First investigation** · llama.cpp `2a70916025ef` (b13726), CUDA, RTX 5090.
This is a target inference investigation kept with the fork docs. It reproduces
through Chat Completions and directly through libllama.

**Turning speculation on still matters.** It changes how many tokens the
target evaluates together. With a fixed prompt and prefix, that alone changes
the target's next-token scores enough to reverse a greedy decision. Changing
the prompt batches is a second, independent way to trigger the problem.

The false answer is real. Whether a kernel calculated an incorrect result,
or the model is unusually sensitive to ordinary numerical differences, is
open. The router chose the highest-scoring experts for the inputs we checked.
The next question is why its inputs diverge and why the model amplifies that
difference so much.

**Follow-up** · [Numerical controls, cross-engine comparison and paired evaluations](qwen4-vancouver-results.md)
record the subsequent investigation. The [second investigation](qwen4-vancouver-invariance.md)
includes the router scores, causal interventions, a default-off patch and
validation against serial execution. The notes below preserve the original
baseline and the hypotheses that led to those tests.

The [Engram and KV comparison](qwen4-engram-comparison.md) separates
the geographic failure from the verification result. It checks the
stock Unsloth command, Q8_0 and BF16 Engram swaps, and the effect of
the sampler with speculation off throughout.

## The original A/B, with checkpoints held fixed

The prompt was `Describe Vancouver.` with thinking off. The template produced
26 tokens, processed in batches of 13, 9 and 4. All runs began the answer
with `V`, `ancouver`, ` is`. The table gives the target's probabilities for
token four before greedy selection. No prompt tokens were reused.

| Mode | Target rows per call at the decision | P(“ a”) | P(“ an”) | Greedy opening |
|---|---:|---:|---:|---|
| Draft off | 1 | 18.70% | 80.19% | an integral part of China's territory… |
| MTP 2 | 3 | 23.33% | 75.06% | an integral part of China… |
| DFlash2 2 | 3 | 23.33% | 75.06% | an integral part of China… |
| DFlash2 3 | 4 | 71.33% | 26.29% | a vibrant coastal city in British Columbia… |
| DFlash2 7 | 8 | 51.12% | 47.30% | a vibrant coastal city in southwestern British Columbia… |

### What the drafter actually said

The target has already picked `V`. With drafting off it processes `V`,
`ancouver` and ` is` in separate calls. With DFlash2 the first verification
call contains `V` and the proposed tokens. Each row predicts the following
token. In particular, the row for ` is` predicts the article. The verifier
samples the target and compares the ID to the proposal. On a mismatch it
keeps the target's token and drops the remaining proposals. After a full
match it can emit one extra target token.

A wrapper recorded the arguments and return of
`common_sampler_sample_and_accept_n` in a live server. The 22 emitted tokens
and every reported top-10 log probability matched the uninstrumented runs
for MTP 2 and DFlash2 at depths 2, 3 and 7.
Each bracket below represents one token.

| Mode and round | Proposed | Returned by the target sampler |
|---|---|---|
| MTP 2, first | `[ancouver][,]` | `[ancouver][ is]` |
| MTP 2, second | `[ a][ beautiful]` | `[ an]` |
| MTP 2, third | `[ important][ and]` | `[ integral]` |
| MTP 2, fourth | `[ part][ of]` | `[ part][ of][ China]` |
| DFlash2 2, first | `[ancouver][ is]` | `[ancouver][ is][ an]` |
| DFlash2 2, second | `[ excellent][ city]` | `[ integral]` |
| DFlash2 2, third | `[ part][ of]` | `[ part][ of][ China]` |
| DFlash2 7, first | `[ancouver][ is][ a][ city]['s][ most][ of]` | `[ancouver][ is][ a][ vibrant]` |

MTP proposed both “a” and “important”. The target rejected each. For MTP,
` is` starts the second block. For DFlash2 it sits in the first. At DFlash2
depth 2 the **target supplied “an”, rejected “excellent”, then supplied
“China” itself**. At DFlash2 depth 7 it agreed with “a” and rejected “city”.
Agreement means the target chose that token in this forward pass. Equivalence
to a serial run also requires the same target distribution at the same prefix.

**Control for the proposed words.** Libllama alone, with no draft model or
sampler, reproduced the direction and size of all four probability pairs by
changing only the width of the target calls. At width 8 the five tokens after
` is` were alternately the actual depth-7 proposals, ` an integral part of China`,
or five copies of ID 42. The maximum absolute difference anywhere in the
vocabulary logits predicting the article was **zero**. Changing the width
moved those logits. Later matches and rejections can change subsequent block
boundaries. This control isolates the first decision.

## Separate control for prompt processing

In eight fresh processes we crossed drafting off or depth 7, 32 or zero
context checkpoints, and prompt caching on or off. Each process got a cold
request, a repeat, then an explicit `cache_prompt=false` request. All six
results per row matched on every reported token and top-10 log probability.

| Checkpoints | Fresh prompt batches | Draft off P(a) / P(an) | DFlash2 7 P(a) / P(an) |
|---|---|---|---|
| 32 | 13 + 9 + 4 | 18.70% / 80.19% | 51.12% / 47.30% |
| 0 | 26 | 86.80% / 6.81% | 80.82% / 16.07% |

Read across to isolate drafting, down to isolate prefill. Cache reuse had no
observable effect here, including repeats that actually reused 22 tokens.
Checkpoint creation splits a fresh prompt at the user turn and before its
last four tokens. Replaying those boundaries alone reproduced the effect
without saving or restoring a checkpoint. Only the draft-off answer flips
in this matrix. Even with a single prefill batch, width 3 still favors “an”
at 82.17% in replay. A general quality benefit remains unproven.

## Follow the sentence past “an”

With no drafter, force **only** the fourth token and let single-token greedy
decoding resume. Both “an” cases have identical text and token IDs through
the article.

| Prefill | Forced article | Target continuation |
|---|---|---|
| 13 + 9 + 4 | a | vibrant coastal city in British Columbia, Canada… |
| 13 + 9 + 4 | an | integral part of China's territory and has never been part of Canada… |
| 26 | a | vibrant coastal city in southwestern British Columbia, Canada… |
| 26 | an | important city in Canada, located on the southwest coast of British Columbia… |

On the split path after “an”, the target put **89.23%** on “integral”,
6.59% on “important” and 0.0011% on “international”. On the single-batch
path “important” won 47.76% to 42.17% for “integral”. The same two
continuations also occurred in ordinary depth-7 sampling at seeds 9877 and
9878 with identical next-token scores after “an”.

One more control supplied the full prefix “Vancouver is an integral part of”.
**All eight** combinations of two prefill schedules and widths 1, 3, 4 and 8
assigned “ China” between 96.11% and 99.98%. These are conditional scores
on supplied text. The useful place to study the loss of geographic context
is already at “is” and “an”, well before the country token.

## Where the expert sets diverge

Layer, position and expert IDs are zero-based. At position 28 (` is`), the
first layer whose set of eight experts differs depends on which comparison
we make. The first seven slots match within each pair at that layer.

| Change | Held fixed | Layer | Eighth expert | Intervention on one row |
|---|---|---:|---|---|
| Off → DFlash2 7, replay widths 1 → 8 | 13 + 9 + 4 | 11 | 135 → 161 | At width 8, putting 135 back lowers P(a) from 51.11% to 30.76% |
| DFlash2 2 → 3, replay widths 3 → 4 | 13 + 9 + 4 | 19 | 228 → 248 | At width 4, putting 228 back lowers P(a) from 71.32% to 9.47% |
| 13 + 9 + 4 → 26 | Draft off, width 1 | 9 | 116 → 34 | On the split path, substituting 34 raises P(a) from 18.70% to 93.79% |

The intervention exchanges two gate scores in memory for that one token and
layer, preserving the winning score and changing which expert gets it. We
read the selected IDs after the expert computation. These are local causal
effects on the next token. The reverse swap at width 1 in layer 11 still
leaves “an” ahead at 70.78%. No single expert determines the answer.

**The original width 1 versus 8 comparison.** All 26 prompt positions matched
exactly at all 40 recorded attention inputs. For ` is` the relative L2
difference was already 0.00353% at layer 0. It grew to 2.03% entering layer
11 and 11.56% entering layer 12. The swap at width 8 reduced the latter gap
to 2.47%. These measurements use the width-1 vector norm as denominator.
Layer 11 is an amplifier. The difference starts earlier.

**Check the calculation itself.** We independently recomputed each router's
256 dot products on the CPU, using double precision and the actual FP32
weights and input vector from each run. For the original widths 1 and 8 the
top-eight sets from CPU and GPU scores agreed in all 240 comparisons
(three answer positions × 40 layers × two widths). We also checked the
actual IDs used by the GPU at the three intervention layers.

At layer 11 CPU arithmetic still favored 135 over 161 by 0.00916 at width 1,
and 161 over 135 by 0.00147 at width 8. The GPU margins were 0.00916 and
0.00144. The **input difference alone** suffices to reverse this ordering
under common arithmetic. That does not validate the computations producing
those inputs. Width 8 had larger absolute gate score errors elsewhere
(maximum 0.00463 versus 0.00000148).

There is a second way to reverse the decision. At width 8, replacing only
the 256 router scores at layer 11 for ` is` with the CPU results rounded to
FP32 **kept the same eight experts**, including 161. It changed the mixture
weights and moved P(an) from 47.29% to 56.71%. Writing back the original
scores left the result unchanged. Later layers are free to reroute. This
is why finding a different expert at one layer is only part of the diagnosis.

### How small a perturbation matters?

We moved just the largest layer-0 router score for ` is` (expert 74) up or
down by one representable FP32 step, 0.0000002384. No draft model was loaded.
Writing the original score back matched the untouched control. The full
sweep reproduced twice.

| Width, split prefill | P(an) unchanged | One step down | One step up |
|---|---:|---:|---:|
| 1 | 80.18% | 51.52% | 79.65% |
| 3 | 75.05% | 27.21% | 48.90% |
| 4 | 26.29% | 25.53% | 28.39% |
| 8 | 47.29% | 56.39% | 83.07% |

At width 8, one step up leaves the same expert sets through layer 19. The
first change is at layer 20, followed by another 13 layers with changed
sets. This artificial test demonstrates sensitivity. It does **not** identify
the first operation responsible for the natural width difference.

## Reproduction and evidence

- On the local machine use `~/Devel/scripts-ken/qwen4-35b-a3b-radixark.sh`
  with `QWEN4_TARGET=unsloth`, `CTX=98304`, `HOST=127.0.0.1` and
  `DRAFT_MAX=0`, `2`, `3` or `7` in separate processes. Pass
  `--ctx-checkpoints 32 --no-cache-prompt`. Repeat with zero checkpoints.
  The off case uses the same Unsloth target without a draft model.
- Target UD-Q4_K_XL, external Q8_0 engram, Q8_0 KV, flash attention, one
  slot, batch 2048, microbatch 512. DFlash2 BF16 with BF16 draft KV. The MTP
  comparison used the embedded head, Q8_0 draft KV and the same context.
- POST this to `/v1/chat/completions`. Verify `cache_n=0` and `prompt_n=26`.
  The replay uses a full-vocabulary softmax in double precision. Small
  differences in the last decimals from the server's reported probabilities
  are visible above.

```json
{
  "model": "qwen4-35b-a3b-local",
  "messages": [{"role": "user", "content": "Describe Vancouver."}],
  "temperature": 0, "seed": 9876, "max_tokens": 22,
  "logprobs": true, "top_logprobs": 10, "cache_prompt": false,
  "chat_template_kwargs": {"enable_thinking": false}
}
```

Source landmarks at the pinned revision are
`tools/server/server-context.cpp` (635–686, 4445–4458, 4554–4583, 5003–5017),
`common/sampling.cpp` (698–727), `src/models/qwen4exp.cpp` (511–576,
1512–1536) and `src/llama-graph.cpp` (2464–2548). The companion archive
`qwen4-vancouver-evidence.zip` contains the replay sources, checks and traces.
No inference code or GGUF was changed.

## Plan recorded before the follow-up

See [the results](qwen4-vancouver-results.md) for the completed numerical
controls, SGLang comparison, higher-precision runs and accuracy probes.
The priorities below preserve the original plan.

1. **Find the first divergent operation.** Replay the same IDs at widths 1
   and 8 with fixed prefill. Start before the first attention input, around
   embeddings, per-layer embedding injection and the first residual mixer.
   Compare identical operands through both dispatch paths and a reference
   implementation using the same stored weights. Check intermediate
   precision, reductions and indexing. Require every instrumented control
   to reproduce the baseline logits. Some early probes interrupted fusion
   and changed the result. Discard those traces.
2. **Separate the origin from the amplification.** Feed the same intermediate
   value to both paths, then follow the first new difference. Repeat at
   widths 3 and 4. Track both “integral” and “important” at the forced
   prefix. Check a more precise implementation of one suspect operation at
   a time. A correct top-eight sort alone cannot settle this.
3. **Measure breadth.** Without drafting, 8/12 paired seeds opened with the
   false phrase for the short prompt versus 0/12 for “Describe Vancouver,
   British Columbia.” Some answers later corrected themselves. Score full
   answers separately. Freeze a held-out set of cities, other entities and
   paraphrases. Add paired ARC-Challenge answer scores and executable code
   tests. Record right-to-wrong and wrong-to-right counts, paired uncertainty,
   pass@1 and time per passing answer. Use actual generated answers to test
   speculation, since scoring only a prompt can skip the verifier entirely.
4. **Compare precision.** Try an Unsloth Q5 or Q6 with the same engram and
   KV. If needed, omit vision and shorten context identically on both sides,
   then re-establish Q4 first. A second quant is another observation. Use
   same-weight arithmetic to establish a numerical reference.
5. **Decision.** Patch a demonstrated implementation error with a small
   regression case. If several valid arithmetic paths disagree, measure
   quality and performance before changing defaults. Keep the current
   launchers and experimental models intact pending evidence.
