# E10: Shannon information of the inputs

**Question.** How many bits of Shannon information does a task's input carry, and how does that compare with the
bits the decision needs? E8 measured the decision side: the entropy of the answers H(Y) (at most log2 K, 0.87–2
bits) and a lower bound on the information the input carries about the answer, I(X;Y). E10 measures the input side:
the Shannon entropy H(X) of the distribution of input strings, in total and for strings of length t.

**Measure.** For each test input x, its code length under a language model q is the sum, over its tokens, of
-log2 q(token | everything before it). The average over a task's inputs is the cross-entropy of q on the input
distribution, which can never be below the Shannon entropy H(X) (Gibbs' inequality). Every model therefore gives an
**upper bound** on H(X), and the most accurate model gives the tightest one. Reported per input (bits), per
character and per UTF-8 byte (comparable across tokenizers), and per token.

**What is counted** (`shrinklab/entropy.py`):
* only the input's fields (review, article, passage, question, options, subject, case), not the fixed template,
  which is the same for every input and carries no information. Each field token is predicted from everything
  before it in the prompt, template included;
* for each field, its terminator: the first token after it, which marks where the field ends. Without it the code
  would not be decodable and the bound could fail.
Counting a few template characters inside tokens that straddle a field boundary, and scoring only the canonical
tokenisation of each string, can only lengthen the code, so the bound stays valid.

**Start of the text.** Each model codes every task twice: with `<|endoftext|>` put first, as the start of a new
document (`--start eos`, folder `results_cluster/`), and with nothing before the prompt (`--start none`, folder
`results_cluster_nostart/`; the first prompt token is a template word, never counted). The analysis keeps, for each
model and task, the shorter of the two codes. Naming which convention was used costs 1 bit per task, not per input,
so the result is still a valid code and an upper bound. Why: on 2026-11-29 Qwen2.5-3B coded ANLI in 487 bits per
input after `<|endoftext|>` but 290 without it; for every other model the two differ by at most 20 bits per input
(`e10_start_conventions.csv`).

**Strings of length t.** For the main (long) field of each task we keep the bits of every token, which gives the
code length of its first t tokens (or characters): H_t, the entropy of strings of length t, and the rate H_t/t,
which falls as context accumulates (Shannon's entropy-rate estimate). Averages at length t use the inputs at least
that long (the count is reported).

**Memorisation check.** The share of inputs whose main field a model codes at < 0.1 bits per character
(near-verbatim recall), per model and task (`share_recalled`).

**Design.**
* The same test items as E1 (2,000 per task; 600 for Jev yes/no), seed 0.
* The same strings for every model: E1's prompts with the long field cut to 384 Pythia tokens, so all 13 models
  code identical strings and the tightest bound is well defined.
* Models: Pythia 70M–12B and Qwen2.5 0.5B–14B (base), all 8 tasks.
* fp32 with TF32 off and plain ("eager") attention. On 2026-11-28 the default fused attention (sdpa) changed
  per-token bits by up to 0.011 bits when a text was padded inside a batch. With eager attention, padded and
  unpadded bits are identical on the Mac and within 2e-4 bits on the cluster's CPUs (float32 rounding). The mean
  bits equal the model's own loss to 1e-4 nats (`tests/test_entropy.py`).

**Run.**
* Cluster: `bash cluster/submit_e10.sh` (6 jobs with `<|endoftext|>`) and `bash cluster/submit_e10.sh none`
  (6 jobs without), `cluster/e10_entropy.sbatch` (stops if torch cannot see a GPU).
* Each job writes `<results folder>/parts/<ladder>_<part>/`.
* Analysis: `python 04_experiments/E10_input_entropy/analyze_entropy.py --results
  04_experiments/E10_input_entropy/results_cluster 04_experiments/E10_input_entropy/results_cluster_nostart`.
* Analysis outputs go to `results_cluster/analysis/`: `e10_bits_by_model.csv`, `e10_bound.csv`,
  `e10_length_curve.csv`, `e10_start_conventions.csv`, `summary.md` and two figures (`fig_e10_scaling.pdf`,
  `fig_e10_length.pdf`). `scripts/collect_results.py` copies them to `06_results/`.

**Results (2026-11-29; FRAMEWORK §6g).**
* An input costs the best model (Qwen2.5-14B; 7B for BoolQ without passage) 54 bits (a question alone) to 969 bits
  (a movie review), 0.5–1.3 bits per character; the answers carry at most 2 bits.
* The first 8 characters cost 1.7–2.9 bits each, the first 1,024 only 0.5–0.9 each.
* The bound still falls with size (IMDB: 1.38 bits per character at Pythia-70M, 0.96 at 12B; 1.12 at Qwen2.5-0.5B,
  0.90 at 14B), so the true H(X) is lower than the bounds.
* The input's bits do not predict the shrink ratio: MMLU inputs carry about as many bits as BoolQ's (272 vs 297),
  yet only BoolQ shows a saving.
* Near-verbatim recall only on BoolQ's Wikipedia passages under Qwen2.5 (14B 5.8%, 7B 2.6%): BoolQ's bound may be
  too low.

**Reading the results.**
* Directions of the bounds:
  * H(X) is an upper bound: the true entropy can be lower, by the unknown gap between the best model and the true
    distribution.
  * The decision side is exactly bounded: I(X;Y) ≤ H(Y) ≤ log2 K. E8 also gives a lower bound on I(X;Y).
  * So a ratio "input bits per decision bit" built from these numbers is only indicative, not a bound.
* How tight the H(X) bound is can be judged from how fast it still falls with model size (the scaling figure).
  Classic estimates of the entropy of English, about 0.6–1.3 bits per character (Shannon 1951), give the order of
  magnitude.
* The bound depends on how familiar the model is with text like the inputs. Jev's synthetic cases and MMLU's exam
  questions may be easier or harder to predict than web text. Jev's benchmark was published after both model
  families were trained, so it cannot have been memorised.
