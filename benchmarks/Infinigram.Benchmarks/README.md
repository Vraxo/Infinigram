# Generation experiments

Run the deterministic decoding comparison from the repository root:

```sh
dotnet run --project benchmarks/Infinigram.Benchmarks -- --evaluate-generation
```

Choose a different CSV destination with:

```sh
dotnet run --project benchmarks/Infinigram.Benchmarks -- --evaluate-generation --output path/to/results.csv
```

The runner discovers UTF-8 `.txt` files copied from `Resources/Corpora`. It trains each tokenizer/model on the first 80% of each corpus and samples three fixed prompts from the held-out final 20%. It compares byte tokens with BPE vocabularies of 1,024 and 4,096 tokens. Prompt and output budgets are normalized approximately by UTF-8 byte length, so BPE uses fewer tokens for a similar text length.

For every tokenizer and prompt, it compares temperatures 0.7, 1.0, and 1.3 and repetition penalties 1.0, 1.15, and 1.5. Every configuration for a given prompt uses the same random seed and a top-40 sampling limit.

The CSV records tokenizer, vocabulary size, training size, generated text, token count, exact long-span overlap with the training partition, longest copied span, and mean conditional log-probability given the held-out prompt. Overlap spans are normalized approximately to 32 UTF-8 bytes; log-probability is per token and should only be compared within the same tokenizer. Neither metric is a human fluency score. Results are only as representative as the available corpora. The current repository set contains eight historical English works: three fiction, three expository nonfiction, and two narrative nonfiction texts.

## Held-out next-token evaluation

Measure the word-index model's predictive performance on unseen text:

```sh
dotnet run --project benchmarks/Infinigram.Benchmarks -- --evaluate-prediction
```

Choose the number of evenly spaced target positions and a different CSV destination with:

```sh
dotnet run --project benchmarks/Infinigram.Benchmarks -- --evaluate-prediction --sample-count 2048 --output path/to/prediction.csv
```

The manual default is 512 sampled positions per evaluation sequence. The automated prediction workflow uses 2,048. Sample positions are evenly spaced across the evaluation sequence; because positions include punctuation, the number of lexical word targets is lower than the configured sample count.

The runner discovers all UTF-8 `.txt` corpora recursively and reports five evaluation modes:

- **Within-corpus:** train on the first 80% of a corpus and evaluate the held-out final 20%. The split is moved to a whitespace boundary so a word is never divided between training and validation.
- **Cross-corpus:** train on one complete corpus and evaluate every other complete corpus.
- **Size-matched cross-corpus:** for each target, cap the source at the target's 80% training-token count. Larger sources are represented by 16 evenly spaced contiguous segments separated by a sentinel, preventing contexts from crossing segment boundaries.
- **Globally balanced cross-corpus:** cap every source model at the smallest corpus's full word-index token count. This gives every source model the same training-token budget and is the cleanest source-to-source comparison.
- **Combined-training:** train on the target's first 80% plus every other complete corpus, then evaluate the target's held-out final 20%. Corpus boundaries are separated by a sentinel.

All modes use teacher forcing: earlier evaluation tokens are supplied as context, but the model never trains on evaluation text. Context windows are 0, 1, 3, 6, and 12 word-index tokens. A window of zero is the unconditional unigram baseline; context lengths count both words and punctuation.

The CSV identifies the evaluation mode, training corpus, and evaluation corpus, then reports token and lexical-word top-1 accuracy, vocabulary coverage, mean conditional log-probability, and perplexity. Top-1 accuracy counts out-of-vocabulary targets as incorrect. Log-probability and perplexity are calculated only for targets present in the training vocabulary; coverage is reported separately. Word-only metrics exclude punctuation targets.

The globally balanced mode is preferred for comparing source corpora because all source models have the same token budget. Compare combined-training results with the same target's within-corpus baseline to measure whether additional corpora help. More training text can increase coverage without improving top-1 accuracy or perplexity, so interpret all metrics together.

This evaluates predictive consistency, not generated-text quality or semantic understanding. Within-corpus results measure prediction inside a work; cross-corpus results measure transfer between distinct works; combined-training results measure the effect of adding external books to an otherwise unchanged target-corpus training split. Results remain limited by the number and variety of available corpora.


## Repeated-sample transfer inference

The inferential follow-up compares the four source-genre → target-genre transfer groups using paired randomized target positions and a hierarchical block bootstrap:

```sh
dotnet run --project benchmarks/Infinigram.Benchmarks -- --evaluate-transfer-inference
```

The automated workflow uses 2,048 target positions per book, 2,000 bootstrap replicates, seed `20261127`, and context window 3. Override these with `--sample-count`, `--bootstrap-replicates`, `--seed`, and `--context-window`. Use `--output` and `--report-output` to choose output paths.

For every evaluation book, lexical target positions are sampled without replacement within 32 contiguous text blocks. The exact same positions are scored by every external source model for that target, preserving paired comparisons. The evaluator reports globally balanced source training and a target-size-matched control. The globally balanced mode gives every source model the same word-index training-token budget. The size-matched mode caps each source to the target's 80% training-token count, matching the existing transfer benchmark.

The report includes 95% percentile hierarchical bootstrap intervals. Each replicate resamples target books within target genre, source books within source genre (excluding self-transfer for same-genre comparisons), and contiguous target-text blocks. The block draws are shared across source models for each sampled target. The raw CSV stores per-pair block totals so the summary can be recomputed.

The transfer inference reports two lexical-target top-1 metrics from the same predictions and sampled positions:

- **Full-vocabulary top-1:** every learned word and punctuation token remains eligible as the next-token prediction. This preserves the original next-token metric.
- **Lexical-candidate top-1:** punctuation candidates are excluded before selecting the most likely token. This asks which word the source model prefers when the evaluation target is known to be lexical.

Both metrics receive their own paired hierarchical bootstrap intervals. The CSV stores the correct counts and accuracies for each metric per source/target pair and text block. The full-vocabulary score can be zero at context window zero when a source corpus's most frequent token is punctuation; the lexical-candidate score avoids confusing that punctuation preference with its preferred word.


These intervals describe variability across this selected set of books and their text blocks. The corpus set has only three fiction and five nonfiction works, so the intervals do not remove confounding by author, historical period, topic, or text type and should not be treated as proof of a universal genre effect. This benchmark evaluates lexical prediction only; it does not alter production model behavior.


The inferential report also computes the **genre-match interaction** (difference-in-differences):

`(nonfiction→nonfiction − fiction→nonfiction) − (nonfiction→fiction − fiction→fiction)`

This holds target genre constant when measuring the relative advantage of nonfiction sources, then compares that source advantage across target genres. The bootstrap draws target-book samples, shared source-book weights, and paired target-block samples once per replicate so the four cells and interaction retain their dependence.


The automated workflow also runs a **context-window-zero unigram control** with the same sample count and seed as the context-window-three inference run. Because sampling positions are seed-derived independently of context length, this control uses the same held-out lexical targets. Comparing the genre-match interaction between the two runs helps distinguish a source/target effect explained by unigram frequency profiles from one that depends on local context.

The context-zero control must be interpreted using both metrics: the full-vocabulary score can be dominated by a punctuation unigram, while lexical-candidate top-1 isolates the most likely word. Comparing context windows across the same metric is the relevant check for whether local context contributes beyond unigram word frequencies.
