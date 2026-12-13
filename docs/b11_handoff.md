# B11 handoff

B11 covers comparison of final predictions, paired errors and the exploratory bucket sweep. Results use AG News CSV from Xiang Zhang. Train IDs and test IDs are disjoint. The supplied data manifest records 28 exact normalized text overlaps between training and validation and 10 between full training and test. Original membership is retained.

## Results and interpretation

E06 accuracy is 91.2632% with sample standard deviation 0.0921 pp. E07 accuracy is 91.6491% with standard deviation 0.0548 pp. Their differences from paper Table 1 are -0.2368 pp and -0.8509 pp. Signed relative accuracy differences are -0.2588% and -0.9199%.

The paired accuracy gains are 0.482456 ± 0.046209 pp for C++ and 0.385965 ± 0.125058 pp for PyTorch. Corresponding Macro-F1 gains are 0.004861 ± 0.000436 and 0.003888 ± 0.001270 on the 0–1 scale. Both implementations chose learning rates 0.1 and 0.25 for unigram and bigram. These contrasts compare separately tuned configurations. Three seeds describe run variation.

E02 has the highest measured accuracy here at 92.3684%. It is the group TF-IDF and logistic regression baseline. It uses a different representation and parameterization from fastText.

The most frequent two-way confusion for B is Business and Sci/Tech. Across seeds 42,43,44 its counts decrease from 304,293,297 for E06 to 286,284,287 for E07. A possible explanation is topic overlap. This hypothesis requires additional controlled analysis.

The first deterministic regression example, ag_test_000019 at seed 42, describes HP servers and earnings. Its gold label is Sci/Tech, E06 predicts Sci/Tech and E07 Business. Financial and technology terms coexist. This observation alone does not identify a causal bigram. Examples contain full canonical text and run IDs. Selection takes the first five sorted IDs from each error group at seed 42.

## Mechanisms and limitations

The forward computation is token and n-gram IDs → embedding lookup → mean → linear logits → class prediction. Training applies cross entropy directly to logits. Input embeddings are initialized uniformly and output weights at zero. This makes the first embedding gradient zero. Repeated feature occurrences contribute repeatedly to the mean. See minifasttext/model.py, features.py, hashing.py and tests/unit/, together with docs/day3_fasttext.md for upstream implementation mapping.

The active E09 plan is recorded in [the approved scope decision](e09_scope_decision.md) and [scope version 2](e09_scope_v2.json). It supersedes the earlier E09 grid and training pool.

H1 concerns collisions. E09 uses train_fit and validation, seed 42, buckets 100K/1M/5M/10M, fixed learning rate 0.25. This differs from the earlier proposed five-value grid on full training. It reuses the matching Day 4 reference and keeps analysis separate from final test. 1M→10M gains 0.125 validation pp, 15 correct examples, while model.bin increases about 343.32 MiB. Collision details count distinct bigram types including EOS. The metric 1-U/M differs from the number of buckets containing multiple types. Shared parameters and memory both change, so the observed trend does not isolate causation. A possible improvement assigns dedicated IDs to common bigrams, with a validation study of the memory tradeoff.

H2 concerns order. The strings a b a c a and a c a b a have the same multiset of unigram and bigram features including EOS. Existing feature tests verify that equality. The audit also loaded all six models and found probability differences at most 1.19e-7 for this pair. This illustrates the representation mechanism. Positional features are a possible improvement to evaluate on validation.

C++ Windows CLI wall time and PyTorch WSL2 subprocess wall time have different boundaries. Report these measurements separately. A matched benchmark remains unperformed and is outside this B11 delivery. Differences from paper can plausibly reflect preprocessing, initialization, scheduling and software versions. These are hypotheses. Upstream v0.9.2 is a pinned reference version, whose identity with the code behind the 2017 results has not been established.

## Retrieval and evidence

README explains data preparation and the B11 commands. manifests/b11_delivery.json pins input and output bytes. Training provenance remains original, including its dirty working tree flag. Windows CRLF and Linux LF can change hashes of metadata. Preserve original hashes and establish the reason for differences before accepting normalization.

B12 cross-running is excluded. Report, video, contribution percentages and AI use declarations belong to the final group submission. This handoff supplies the B11 evidence needed for that work.
