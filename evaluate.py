import re
import collections


def compute_bleu(reference, hypothesis, max_n=4):
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()

    if len(hyp_tokens) == 0:
        return 0.0

    brevity_penalty = min(1.0, len(hyp_tokens) / max(len(ref_tokens), 1))

    precisions = []
    for n in range(1, max_n + 1):
        ref_ngrams = collections.Counter()
        hyp_ngrams = collections.Counter()

        for i in range(len(ref_tokens) - n + 1):
            ngram = tuple(ref_tokens[i : i + n])
            ref_ngrams[ngram] += 1

        for i in range(len(hyp_tokens) - n + 1):
            ngram = tuple(hyp_tokens[i : i + n])
            hyp_ngrams[ngram] += 1

        clipped = sum(min(hyp_ngrams[ng], ref_ngrams[ng]) for ng in hyp_ngrams)
        total = max(sum(hyp_ngrams.values()), 1)
        precisions.append(clipped / total)

    if any(p == 0 for p in precisions):
        return 0.0

    import math

    log_avg = sum(math.log(p) for p in precisions) / max_n
    bleu = brevity_penalty * math.exp(log_avg)

    return bleu


def evaluate_translations(references, hypotheses):
    scores = []
    for ref, hyp in zip(references, hypotheses):
        score = compute_bleu(ref, hyp)
        scores.append(score)

    avg_bleu = sum(scores) / max(len(scores), 1)
    return avg_bleu, scores
