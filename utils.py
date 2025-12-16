import math


class WarmupScheduler:
    def __init__(self, optimizer, d_model, warmup_steps):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self._step = 0

    def step(self):
        self._step += 1
        lr = self._get_lr()
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def _get_lr(self):
        step = max(self._step, 1)
        scale = self.d_model ** -0.5
        lr = scale * min(step ** -0.5, step * self.warmup_steps ** -1.5)
        return lr


class LabelSmoothingLoss:
    def __init__(self, vocab_size, padding_idx, smoothing=0.1):
        self.vocab_size = vocab_size
        self.padding_idx = padding_idx
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def __call__(self, output, target):
        import torch
        import torch.nn.functional as F

        output = output.contiguous().view(-1, self.vocab_size)
        target = target.contiguous().view(-1)

        true_dist = torch.zeros_like(output)
        true_dist.fill_(self.smoothing / (self.vocab_size - 2))
        true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
        true_dist[:, self.padding_idx] = 0

        mask = target == self.padding_idx
        true_dist[mask] = 0

        loss = -true_dist * F.log_softmax(output, dim=-1)
        loss = loss.sum(dim=-1)

        non_pad = (~mask).sum().item()
        if non_pad > 0:
            return loss.sum() / non_pad
        return loss.sum()
