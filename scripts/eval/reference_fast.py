#!/usr/bin/env python3
"""Exact likelihood recovery: project only continuation positions, then verify parity."""
import reference


class RecoveryModel(reference.Model):
    def __init__(self, pin):
        super().__init__(pin)
        self.checked = False

    def score(self, items):
        # Use the same BPE split, native position IDs, next-token slices and
        # character normalization. Left-pad to place the scored tail last.
        torch = self.torch
        tokens = []
        for query, choice in items:
            context = query.rstrip()
            cont = query[len(context):] + choice
            full = self.tokenizer.encode(context + cont, add_special_tokens=False)
            prefix = self.tokenizer.encode(context, add_special_tokens=False)
            offset = next((i for i, (a, b) in enumerate(zip(full, prefix)) if a != b), len(prefix))
            if not offset or offset >= len(full) or len(full) > reference.PROTOCOL['context_tokens']:
                raise ValueError('invalid scoring boundary or context overflow')
            tokens.append((full, offset))
        width = max(len(ids) for ids, _ in tokens)
        keep = max(len(ids) - offset for ids, offset in tokens) + 1
        inputs = torch.tensor([[self.pad] * (width-len(ids)) + ids for ids, _ in tokens])
        mask = torch.tensor([[0] * (width-len(ids)) + [1] * len(ids) for ids, _ in tokens])
        positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
        scores = []
        with torch.inference_mode():
            logits = self.model(inputs, attention_mask=mask, position_ids=positions,
                                num_logits_to_keep=keep).logits
            for i, ((ids, offset), (_, choice)) in enumerate(zip(tokens, items)):
                n = len(ids) - offset
                sl = logits[i, -n-1:-1]
                targets = inputs[i, -n:]
                logprobs = sl.gather(1, targets[:, None]).squeeze(1) - sl.logsumexp(dim=1)
                scores.append(logprobs.sum().item() / len(choice.removeprefix(' ')))
        # Validate real pinned-model output on the first batch of each cell.
        # Use the original scorer for groups close enough to flip under rounding.
        near_tie = any(abs(a-b) < 0.0001 for i,a in enumerate(scores) for b in scores[i+1:])
        if not self.checked or near_tie:
            original = list(super().score(items))
            if not self.checked:
                delta = max(abs(a-b) for a,b in zip(scores, original))
                if not delta <= 0.00005:
                    raise ValueError(f'likelihood optimization failed parity: max score delta {delta:.8g}')
                print(f'Likelihood optimization parity: max score delta = {delta:.8g}', flush=True)
                self.checked = True
            scores = original
        yield from scores


if __name__ == '__main__':
    reference.Model = RecoveryModel
    reference.main()
