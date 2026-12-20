"""Limit only the first reasoning block of new tokens during a diagnostic decode."""


class ThoughtCap:
    def __init__(self, width, close, eos, *, limit=2048):
        if width < 1 or limit < 1 or eos == close:
            raise ValueError("Invalid reasoning boundary")
        self.width = width
        self.close = close
        self.eos = eos
        self.limit = limit
        self.forced = set()

    def __call__(self, input_ids, scores):
        # No work on the normal decoding path. Ignore closes in earlier turns.
        if input_ids.size(1) != self.width + self.limit:
            return scores
        for i, tokens in enumerate(input_ids[:, self.width :].tolist()):
            if self.close not in tokens and self.eos not in tokens:
                if scores[i].argmax().item() != self.close:
                    self.forced.add(i)
                scores[i].fill_(-float("inf"))
                scores[i, self.close] = 0
        return scores
