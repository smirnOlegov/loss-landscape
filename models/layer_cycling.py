from torch import nn


class LayerCyclingWrapper(nn.Module):
    def __init__(self, block, n_repeats):
        super().__init__()
        if n_repeats < 1:
            raise ValueError("n_repeats must be at least 1")
        self.block = block
        self.n_repeats = n_repeats

    def forward(self, inputs):
        outputs = inputs
        for _ in range(self.n_repeats):
            outputs = self.block(outputs)
        return outputs
