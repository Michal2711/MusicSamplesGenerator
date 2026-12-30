import torch
import random

def init_seed(rand_seed=True):
    if not rand_seed:
        seed = random.randint(0, 9999)
    else:
        seed = 0

    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# simplified solution from DrumGAN model
def miniBatchStdDev(x, subGroupSize=4):
    r"""
    Add a minibatch standard deviation channel to the current layer.
    In other words:
        1) Compute the standard deviation of the feature map over the minibatch
        2) Get the mean, over all pixels and all channels of thsi ValueError
        3) expand the layer and cocatenate it with the input

    Args:

        - x (tensor): previous layer
        - subGroupSize (int): size of the mini-batches on which the standard deviation
        should be computed
    """
    size = x.size(0)
    if size % subGroupSize != 0:
        subGroupSize = size

    if size > 1:
        # samples of one group lie next to each other: (groups, subGroupSize, ...)
        groups = x.reshape(-1, subGroupSize, *x.shape[1:])
        std = torch.sqrt(groups.var(dim=1, unbiased=False) + 1e-8)
        std = std.flatten(1).mean(dim=1).repeat_interleave(subGroupSize)
    else:
        std = x.new_zeros(size)

    std = std.view(-1, *[1] * (x.dim() - 1)).expand(-1, 1, *x.shape[2:])
    return torch.cat([x, std], dim=1)
