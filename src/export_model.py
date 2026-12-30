"""Turns a training checkpoint into a small model file for the Streamlit application.

python export_model.py C:/Users/me/Downloads/checkpoint.pt
"""
import os
import sys

import torch

from models.PGAN_model.PDiscriminator import PDiscriminator
from models.PGAN_model.PGenerator import PGenerator

DEPTHS = [256, 256, 128, 64, 32, 16]
LATENT = 256
OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      '../models/saved_models/WPGAN/WPGAN-GP-nsynth.pt')


def export(checkpoint: str, output: str = OUTPUT) -> None:
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if state['stage'] != len(DEPTHS) - 1:
        raise SystemExit('This checkpoint has not reached the full resolution yet, use checkpoint.pt')
    size = (8, 4)
    features = state['ema']['base_block.0.0.weight'].shape[0] - LATENT
    generator = PGenerator(DEPTHS[0], size, LATENT, normalization=False, feature_size=features)
    discriminator = PDiscriminator(DEPTHS[0], size, feature_size=features, mini_batch_normalization=True)
    for depth in DEPTHS[1:]:
        generator.add_next_block(depth)
        discriminator.add_next_block(depth)
    generator.load_state_dict(state['ema'])  # the averaged generator sounds better than the last one
    discriminator.load_state_dict(state['discriminator'])
    generator.set_alpha(1)
    discriminator.set_alpha(1)
    torch.save({'generator': generator.cpu().eval(), 'discriminator': discriminator.cpu()}, output)
    print(f'Saved {os.path.normpath(output)} ({os.path.getsize(output) / 1e6:.0f} MB)')


if __name__ == '__main__':
    export(sys.argv[1])
