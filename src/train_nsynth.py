"""Trains the conditional WGAN-GP on NSynth within a time limit. Run it from the src directory.

python train_nsynth.py --hours 8 --out ../runs/nsynth
python train_nsynth.py --hours 8 --out ../runs/nsynth --resume ../runs/nsynth/checkpoint.pt
"""
import argparse
import copy
import json
import math
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.nsynth_cache import FAMILIES, FEATURES, PITCHES, load_nsynth
from features.logmel import logmel_to_wave
from models.WGAN_model.WPGAN_GP import WPGAN_GP

DEPTHS = [256, 256, 128, 64, 32, 16]
STAGE_SHARE = [0.03, 0.05, 0.08, 0.14, 0.25, 0.45]  # share of the planned time per resolution
BATCH = [64, 64, 64, 64, 32, 32]
LATENT = 256
EMA = 0.999


def one_hot(labels: torch.Tensor) -> torch.Tensor:
    return torch.cat([F.one_hot(labels[:, 0], len(FAMILIES)),
                      F.one_hot(labels[:, 1], len(PITCHES))], dim=1).float()


def generate(generator: nn.Module, labels: torch.Tensor, seed: int | None = None) -> torch.Tensor:
    rng = None if seed is None else torch.Generator().manual_seed(seed)
    device = next(generator.parameters()).device
    z = torch.randn(len(labels), LATENT, generator=rng)
    x = torch.cat([z, one_hot(labels.cpu())], dim=1)[..., None, None].to(device)
    with torch.no_grad():
        return torch.cat([generator(part) for part in x.split(32)])


def stage_at(progress: float) -> tuple[int, float]:
    """Resolution stage and fade-in alpha at this share (0-1) of the planned training."""
    begin = 0.0
    for stage, share in enumerate(STAGE_SHARE):
        if progress < begin + share or stage == len(STAGE_SHARE) - 1:
            alpha = 1.0 if stage == 0 else min(1.0, 2 * (progress - begin) / share)
            return stage, alpha
        begin += share
    raise AssertionError


def save_preview(generator: nn.Module, path: str) -> None:
    labels = torch.tensor([[i, PITCHES.index(60)] for i in range(len(FAMILIES))])
    images = generate(generator, labels, seed=0).cpu().numpy()[:, 0]
    fig, axes = plt.subplots(2, 5, figsize=(15, 7))
    for ax, image, name in zip(axes.flat, images, FAMILIES):
        ax.imshow(image, origin='lower', aspect='auto', cmap='magma', vmin=-1, vmax=1)
        ax.set_title(name)
        ax.axis('off')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def classifier(outputs: int) -> nn.Module:
    layers, channels = [], 1
    for width in (16, 32, 64, 128):
        layers += [nn.Conv2d(channels, width, 3, stride=2, padding=1), nn.BatchNorm2d(width), nn.ReLU()]
        channels = width
    return nn.Sequential(*layers, nn.AdaptiveMaxPool2d((8, 1)), nn.Flatten(), nn.Linear(8 * 128, outputs))


def evaluate(generator: nn.Module, specs: torch.Tensor, labels: torch.Tensor, minutes: float) -> dict:
    """A separate network learns the instruments from real notes, then listens to generated ones."""
    device, held_out = specs.device, max(200, len(specs) // 20)
    net = classifier(len(FAMILIES) + len(PITCHES)).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    family, pitch = labels[:, 0], labels[:, 1]
    split = [len(FAMILIES), len(PITCHES)]

    end = time.time() + minutes * 60
    while time.time() < end:
        idx = torch.randint(held_out, len(specs), (64,), device=device)
        a, b = net(specs[idx, None].float() / 127.5 - 1).split(split, dim=1)
        loss = F.cross_entropy(a, family[idx]) + F.cross_entropy(b, pitch[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    def accuracy(images: torch.Tensor, target: torch.Tensor) -> dict:
        with torch.no_grad():
            a, b = torch.cat([net(part) for part in images.split(64)]).split(split, dim=1)
        near = (b.argmax(1) - target[:, 1]).abs() <= 1
        return {'instrument': round((a.argmax(1) == target[:, 0]).float().mean().item(), 3),
                'pitch_within_1': round(near.float().mean().item(), 3)}

    net.eval()
    target = labels[:held_out][:1000]
    fake = generate(generator, target, seed=1)
    return {'real_notes': accuracy(specs[:len(target), None].float() / 127.5 - 1, target),
            'generated_notes': accuracy(fake, target),
            'chance_instrument': 1 / len(FAMILIES)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--hours', type=float, default=8, help='training time of this session')
    parser.add_argument('--plan-hours', type=float, help='time to reach full resolution and finish (default: --hours)')
    parser.add_argument('--out', default='../runs/nsynth')
    parser.add_argument('--resume', help='checkpoint.pt of an earlier session')
    parser.add_argument('--split', default='train', choices=['train', 'valid', 'test'])
    parser.add_argument('--archive', help='local nsynth-*.jsonwav.tar.gz instead of a download')
    parser.add_argument('--per-family', type=int, default=10000)
    parser.add_argument('--eval-minutes', type=float, default=4)
    parser.add_argument('--lr', type=float, default=2e-4)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    gan = WPGAN_GP(
        c=0.01, n_critic=1, lambda_gp=10, latent_dim=LATENT, output_dim=1, lr=args.lr, loss='WGAN',
        batch_size=32, gpu=True, depths=DEPTHS, normalization=False, mini_batch_normalization=True,
        epsilon_D=0.001, acgan=True, feature_size=len(FAMILIES) + len(PITCHES), features_keys_order=FEATURES)
    print('Device:', torch.cuda.get_device_name() if gan.device.type == 'cuda' else 'CPU', flush=True)

    specs, labels = load_nsynth(args.split, gan.device, args.per_family, path=args.archive)
    order = torch.randperm(len(specs), generator=torch.Generator().manual_seed(0))
    specs, labels = specs[order].to(gan.device), labels[order].to(gan.device)
    held_out = max(200, len(specs) // 20)  # these notes are only used by evaluate()
    # every instrument is drawn equally often, also the rare ones
    weights = 1.0 / torch.bincount(labels[held_out:, 0], minlength=len(FAMILIES)).clamp(min=1)[labels[held_out:, 0]]

    trained, steps, plan = 0.0, 0, (args.plan_hours or args.hours) * 3600
    ema = copy.deepcopy(gan.generator)
    if args.resume:
        state = torch.load(args.resume, map_location=gan.device, weights_only=False)
        for stage in range(1, state['stage'] + 1):
            gan.add_new_block(DEPTHS[stage])
        gan.generator.load_state_dict(state['generator'])
        gan.discriminator.load_state_dict(state['discriminator'])
        gan.optimizer_G.load_state_dict(state['optimizer_G'])
        gan.optimizer_D.load_state_dict(state['optimizer_D'])
        ema = copy.deepcopy(gan.generator)
        ema.load_state_dict(state['ema'])
        trained, steps, plan = state['trained'], state['steps'], state['plan']
        print(f'Resumed after {trained / 3600:.2f} h, step {steps}', flush=True)

    def save() -> None:
        state = {'stage': len(gan.generator.blocks), 'trained': trained, 'steps': steps, 'plan': plan,
                 'generator': gan.generator.state_dict(), 'discriminator': gan.discriminator.state_dict(),
                 'ema': ema.state_dict(), 'optimizer_G': gan.optimizer_G.state_dict(),
                 'optimizer_D': gan.optimizer_D.state_dict()}
        torch.save(state, f'{args.out}/checkpoint.tmp')
        os.replace(f'{args.out}/checkpoint.tmp', f'{args.out}/checkpoint.pt')
        ema.alpha = gan.generator.alpha
        save_preview(ema, f'{args.out}/preview_{trained / 3600:05.2f}h.png')

    before, session = trained, time.time()
    batches, last_log, last_save = iter(()), 0.0, time.time()
    while time.time() - session < args.hours * 3600:
        trained = before + time.time() - session
        stage, alpha = stage_at(trained / plan)
        if stage > len(gan.generator.blocks):
            if steps:
                save()
                os.replace(f'{args.out}/checkpoint.pt', f'{args.out}/checkpoint_stage{len(gan.generator.blocks)}.pt')
            gan.add_new_block(DEPTHS[len(gan.generator.blocks) + 1])
            old, ema = ema.state_dict(), copy.deepcopy(gan.generator)
            ema.load_state_dict(old, strict=False)  # the new block starts from the new weights
            batches, last_log = iter(()), 0.0
            continue
        if stage > 0:
            gan.update_alpha(alpha)

        idx = next(batches, None)
        if idx is None:
            drawn = torch.multinomial(weights, 64 * BATCH[stage], replacement=True) + held_out
            batches = iter(drawn.split(BATCH[stage]))
            continue
        real = specs[idx, None].float() / 127.5 - 1
        real = F.interpolate(real, size=gan.generator.get_output_size(), mode='area')
        d_loss, g_loss, _ = gan.optimize_parameters(real, one_hot(labels[idx]))
        steps += 1
        with torch.no_grad():
            for average, current in zip(ema.parameters(), gan.generator.parameters()):
                average.lerp_(current, 1 - min(EMA, steps / (steps + 10)))

        if time.time() - last_log > 60:
            last_log = time.time()
            d_value, g_value = d_loss.item(), g_loss.item()
            # how much the sound changes with the noise; close to 0 means that the generator ignores it
            variety = generate(gan.generator, labels[:1].repeat(16, 1)).std(dim=0).mean().item()
            print(f'{trained / 3600:5.2f} h  step {steps:7d}  {tuple(real.shape[-2:])}  alpha {alpha:.2f}  '
                  f'critic {d_value:8.2f}  generator {g_value:8.2f}  variety {variety:.3f}', flush=True)
            if not (math.isfinite(d_value) and math.isfinite(g_value)):
                print('Training diverged, stopping. Going back to the last checkpoint.')
                state = torch.load(f'{args.out}/checkpoint.pt', map_location=gan.device, weights_only=False)
                ema.load_state_dict(state['ema'])
                break
        if time.time() - last_save > 900:
            last_save = time.time()
            save()
    else:
        save()

    ema.alpha = gan.generator.alpha
    gan.generator = ema.eval()
    torch.save({'generator': gan.generator, 'discriminator': gan.discriminator,
                'optimizer_G_state_dict': gan.optimizer_G.state_dict(),
                'optimizer_D_state_dict': gan.optimizer_D.state_dict()}, f'{args.out}/WPGAN-GP-nsynth')

    os.makedirs(f'{args.out}/samples', exist_ok=True)
    if len(ema.blocks) == len(DEPTHS) - 1:
        for i, name in enumerate(FAMILIES):
            notes = torch.tensor([[i, PITCHES.index(p)] for p in (48, 60, 72)])
            for note, image in zip((48, 60, 72), generate(ema, notes, seed=0).cpu().numpy()[:, 0]):
                audio = logmel_to_wave(image)
                sf.write(f'{args.out}/samples/{name}_{note}.wav', audio / max(1e-6, np.abs(audio).max()) * 0.9, 16000)
            match = (labels[:, 0] == i).nonzero()
            if len(match):  # a real note through the same spectrogram, to compare
                audio = logmel_to_wave(specs[match[0, 0]].cpu().numpy() / 127.5 - 1)
                sf.write(f'{args.out}/samples/{name}_REAL.wav', audio / max(1e-6, np.abs(audio).max()) * 0.9, 16000)
        result = evaluate(ema, specs, labels, args.eval_minutes)
        print('RESULT', json.dumps(result, indent=2))
        with open(f'{args.out}/result.json', 'w') as f:
            json.dump(result, f, indent=2)


if __name__ == '__main__':
    main()
