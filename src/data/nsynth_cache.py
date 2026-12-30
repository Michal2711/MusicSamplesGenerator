"""Streams NSynth from the web and keeps it in memory as uint8 log-mel spectrograms.

The archive is never written to disk, so 24 GB of NSynth fits on a free Kaggle machine.
"""
import io
import tarfile
import time
import urllib.request
import wave

import numpy as np
import torch

from features.logmel import FRAMES, N_MELS, wave_to_logmel

URL = ('https://storage.googleapis.com/download.magenta.tensorflow.org/'
       'datasets/nsynth/nsynth-{split}.jsonwav.tar.gz')
FAMILIES = ['bass', 'brass', 'flute', 'guitar', 'keyboard', 'mallet', 'organ', 'reed', 'string', 'vocal']
PITCHES = list(range(24, 85))
FEATURES = {
    'instrument': {'order': 0, 'values': FAMILIES},
    'pitch': {'order': 1, 'values': PITCHES},
}


def parse_name(name: str) -> tuple[int, int] | None:
    """'guitar_acoustic_010-097-025.wav' -> (family, pitch), or None if we don't use this note."""
    if not name.endswith('.wav'):
        return None
    instrument, pitch, _ = name.split('/')[-1][:-4].rsplit('-', 2)
    family, source, _ = instrument.rsplit('_', 2)
    if family not in FAMILIES or int(pitch) not in PITCHES:
        return None
    # NSynth has almost no acoustic basses and organs, so those two also use electronic ones
    if source != 'acoustic' and not (source == 'electronic' and family in ('bass', 'organ')):
        return None
    return FAMILIES.index(family), PITCHES.index(int(pitch))


def load_nsynth(split: str, device: torch.device, per_family: int = 10000,
                max_minutes: float = 40, path: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns uint8 spectrograms (n, N_MELS, FRAMES) and labels (n, 2): family and pitch index."""
    source = open(path, 'rb') if path else urllib.request.urlopen(URL.format(split=split), timeout=60)
    start, last_print = time.time(), time.time()
    counts = np.zeros(len(FAMILIES), dtype=int)
    specs, labels, waves = [], [], []

    def flush() -> None:
        batch = torch.from_numpy(np.stack(waves)).to(device).float() / 32768
        specs.append(((wave_to_logmel(batch) + 1) * 127.5).round().byte().cpu())
        waves.clear()

    try:
        with source, tarfile.open(fileobj=source, mode='r|gz') as archive:
            for member in archive:
                label = parse_name(member.name)
                if label is not None and counts[label[0]] < per_family:
                    with wave.open(io.BytesIO(archive.extractfile(member).read())) as f:
                        samples = np.frombuffer(f.readframes(64000), dtype=np.int16)
                    if len(samples) == 64000:
                        counts[label[0]] += 1
                        labels.append(label)
                        waves.append(samples)
                        if len(waves) == 256:
                            flush()
                if time.time() - last_print > 60:
                    last_print = time.time()
                    print(f'  {(last_print - start) / 60:.0f} min, {len(labels)} notes', flush=True)
                if (time.time() - start) / 60 > max_minutes:
                    print('  time limit reached, using the notes loaded so far')
                    break
    except (OSError, EOFError, tarfile.TarError) as error:  # the notes are shuffled, a part is fine
        print(f'  download interrupted ({error!r}), using the notes loaded so far')
    if waves:
        flush()
    if len(labels) < 500:
        raise RuntimeError(f'Only {len(labels)} notes loaded. Is Internet turned on in the notebook?')

    print(f'{split}: {len(labels)} notes in {(time.time() - start) / 60:.1f} min;',
          dict(zip(FAMILIES, counts.tolist())), flush=True)
    return torch.cat(specs), torch.tensor(labels)
