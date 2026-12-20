# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

"""
PicoHear's training - a small network that hears phones, trained on people's speech (tools/people.js) and synthetic
speech (tools/speech.js), measured on people and voices it never hears (tools/testset.js).

- features.py - the front end: 16 kHz audio to log-mel frames, each band's mean removed (the microphone's coloring)
- augment.py - the training speech's variation, generated: speed, vocal tract length, reverb, and noise
- model.py - the network: log-mel frames to phone scores every 20 ms
- data.py - the clips (their manifests), the phones, and the batches
- train.py - the training (CTC) and its measurements (phone error rate)
- evaluate.py - a trained model's phone error rate on each measurement set
- outputs.py - a trained model's phone log-probabilities for a measurement set (tools/wer.js)
- export.py - a trained model for lib/model.js (build/model/picohear.safetensors - lib/models/networkModel.js)
"""

import torch


# The device the training runs on - Apple silicon's GPU (MPS) if there is one, else the CPU
def training_device():
    return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
