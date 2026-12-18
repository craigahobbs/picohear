# Licensed under the MIT License
# https://github.com/craigahobbs/picohear/blob/main/LICENSE

"""
PicoHear's training - a small network that hears phones, trained on synthetic speech (tools/speech.js), measured on
voices it never hears (tools/testset.js).

- features.py - the front end: 16 kHz audio to log-mel frames, each band's mean removed (the microphone's coloring)
- augment.py - the training speech's variation, generated: speed, vocal tract length, reverb, and noise
- model.py - the network: log-mel frames to phone scores every 20 ms
- data.py - the clips (their manifests), the phones, and the batches
- train.py - the training (CTC) and its measurements (phone error rate)
"""
