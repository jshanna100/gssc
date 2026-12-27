import unittest

import mne
import numpy as np

from gssc.utils import prepare_inst


class TestPrepareInst(unittest.TestCase):
    def test_complete_and_partial_epochs(self):
        sfreq = 256
        samples = 30 * sfreq
        info = mne.create_info(["EEG"], sfreq, "eeg")
        for extra in (0, 1, 2 * sfreq):
            raw = mne.io.RawArray(np.zeros((1, 3 * samples + extra)), info,
                                  first_samp=100, verbose=False)
            for cut in ("back", "front"):
                with self.subTest(extra=extra, cut=cut):
                    epochs, start = prepare_inst(raw, 2560, cut)
                    offset = extra if cut == "front" else 0
                    self.assertEqual(epochs.get_data().shape, (3, 1, 2560))
                    self.assertEqual(start, offset / sfreq)
                    np.testing.assert_array_equal(
                        epochs.events[:, 0],
                        100 + offset + np.arange(3) * samples)
                    self.assertEqual(raw.n_times, 3 * samples + extra)
