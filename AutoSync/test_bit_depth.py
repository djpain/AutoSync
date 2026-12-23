"""Rendered FLAC bit depth: 24 by default, opt-in 16 with triangular dither."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

SR = 48000


def probe(path):
    info = json.loads(subprocess.run(
        ['ffprobe', '-v', 'error', '-show_entries',
         'stream=sample_fmt,bits_per_raw_sample,channels', '-of', 'json', str(path)],
        capture_output=True, text=True, check=True).stdout)
    return info['streams'][0]


def decode_i16(path):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 's16le', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).reshape(-1, 2)


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'needs ffmpeg')
class RenderBitDepth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import autosync
        cls.autosync = autosync
        cls.dir = Path(tempfile.mkdtemp())
        rng = np.random.default_rng(5)
        noise = rng.standard_normal(2 * SR + 8)
        k = np.hanning(9)
        k /= k.sum()
        mono = np.convolve(noise, k, mode='same')[4:4 + 2 * SR]
        cls.src = np.stack([mono, mono * .8], axis=1)
        cls.src = np.clip(np.round(cls.src * 8000), -32768, 32767).astype(np.int16)
        cls.wav = cls.dir / 'source.wav'
        wavfile.write(cls.wav, SR, cls.src)
        cls.plan = dict(duration=2.0, audio=str(cls.wav), audio_stream=0,
                        segments=[dict(kind='audio', target_start=0.0, target_end=2.0,
                                       source_start=0.0, speed=1.0)], review=[])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def render(self, name, **kw):
        out = self.dir / name
        out.mkdir()
        return self.autosync.render(self.plan, out, False, **kw)

    def test_default_is_24_bit(self):
        flac = self.render('d24')
        st = probe(flac)
        self.assertEqual(st['sample_fmt'], 's32')
        self.assertEqual(int(st['bits_per_raw_sample']), 24)

    def test_16_bit_with_triangular_dither(self):
        flac = self.render('d16', bit_depth=16)
        st = probe(flac)
        self.assertEqual(st['sample_fmt'], 's16')
        self.assertEqual(int(st['bits_per_raw_sample']), 16)
        got = decode_i16(flac)
        self.assertEqual(got.shape, self.src.shape)
        delta = got.astype(np.int32) - self.src.astype(np.int32)
        self.assertLessEqual(int(np.max(np.abs(delta))), 1)
        # Triangular dither makes most samples differ by one LSB from a plain
        # 16-bit copy of the source; without dither delta would be all zero.
        self.assertGreater(float(np.mean(delta != 0)), .1)

    def test_invalid_bit_depth_rejected(self):
        with self.assertRaises(RuntimeError):
            self.render('bad', bit_depth=12)

    def test_cli_render_plan_propagates_bit_depth(self):
        out = self.dir / 'cli'
        out.mkdir()
        plan = out / 'plan.json'
        plan.write_text(json.dumps(self.plan))
        r = subprocess.run([sys.executable, str(Path(self.autosync.__file__).resolve()),
                            '--render-plan', str(plan), '--bit-depth', '16'],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        st = probe(out / 'synced.flac')
        self.assertEqual(st['sample_fmt'], 's16')
        self.assertEqual(int(st['bits_per_raw_sample']), 16)


if __name__ == '__main__':
    unittest.main()
