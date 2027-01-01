import unittest
import vstab


class StreamTest(unittest.TestCase):
    def test_packed(self):
        with self.assertRaises(ValueError):
            vstab.Stream(127, 96, vstab.NV12)
        for fmt, scale in enumerate((2, 6, 8, 8, 3)):
            with vstab.Stream(128, 96, fmt) as stream:
                with self.assertRaises(ValueError):
                    stream.push(b'x')
                frames = []
                for n in range(12):
                    frame = bytes([n + 1]) * (128 * 96 * scale // 2)
                    result = stream.push(frame)
                    self.assertEqual(result is None, n < 10)
                    if result:
                        frames.append(result)
                frames.extend(iter(stream.flush, None))
                self.assertEqual(len(frames), 12)
                for n, result in enumerate(frames):
                    self.assertEqual(len(result.pixels), 64 * 32 * scale // 2)
                    self.assertEqual(result.pixels[0], n + 1)
                with self.assertRaises(RuntimeError):
                    stream.push(frame)
            with self.assertRaises(RuntimeError):
                stream.flush()
