import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from labelaudit import main


class EdgeCaseTest(unittest.TestCase):
    def test_negative_min_count_exits_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'train.jsonl'
            path.write_text(json.dumps({'text': 'A', 'label': 'cat'}) + chr(10), encoding='utf-8')
            stderr = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
                code = main([str(path), '--min-count', '-1'])
        self.assertEqual(code, 2)
        self.assertIn('min-count', stderr.getvalue())


if __name__ == '__main__':
    unittest.main()
