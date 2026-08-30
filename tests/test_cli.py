import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from labelaudit import main


class CliTest(unittest.TestCase):
    def make_file(self, payloads):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / 'train.jsonl'
        text = chr(10).join(json.dumps(item) for item in payloads)
        path.write_text(text + chr(10), encoding='utf-8')
        return path

    def make_raw_file(self, text):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / 'train.jsonl'
        path.write_text(text, encoding='utf-8')
        return path

    def test_json_output(self):
        path = self.make_file([
            {'text': 'A', 'label': 'cat'},
            {'text': 'B', 'label': 'dog'},
        ])
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main([str(path), '--min-count', '2', '--format', 'json'])
        payload = json.loads(stdout.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(payload['total_records'], 2)
        self.assertEqual(len(payload['rare_labels']), 2)

    def test_fail_on_rare(self):
        path = self.make_file([{'text': 'A', 'label': 'cat'}])
        with redirect_stdout(io.StringIO()):
            code = main([str(path), '--min-count', '2', '--fail-on-rare'])
        self.assertEqual(code, 1)

    def test_fail_on_conflicts(self):
        path = self.make_file([
            {'text': 'A', 'label': 'cat'},
            {'text': 'a', 'label': 'dog'},
        ])
        with redirect_stdout(io.StringIO()):
            code = main([str(path), '--fail-on-conflicts'])
        self.assertEqual(code, 1)

    def test_missing_file_returns_two(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            code = main(['/no/such/train.jsonl'])
        self.assertEqual(code, 2)
        self.assertIn('cannot read', stderr.getvalue())

    def test_invalid_json_returns_two(self):
        path = self.make_raw_file('not-json' + chr(10))
        stderr = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            code = main([str(path)])
        self.assertEqual(code, 2)
        self.assertIn('invalid JSON', stderr.getvalue())


if __name__ == '__main__':
    unittest.main()
