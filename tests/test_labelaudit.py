import json
import tempfile
import unittest
from pathlib import Path

from labelaudit import (
    AuditError,
    Record,
    audit,
    connect,
    conflicting_duplicates,
    iter_records,
    label_counts,
    load_records,
    normalize_text,
    parse_record,
    render_text,
)


class NormalizeTextTest(unittest.TestCase):
    def test_collapses_whitespace_and_case(self):
        self.assertEqual(normalize_text('  Hello' + chr(9) + 'World  '), 'hello world')


class ParseRecordTest(unittest.TestCase):
    def test_reads_alias_fields(self):
        record = parse_record({'input': '  A cat  ', 'class': 'animal'}, 4)
        self.assertEqual(record.label, 'animal')
        self.assertEqual(record.text, 'A cat')
        self.assertEqual(record.text_key, 'a cat')
        self.assertEqual(record.line, 4)

    def test_rejects_missing_label(self):
        with self.assertRaises(AuditError):
            parse_record({'text': 'A cat'}, 1)

    def test_rejects_non_object(self):
        with self.assertRaises(AuditError):
            parse_record(['A cat'], 2)


class IterRecordsTest(unittest.TestCase):
    def test_skips_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'train.jsonl'
            path.write_text(chr(10) + json.dumps({'text': 'A', 'label': 'x'}) + chr(10), encoding='utf-8')
            records = list(iter_records(path))
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].label, 'x')

    def test_reports_invalid_json_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'train.jsonl'
            path.write_text(json.dumps({'text': 'A', 'label': 'x'}) + chr(10) + 'not-json' + chr(10), encoding='utf-8')
            with self.assertRaises(AuditError) as caught:
                list(iter_records(path))
        self.assertIn('line 2', str(caught.exception))


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.connection = connect()
        records = [
            Record(1, 'cat', 'Hello', 'hello'),
            Record(2, 'cat', 'hello ', 'hello'),
            Record(3, 'dog', 'Hello', 'hello'),
            Record(4, 'bird', 'Other', 'other'),
        ]
        load_records(self.connection, records)

    def tearDown(self):
        self.connection.close()

    def test_counts_labels(self):
        counts = label_counts(self.connection)
        self.assertEqual([(item.label, item.count) for item in counts], [('cat', 2), ('bird', 1), ('dog', 1)])

    def test_finds_conflicting_duplicates(self):
        conflicts = conflicting_duplicates(self.connection)
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0].labels, ('cat', 'dog'))
        self.assertEqual(conflicts[0].count, 3)

    def test_audit_marks_rare_labels(self):
        report = audit(self.connection, 2)
        self.assertEqual(report['total_records'], 4)
        rare = {(item['label'], item['count']) for item in report['rare_labels']}
        self.assertEqual(rare, {('bird', 1), ('dog', 1)})

    def test_rejects_negative_min_count(self):
        with self.assertRaises(AuditError):
            audit(self.connection, -1)

    def test_render_text_mentions_conflict(self):
        text = render_text(audit(self.connection, 2))
        self.assertIn('conflicting duplicates', text)
        self.assertIn('cat, dog', text)


if __name__ == '__main__':
    unittest.main()
