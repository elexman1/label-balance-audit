#!/usr/bin/env python3
'''Audit JSONL classification data for rare labels and conflicting duplicates.'''

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

TEXT_FIELDS = ('text', 'input', 'prompt')
LABEL_FIELDS = ('label', 'class', 'target')


class AuditError(ValueError):
    '''Raised when an input record cannot be audited.'''


@dataclass(frozen=True)
class Record:
    line: int
    label: str
    text: str
    text_key: str


@dataclass(frozen=True)
class LabelCount:
    label: str
    count: int


@dataclass(frozen=True)
class DuplicateConflict:
    text: str
    labels: tuple[str, ...]
    count: int


def normalize_text(value: str) -> str:
    return ' '.join(value.split()).lower()


def _first_string(record: dict, fields: Sequence[str]) -> str | None:
    for field in fields:
        value = record.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def parse_record(record: object, line: int) -> Record:
    if not isinstance(record, dict):
        raise AuditError(f'line {line}: record must be a JSON object')
    label = _first_string(record, LABEL_FIELDS)
    text = _first_string(record, TEXT_FIELDS)
    if label is None:
        raise AuditError(f'line {line}: missing non-empty label')
    if text is None:
        raise AuditError(f'line {line}: missing non-empty text')
    return Record(line=line, label=label, text=text, text_key=normalize_text(text))


def iter_records(path: Path) -> Iterator[Record]:
    try:
        handle = path.open('r', encoding='utf-8')
    except OSError as exc:
        raise AuditError(f'cannot read {path}: {exc}') from exc
    with handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AuditError(f'line {line_number}: invalid JSON: {exc.msg}') from exc
            yield parse_record(payload, line_number)


def connect(database: Path | None = None) -> sqlite3.Connection:
    target = str(database) if database is not None else ':memory:'
    connection = sqlite3.connect(target)
    connection.execute(
        '''
        CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY,
            line INTEGER NOT NULL,
            label TEXT NOT NULL,
            text TEXT NOT NULL,
            text_key TEXT NOT NULL
        )
        '''
    )
    return connection


def load_records(connection: sqlite3.Connection, records: Iterable[Record]) -> int:
    total = 0
    with connection:
        for record in records:
            connection.execute(
                'INSERT INTO records (line, label, text, text_key) VALUES (?, ?, ?, ?)',
                (record.line, record.label, record.text, record.text_key),
            )
            total += 1
    return total


def label_counts(connection: sqlite3.Connection) -> list[LabelCount]:
    rows = connection.execute(
        'SELECT label, COUNT(*) AS total FROM records '
        'GROUP BY label ORDER BY total DESC, label ASC'
    )
    return [LabelCount(label=row[0], count=row[1]) for row in rows]


def conflicting_duplicates(connection: sqlite3.Connection) -> list[DuplicateConflict]:
    rows = connection.execute(
        '''
        SELECT text_key, MIN(text), COUNT(*), GROUP_CONCAT(DISTINCT label)
        FROM records
        GROUP BY text_key
        HAVING COUNT(DISTINCT label) > 1
        ORDER BY COUNT(*) DESC, text_key ASC
        '''
    )
    conflicts: list[DuplicateConflict] = []
    for _key, text, count, labels in rows:
        conflicts.append(
            DuplicateConflict(
                text=text,
                labels=tuple(sorted(labels.split(','))),
                count=count,
            )
        )
    return conflicts


def audit(connection: sqlite3.Connection, min_count: int) -> dict[str, object]:
    if min_count < 0:
        raise AuditError('min-count must be zero or greater')
    counts = label_counts(connection)
    rare = [item for item in counts if item.count < min_count]
    conflicts = conflicting_duplicates(connection)
    total = connection.execute('SELECT COUNT(*) FROM records').fetchone()[0]
    return {
        'total_records': total,
        'label_count': len(counts),
        'labels': [{'label': item.label, 'count': item.count} for item in counts],
        'rare_labels': [
            {'label': item.label, 'count': item.count, 'min_count': min_count}
            for item in rare
        ],
        'conflicting_duplicates': [
            {'text': item.text, 'labels': list(item.labels), 'records': item.count}
            for item in conflicts
        ],
    }


def render_text(report: dict[str, object]) -> str:
    total_records = report['total_records']
    label_count = report['label_count']
    lines = [f'records: {total_records}', f'labels: {label_count}']
    rare = report['rare_labels']
    conflicts = report['conflicting_duplicates']
    if rare:
        lines.append('rare labels:')
        for item in rare:
            label = item['label']
            count = item['count']
            minimum = item['min_count']
            lines.append(f'  {label}: {count} (min {minimum})')
    else:
        lines.append('rare labels: none')
    if conflicts:
        lines.append('conflicting duplicates:')
        for item in conflicts:
            text = item['text']
            joined = ', '.join(item['labels'])
            records = item['records']
            lines.append(f'  {text!r}: {joined} ({records} records)')
    else:
        lines.append('conflicting duplicates: none')
    return chr(10).join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='labelaudit',
        description='Audit JSONL classification labels for rare classes and conflicting duplicates.',
    )
    parser.add_argument('path', type=Path, help='JSONL file to inspect')
    parser.add_argument('--min-count', type=int, default=20, help='rare-label threshold')
    parser.add_argument('--format', choices=('text', 'json'), default='text')
    parser.add_argument('--db', type=Path, help='optional sqlite database path')
    parser.add_argument('--fail-on-rare', action='store_true')
    parser.add_argument('--fail-on-conflicts', action='store_true')
    return parser


def run(args: argparse.Namespace) -> int:
    connection = connect(args.db)
    try:
        total = load_records(connection, iter_records(args.path))
        if total == 0:
            raise AuditError('input contains no records')
        report = audit(connection, args.min_count)
    finally:
        connection.close()
    if args.format == 'json':
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render_text(report))
    if args.fail_on_rare and report['rare_labels']:
        return 1
    if args.fail_on_conflicts and report['conflicting_duplicates']:
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except AuditError as exc:
        print(f'labelaudit: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
