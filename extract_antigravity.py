#!/usr/bin/env python3
"""
Extract Antigravity conversations (IDE-brain and antigravity-cli layouts).

A root directory may contain:
  brain/<uuid>/.system_generated/logs/transcript_full.jsonl (preferred)
                                   transcript.jsonl
                                   chunks/transcript_full/*.jsonl
                                   chunks/transcript/*.jsonl
  brain/<uuid>/.system_generated/steps/<n>/output.txt
  brain/<uuid>/.system_generated/messages/*.json
  brain/<uuid>/*.md (+ .resolved/.metadata.json artifacts)
  brain/<uuid>/.user_uploaded/*        (listed, binary not embedded)
  brain/<uuid>/scratch/*               (listed, content for text < 1MiB)
  conversations/<uuid>.db              (SQLite, protobuf blobs; fallback)

For every brain/<uuid> one JSON line is written in the toolkit format:
  {messages: [{role, content, timestamp, step_index, source, type,
               status, tool_calls?, step_output?}],
   source: "antigravity", session_id, name, created_at,
   artifacts: [{name, content}], system_messages: [...],
   uploads: [{name, bytes}], scratch: [...], conversation_db?: str}
Conversations present only as conversations/<uuid>.db are emitted with
messages=[] and db_steps[] containing printable strings decoded from
the protobuf step_payload blobs (marked source "antigravity-cli-db").

Usage:
  python3 extract_antigravity.py --root DIR --output FILE
                                 [--source-label LABEL] [--limit N]
"""
import argparse
import json
import re
import sqlite3
from pathlib import Path


def sanitize(obj):
    """Replace lone surrogates (broken escapes in source JSON) with U+FFFD."""
    if isinstance(obj, str):
        if any(0xD800 <= ord(c) <= 0xDFFF for c in obj):
            return obj.encode('utf-8', 'surrogatepass').decode(
                'utf-8', 'replace')
        return obj
    if isinstance(obj, list):
        return [sanitize(x) for x in obj]
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    return obj


def read_jsonl(path):
    rows = []
    bad = 0
    with open(path, errors='replace') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                bad += 1
    return rows, bad


def find_transcript(brain_dir):
    logs = brain_dir / '.system_generated' / 'logs'
    candidates = [logs / 'transcript_full.jsonl', logs / 'transcript.jsonl']
    for c in candidates:
        if c.exists() and c.stat().st_size > 0:
            return c, 'file'
    for sub in ('transcript_full', 'transcript'):
        chunk_dir = logs / 'chunks' / sub
        if chunk_dir.is_dir():
            parts = sorted(chunk_dir.glob('*.jsonl'))
            if parts:
                return parts, 'chunks'
    return None, None


def load_steps(brain_dir):
    steps = {}
    base = brain_dir / '.system_generated' / 'steps'
    if base.is_dir():
        for d in base.iterdir():
            out = d / 'output.txt'
            if d.is_dir() and out.exists():
                try:
                    steps[int(d.name)] = out.read_text(errors='replace')
                except Exception:
                    pass
    return steps


def load_system_messages(brain_dir):
    msgs = []
    base = brain_dir / '.system_generated' / 'messages'
    if base.is_dir():
        for p in sorted(base.glob('*.json')):
            if p.name == 'read.json':
                continue
            try:
                msgs.append({'file': p.name,
                             'data': json.loads(p.read_text(errors='replace'))})
            except Exception:
                pass
    return msgs


TEXT_SUFFIXES = {'.md', '.json', '.txt', '.resolved', ''}


def load_artifacts(brain_dir):
    arts = []
    for p in sorted(brain_dir.iterdir()):
        if not p.is_file():
            continue
        if p.suffix in TEXT_SUFFIXES or '.md' in p.name:
            try:
                if p.stat().st_size <= 2_000_000:
                    arts.append({'name': p.name,
                                 'content': p.read_text(errors='replace')})
                else:
                    arts.append({'name': p.name, 'bytes': p.stat().st_size})
            except Exception:
                pass
        else:
            arts.append({'name': p.name, 'bytes': p.stat().st_size})
    return arts


def list_dir_inventory(base, with_text_cap=None):
    items = []
    if not base.is_dir():
        return items
    for p in sorted(base.rglob('*')):
        if p.is_file():
            entry = {'path': str(p.relative_to(base)),
                     'bytes': p.stat().st_size}
            if with_text_cap and entry['bytes'] <= with_text_cap:
                try:
                    entry['content'] = p.read_text(errors='replace')
                except Exception:
                    pass
            items.append(entry)
    return items


def role_of(step):
    src = str(step.get('source', '')).upper()
    typ = str(step.get('type', '')).upper()
    if src == 'USER_EXPLICIT' or typ == 'USER_INPUT':
        return 'user'
    if src == 'MODEL' or typ == 'PLANNER_RESPONSE':
        return 'assistant'
    if src:
        return src.lower()
    return typ.lower() or 'assistant'


def printable_strings(blob, min_len=4):
    if not blob:
        return []
    text = bytes(blob).decode('utf-8', errors='ignore')
    return [s for s in re.findall(r'[^\x00-\x08\x0b\x0c\x0e-\x1f]{%d,}' % min_len, text)]


def extract_db_fallback(db_path):
    """Minimal readable extraction from a conversations/<uuid>.db."""
    out = {'trajectory': None, 'db_steps': []}
    try:
        conn = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
        conn.row_factory = sqlite3.Row
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        if 'trajectory_meta' in tables:
            row = conn.execute('SELECT * FROM trajectory_meta').fetchone()
            if row:
                out['trajectory'] = dict(row)
        if 'steps' in tables:
            for r in conn.execute(
                    'SELECT idx, step_type, status, step_payload '
                    'FROM steps ORDER BY idx'):
                out['db_steps'].append({
                    'idx': r['idx'], 'step_type': r['step_type'],
                    'status': r['status'],
                    'texts': printable_strings(r['step_payload']),
                })
        conn.close()
    except Exception as e:
        out['error'] = str(e)
    return out


def conv_name(messages):
    for m in messages:
        if m.get('role') == 'user' and m.get('content'):
            return ' '.join(m['content'].split())[:200]
    return ''


def extract_root(root, source_label, limit):
    root = Path(root)
    brain_root = root / 'brain'
    conv_root = root / 'conversations'
    conv_dbs = {}
    if conv_root.is_dir():
        for p in conv_root.glob('*.db'):
            conv_dbs[p.stem] = p

    conversations = []
    stats = {'bad_lines': 0, 'transcript_files': 0, 'transcript_chunks': 0,
             'no_transcript': 0, 'steps_attached': 0}

    brain_dirs = []
    if brain_root.is_dir():
        brain_dirs = sorted(d for d in brain_root.iterdir() if d.is_dir())

    seen = set()
    for bd in brain_dirs:
        uuid = bd.name
        seen.add(uuid)
        loc, kind = find_transcript(bd)
        steps_out = load_steps(bd)
        messages, bad = [], 0
        if loc is not None:
            if kind == 'file':
                stats['transcript_files'] += 1
                raw, bad = read_jsonl(loc)
            else:
                stats['transcript_chunks'] += 1
                raw = []
                for part in loc:
                    part_rows, part_bad = read_jsonl(part)
                    raw.extend(part_rows)
                    bad += part_bad
            for step in raw:
                msg = {
                    'role': role_of(step),
                    'content': step.get('content', '') or '',
                    'timestamp': step.get('created_at'),
                    'step_index': step.get('step_index'),
                    'source': step.get('source'),
                    'type': step.get('type'),
                    'status': step.get('status'),
                }
                if step.get('tool_calls'):
                    msg['tool_calls'] = step['tool_calls']
                extra_keys = [k for k in step
                              if k not in msg and k not in ('content',)]
                if extra_keys:
                    msg['extra'] = {k: step[k] for k in extra_keys}
                idx = step.get('step_index')
                if isinstance(idx, int) and idx in steps_out:
                    msg['step_output'] = steps_out[idx]
                    stats['steps_attached'] += 1
                messages.append(msg)
        else:
            stats['no_transcript'] += 1
        stats['bad_lines'] += bad

        conv = {
            'messages': messages,
            'source': source_label,
            'session_id': uuid,
            'name': conv_name(messages),
            'created_at': messages[0].get('timestamp') if messages else None,
            'artifacts': load_artifacts(bd),
            'system_messages': load_system_messages(bd),
            'uploads': list_dir_inventory(bd / '.user_uploaded'),
            'scratch': list_dir_inventory(bd / 'scratch',
                                           with_text_cap=1_000_000),
        }
        if uuid in conv_dbs:
            conv['conversation_db'] = conv_dbs[uuid].name
        if loc is None and not messages:
            conv['transcript'] = 'none'
            conv['source_detail'] = 'brain-artifacts-only'
            if uuid in conv_dbs:
                fb = extract_db_fallback(conv_dbs[uuid])
                conv['source_detail'] = 'db-fallback-no-transcript'
                conv['trajectory'] = fb.get('trajectory')
                conv['db_steps'] = fb.get('db_steps', [])
                if fb.get('error'):
                    conv['error'] = fb['error']
        conversations.append(conv)
        if limit and len(conversations) >= limit:
            break

    # DB-only conversations (no brain dir at all)
    if not limit:
        for uuid, db_path in sorted(conv_dbs.items()):
            if uuid in seen:
                continue
            fb = extract_db_fallback(db_path)
            conv = {
                'messages': [],
                'source': 'antigravity-cli-db',
                'session_id': uuid,
                'name': '',
                'created_at': None,
                'conversation_db': db_path.name,
                'trajectory': fb.get('trajectory'),
                'db_steps': fb.get('db_steps', []),
            }
            if fb.get('error'):
                conv['error'] = fb['error']
            conversations.append(conv)

    return conversations, stats


def main():
    ap = argparse.ArgumentParser(
        description='Extract Antigravity conversations (brain transcripts '
                    'with a conversations DB fallback).')
    ap.add_argument('--root', required=True,
                    help='dir containing brain/ and optionally conversations/')
    ap.add_argument('--output', required=True, help='output JSONL file')
    ap.add_argument('--source-label', default='antigravity',
                    help='value for the source field (default: %(default)s)')
    ap.add_argument('--limit', type=int, default=0,
                    help='max conversations to write (0 = no limit)')
    args = ap.parse_args()

    convs, stats = extract_root(args.root, args.source_label, args.limit)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        for c in convs:
            f.write(json.dumps(sanitize(c), ensure_ascii=False) + '\n')
    print(json.dumps({
        'root': args.root, 'conversations_written': len(convs),
        'messages': sum(len(c['messages']) for c in convs),
        'output': str(out), 'bytes': out.stat().st_size, **stats,
    }))


if __name__ == '__main__':
    main()
