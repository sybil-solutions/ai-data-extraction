#!/usr/bin/env python3
"""
Extract OpenCode conversations from opencode.db across schema generations:

- v2 (current): session_v2 / session_message, parts in session_part,
  embedded data.content, or legacy part rows (migrated sessions;
  embedded content there may duplicate parts). Hybrid DBs keep all
  layers; content assembly prefers session_part, then legacy part,
  then embedded content, with user data.text de-duplicated against
  part texts.
- legacy: session / message / part (same shape as upstream DB branch).

Output format matches extract_opencode.py's DB branch: one JSON object
per conversation with messages[] (role/content/timestamp/tool_calls/
tool_results/reasoning) plus session metadata.

Usage:
  python3 extract_opencode_v2.py --db PATH [--storage DIR] --output FILE
                                 [--source-label LABEL] [--limit N]
"""
import argparse
import json
import sqlite3
from pathlib import Path


def load_sidecar_json(storage_dir, kind, session_id):
    if not storage_dir:
        return None
    p = Path(storage_dir) / kind / f"{session_id}.json"
    if p.exists():
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            return None
    return None


def parse_json_maybe(text):
    if text is None:
        return None
    if isinstance(text, (dict, list)):
        return text
    try:
        return json.loads(text)
    except Exception:
        return text


def apply_part(part_data, message):
    if not isinstance(part_data, dict):
        return
    ptype = part_data.get('type', '')
    if ptype == 'text':
        t = part_data.get('text', '')
        if t:
            message.setdefault('_content_parts', []).append(t)
    elif ptype == 'reasoning':
        t = part_data.get('text', '')
        if t:
            message.setdefault('_reasoning_parts', []).append(t)
    elif ptype in ('tool', 'tool-call'):
        state = part_data.get('state', {}) or {}
        tool_name = part_data.get('name') or part_data.get('tool')
        message.setdefault('tool_calls', []).append({
            'id': part_data.get('callID') or part_data.get('id'),
            'name': tool_name,
            'input': state.get('input', part_data.get('input')),
        })
        output = state.get('output')
        if output is None and isinstance(state.get('content'), list):
            output = '\n'.join(
                c.get('text', '') for c in state['content']
                if isinstance(c, dict))
        if output:
            message.setdefault('tool_results', []).append({
                'tool_call_id': part_data.get('callID') or part_data.get('id'),
                'tool': tool_name,
                'output': output,
            })
    elif ptype == 'tool-result':
        message.setdefault('tool_results', []).append({
            'tool_call_id': part_data.get('toolCallID'),
            'output': part_data.get('output'),
        })
    elif ptype == 'code':
        message.setdefault('_content_parts', []).append(
            f"```{part_data.get('language', '')}\n{part_data.get('text', '')}\n```")
    elif ptype in ('step-start', 'step-finish'):
        return
    else:
        t = part_data.get('text', '')
        if t:
            message.setdefault('_content_parts', []).append(t)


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


def finalize(message):
    message['content'] = '\n'.join(message.pop('_content_parts', []))
    reasoning = message.pop('_reasoning_parts', [])
    if reasoning:
        message['reasoning'] = '\n'.join(reasoning)
    return message


def get_parts(cur, tables, message_id):
    """Parts for a message: session_part preferred, else legacy part."""
    if 'session_part' in tables:
        rows = cur.execute(
            'SELECT data FROM session_part WHERE message_id = ? '
            'ORDER BY ordinal, time_created', (message_id,)).fetchall()
        if rows:
            return [parse_json_maybe(r['data']) for r in rows]
    if 'part' in tables:
        rows = cur.execute(
            'SELECT data FROM part WHERE message_id = ? '
            'ORDER BY time_created, id', (message_id,)).fetchall()
        if rows:
            return [parse_json_maybe(r['data']) for r in rows]
    return []


def build_message(cur, tables, m):
    """m: dict with id/type/data/time_created."""
    mtype = m.get('type') or ''
    data = parse_json_maybe(m.get('data'))
    if not isinstance(data, dict):
        data = {}
    role = {'user': 'user', 'assistant': 'assistant',
            'system': 'system', 'synthetic': 'user'}.get(mtype, mtype)
    message = {
        'role': role,
        'message_type': mtype,
        'content': '',
        'timestamp': (data.get('time') or {}).get('created',
                                                 m.get('time_created')),
    }
    for field in ['agent', 'tokens', 'cost', 'finish', 'error',
                  'mode', 'path', 'summary', 'variant']:
        if data.get(field) is not None:
            message[field] = data[field]
    if 'parentID' in data:
        message['parent_id'] = data['parentID']
    model = data.get('model')
    if isinstance(model, dict):
        message['model'] = model
        if model.get('id'):
            message['modelID'] = model['id']
        if model.get('providerID'):
            message['providerID'] = model['providerID']
        if model.get('variant'):
            message.setdefault('variant', model['variant'])
    elif model:
        message['model'] = model
    for field in ['modelID', 'providerID']:
        if data.get(field) is not None:
            message[field] = data[field]
    if not message.get('role'):
        message['role'] = data.get('role', 'assistant')

    parts = get_parts(cur, tables, m['id'])
    text = data.get('text')
    if parts:
        part_texts = [p['text'] for p in parts
                      if isinstance(p, dict) and p.get('text')]
        if isinstance(text, str) and text and text not in part_texts \
                and text not in '\n'.join(part_texts):
            message.setdefault('_content_parts', []).append(text)
        for p in parts:
            apply_part(p, message)
    else:
        if isinstance(text, str) and text:
            message.setdefault('_content_parts', []).append(text)
        if isinstance(data.get('content'), list):
            for item in data['content']:
                apply_part(item, message)
    return finalize(message)


def session_messages(cur, tables, sid):
    """Messages for a session: session_message if present, else legacy message."""
    if 'session_message' in tables:
        rows = cur.execute(
            'SELECT id, type, time_created, data FROM session_message '
            'WHERE session_id = ? ORDER BY seq, time_created, id',
            (sid,)).fetchall()
        if rows:
            return [dict(r) for r in rows]
    if 'message' in tables:
        rows = cur.execute(
            'SELECT id, time_created, data FROM message '
            'WHERE session_id = ? ORDER BY time_created, id',
            (sid,)).fetchall()
        out = []
        for r in rows:
            d = parse_json_maybe(r['data'])
            mtype = d.get('role', 'assistant') if isinstance(d, dict) else 'assistant'
            out.append({'id': r['id'], 'type': mtype,
                        'time_created': r['time_created'], 'data': r['data']})
        return out
    return []


def extract_v2(conn, tables, storage_dir, source_label, limit):
    cur = conn.cursor()
    sessions = cur.execute(
        'SELECT * FROM session_v2 ORDER BY time_created').fetchall()
    conversations, skipped_empty = [], 0
    for s in sessions:
        sid = s['id']
        messages = [build_message(cur, tables, m)
                    for m in session_messages(cur, tables, sid)]
        if not messages:
            skipped_empty += 1
            continue
        conv = {
            'messages': messages,
            'source': source_label,
            'session_id': sid,
            'project_id': s['project_id'],
            'parent_session_id': s['parent_id'],
            'slug': s['slug'],
            'directory': s['directory'],
            'title': s['title'],
            'version': s['version'],
            'share_url': s['share_url'],
            'created_at': s['time_created'],
            'updated_at': s['time_updated'],
            'time_archived': s['time_archived'],
            'workspace_id': s['workspace_id'],
            'agent': s['agent'],
            'cost': s['cost'],
            'tokens': {
                'input': s['tokens_input'], 'output': s['tokens_output'],
                'reasoning': s['tokens_reasoning'],
                'cache_read': s['tokens_cache_read'],
                'cache_write': s['tokens_cache_write'],
            },
            'summary': {
                'additions': s['summary_additions'],
                'deletions': s['summary_deletions'],
                'files': s['summary_files'],
                'diffs': parse_json_maybe(s['summary_diffs']),
            },
            'permission': parse_json_maybe(s['permission']),
            'revert': parse_json_maybe(s['revert']),
            'metadata': parse_json_maybe(s['metadata']),
            'model': parse_json_maybe(s['model']),
            'path': s['path'],
        }
        for kind, key in [('session_diff', 'session_diffs'),
                          ('directory-readme', 'directory_readme'),
                          ('agent-usage-reminder', 'agent_usage'),
                          ('rules-injector', 'rules_injector')]:
            side = load_sidecar_json(storage_dir, kind, sid)
            if side is not None:
                conv[key] = side
        conversations.append(conv)
        if limit and len(conversations) >= limit:
            break
    return conversations, skipped_empty, len(sessions)


def extract_legacy(conn, storage_dir, source_label, limit):
    """Legacy session/message/part schema (same shape as upstream DB branch)."""
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    tables = {r[0] for r in cur.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    sessions = cur.execute(
        'SELECT * FROM session ORDER BY time_created').fetchall()
    conversations, skipped_empty = [], 0
    for s in sessions:
        sid = s['id']
        messages = []
        for m in cur.execute(
                'SELECT * FROM message WHERE session_id = ? '
                'ORDER BY time_created, id', (sid,)).fetchall():
            data = parse_json_maybe(m['data'])
            if not isinstance(data, dict):
                data = {}
            message = {
                'role': data.get('role', 'assistant'),
                'content': '',
                'timestamp': (data.get('time') or {}).get(
                    'created', m['time_created']),
            }
            for field in ['modelID', 'providerID', 'mode', 'agent', 'path',
                          'cost', 'tokens', 'variant', 'finish', 'summary',
                          'error', 'model']:
                if data.get(field) is not None:
                    message[field] = data[field]
            for p in cur.execute(
                    'SELECT data FROM part WHERE session_id = ? '
                    'AND message_id = ? ORDER BY time_created, id',
                    (sid, m['id'])).fetchall():
                apply_part(parse_json_maybe(p['data']), message)
            messages.append(finalize(message))
        if not messages:
            skipped_empty += 1
            continue
        conv = {
            'messages': messages,
            'source': source_label,
            'session_id': sid,
            'project_id': s['project_id'],
            'parent_session_id': s['parent_id'],
            'slug': s['slug'],
            'directory': s['directory'],
            'title': s['title'],
            'version': s['version'],
            'created_at': s['time_created'],
            'updated_at': s['time_updated'],
            'time_archived': s['time_archived'],
        }
        conversations.append(conv)
        if limit and len(conversations) >= limit:
            break
    return conversations, skipped_empty, len(sessions)


def main():
    ap = argparse.ArgumentParser(
        description='Extract OpenCode conversations from opencode.db '
                    '(v2 and legacy schemas).')
    ap.add_argument('--db', required=True, help='path to opencode.db')
    ap.add_argument('--storage', default=None,
                    help='optional storage dir holding sidecar JSON '
                         '(session_diff/, directory-readme/, ...)')
    ap.add_argument('--output', required=True, help='output JSONL file')
    ap.add_argument('--source-label', default='opencode-cli',
                    help='value for the source field (default: %(default)s)')
    ap.add_argument('--limit', type=int, default=0,
                    help='max conversations to write (0 = no limit)')
    args = ap.parse_args()

    conn = sqlite3.connect(f'file:{args.db}?mode=ro', uri=True)
    conn.row_factory = sqlite3.Row
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    sm_count = 0
    if 'session_message' in tables:
        sm_count = conn.execute(
            'SELECT COUNT(*) FROM session_message').fetchone()[0]
    if 'session_v2' in tables and sm_count > 0:
        schema = 'v2'
        convs, skipped, total = extract_v2(
            conn, tables, args.storage, args.source_label, args.limit)
    elif 'session' in tables:
        schema = 'legacy'
        convs, skipped, total = extract_legacy(
            conn, args.storage, args.source_label, args.limit)
    elif 'session_v2' in tables:
        schema = 'v2'
        convs, skipped, total = extract_v2(
            conn, tables, args.storage, args.source_label, args.limit)
    else:
        raise SystemExit(f'No session tables in {args.db}: {sorted(tables)}')
    conn.close()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        for c in convs:
            f.write(json.dumps(sanitize(c), ensure_ascii=False) + '\n')
    print(json.dumps({
        'db': args.db, 'schema': schema, 'sessions_total': total,
        'conversations_written': len(convs), 'skipped_empty': skipped,
        'messages': sum(len(c['messages']) for c in convs),
        'output': str(out), 'bytes': out.stat().st_size,
    }))


if __name__ == '__main__':
    main()
