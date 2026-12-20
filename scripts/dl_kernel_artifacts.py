"""Download interesting artifacts from a completed Kaggle kernel output.

Usage: python dl_kernel_artifacts.py <slug> <dest_dir>
Downloads: *.qmodel, *_tokenizer.json, *report*.json, pack_manifest*.json,
word_ledger.jsonl, vocab_feed_next.jsonl, contradiction*, clip_log, poison_log.
"""
import json, os, sys, requests

tok = json.load(open('/home/z/my-project/secrets/kaggle.json'))['key']
H = {'Authorization': f'Bearer {tok}'}

KEEP_ENDS = ('.qmodel',)
KEEP_SUBS = ('tokenizer.json', 'report', 'manifest', 'word_ledger', 'vocab_feed',
             'contradiction', 'clip_log', 'poison_log', 'ROUND_REPORT', 'probe')

def list_files(slug):
    files, token, pages = [], None, 0
    while True:
        p = {'userName': 'henrycalvin', 'kernelSlug': slug}
        if token:
            p['pageToken'] = token
        d = requests.get('https://www.kaggle.com/api/v1/kernels/output',
                         headers=H, params=p, timeout=180).json()
        files += d.get('files', [])
        pages += 1
        token = d.get('nextPageTokenNullable') if d.get('hasNextPageToken') else None
        if not token:
            break
    return files, pages

def wanted(name):
    n = name.lower()
    if '.zcode-site' in n or '/.git/' in n or n.endswith('.git'):
        return False
    if n.endswith(KEEP_ENDS):
        return True
    return any(s in n for s in KEEP_SUBS)

def main(slug, dest):
    os.makedirs(dest, exist_ok=True)
    files, pages = list_files(slug)
    keep = [f for f in files if wanted(f.get('fileNameNullable') or '')]
    print(f'{slug}: {len(files)} files over {pages} pages -> {len(keep)} wanted')
    for f in keep:
        name, url = f['fileNameNullable'], f['urlNullable']
        out = os.path.join(dest, name)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if os.path.exists(out) and os.path.getsize(out) > 0:
            print(' skip (exists)', name)
            continue
        rr = requests.get(url, timeout=600)
        rr.raise_for_status()
        with open(out, 'wb') as fh:
            fh.write(rr.content)
        print(f' ok {name} {len(rr.content)} bytes')

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
