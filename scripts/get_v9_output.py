#!/usr/bin/env python3
"""Page through the full v9 kernel output, list files, download the ones we need."""
import json, urllib.request, urllib.parse, os, sys

D = json.load(open('/home/z/my-project/secrets/kaggle.json'))
KEY, USER, SLUG = D['key'], 'henrycalvin', 'aegis-v9-dictionary-fluency-wider-models'
BASE = f'https://www.kaggle.com/api/v1/kernels/output?userName={USER}&kernelSlug={SLUG}&pageSize=500'
HDR = {'Authorization': 'Bearer ' + KEY}

all_files = []
tok = None
page = 0
while True:
    page += 1
    url = BASE + (('&pageToken=' + urllib.parse.quote(tok)) if tok else '')
    resp = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=HDR), timeout=60))
    for f in resp.get('files', []):
        if f.get('fileName'):
            all_files.append(f)
    tok = resp.get('nextPageToken') if resp.get('hasNextPageToken') else None
    if not tok:
        break
    if page > 40:
        print('page cap hit'); break

print(f'TOTAL files: {len(all_files)} (pages: {page})')
json.dump(all_files, open('/tmp/v9out/all_files.json', 'w'))

# Interesting = new v9 outputs: checkpoints, reports, stats
pats = ('v9', 'ckpt', '.qmodel', 'report', 'STATS', 'soup')
fresh = [f['fileName'] for f in all_files
         if any(p in f['fileName'].lower() for p in pats)
         and '.git' not in f['fileName'] and '.zcode' not in f['fileName']]
print(f'interesting: {len(fresh)}')
for n in fresh:
    print('  ', n)
