#!/usr/bin/env python3
"""Download v9 model artifacts from Kaggle output."""
import json, urllib.request, os

D = json.load(open('/home/z/my-project/secrets/kaggle.json'))
HDR = {'Authorization': 'Bearer ' + D['key']}
all_files = json.load(open('/tmp/v9out/all_files.json'))
OUT = '/home/z/my-project/aegis/artifacts/v9'
os.makedirs(OUT, exist_ok=True)

WANT = ['V9_ROUND_REPORT.json', 'core_report.json', 'expert_chat_report.json',
        'expert_code_report.json', 'expert_it-security_report.json',
        'expert_plan_report.json', 'pack_manifest.json',
        'expert_chat.qmodel', 'core.qmodel', 'core_tokenizer.json']

by_name = {f['fileName']: f.get('url') for f in all_files if '/' not in f['fileName']}
for name in WANT:
    url = by_name.get(name)
    if not url:
        print(f'MISSING URL: {name}')
        continue
    dest = os.path.join(OUT, name)
    req = urllib.request.Request(url, headers=HDR)
    try:
        data = urllib.request.urlopen(req, timeout=120).read()
        with open(dest, 'wb') as fh:
            fh.write(data)
        print(f'{name:40s} {len(data)/1024:.1f} KB')
    except Exception as e:
        print(f'{name:40s} FAILED: {e}')
