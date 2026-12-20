"""List all output files of a completed Kaggle kernel (paginated)."""
import json, sys, requests

tok = json.load(open('/home/z/my-project/secrets/kaggle.json'))['key']
H = {'Authorization': f'Bearer {tok}'}

slug = sys.argv[1] if len(sys.argv) > 1 else 'aegis-v10-round-3'
r = requests.get('https://www.kaggle.com/api/v1/kernels/output',
                 headers=H, params={'userName': 'henrycalvin', 'kernelSlug': slug}, timeout=120)
d = r.json()
files, token = d.get('files', []), d.get('nextPageTokenNullable')
while token and d.get('hasNextPageToken'):
    r2 = requests.get('https://www.kaggle.com/api/v1/kernels/output',
                      headers=H, params={'userName': 'henrycalvin', 'kernelSlug': slug,
                                         'pageToken': token}, timeout=120)
    d2 = r2.json()
    files += d2.get('files', [])
    token = d2.get('nextPageTokenNullable') if d2.get('hasNextPageToken') else None

print(f'{slug}: {len(files)} files')
for f in files:
    name = f.get('urlNullable', '')
    # url path is long; show trailing file name
    print(' -', f.get('fileName') or name.split('/')[-1], f"({f.get('size') or '?'} bytes)")
