"""Download specific kernel output files by name (paginated listing).

Usage: python dl_kernel_files.py <slug> <dest_dir> name1 name2 ...
"""
import json, os, sys, requests

tok = json.load(open('/home/z/my-project/secrets/kaggle.json'))['key']
H = {'Authorization': f'Bearer {tok}'}

def list_files(slug):
    files, token = [], None
    while True:
        p = {'userName': 'henrycalvin', 'kernelSlug': slug}
        if token:
            p['pageToken'] = token
        d = requests.get('https://www.kaggle.com/api/v1/kernels/output',
                         headers=H, params=p, timeout=180).json()
        files += d.get('files', [])
        token = d.get('nextPageTokenNullable') if d.get('hasNextPageToken') else None
        if not token:
            break
    return files

def main(slug, dest, names):
    os.makedirs(dest, exist_ok=True)
    files = list_files(slug)
    idx = {f['fileNameNullable']: f for f in files if f.get('fileNameNullable')}
    for want in names:
        f = idx.get(want)
        if not f:
            print(' MISSING', want)
            continue
        out = os.path.join(dest, os.path.basename(want))
        rr = requests.get(f['urlNullable'], timeout=1800)
        rr.raise_for_status()
        with open(out, 'wb') as fh:
            fh.write(rr.content)
        print(f' ok {want} {len(rr.content)} bytes -> {out}')

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
