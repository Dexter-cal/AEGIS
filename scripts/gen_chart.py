#!/usr/bin/env python3
"""Bar chart: candidate training datasets discovered per AEGIS domain.
Real counts from aegis/research/data_catalog.json (HF Hub API, 2026-12-13)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

fm.fontManager.addfont('/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf')
plt.rcParams['font.sans-serif'] = ['Noto Sans SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

catalog = json.load(open('/home/z/my-project/aegis/research/data_catalog.json'))
counts = {}
for r in catalog['datasets']:
    for dom in r['domains']:
        counts[dom] = counts.get(dom, 0) + 1

labels = {
    'cybersecurity': 'Cybersecurity',
    'books_longtext': 'Books / long text',
    'reasoning_planning': 'Reasoning & planning',
    'it_ops': 'IT operations',
    'computer_science': 'Computer science',
    'dialogue_chat': 'Dialogue / chat',
    'code_bugs_errors': 'Code bugs & errors',
    'misconceptions_mistakes': 'Misconceptions',
    'software_engineering': 'Software engineering',
    'networking': 'Networking',
}
pairs = sorted(((labels.get(k, k), v) for k, v in counts.items()), key=lambda x: x[1])
xs = [p[0] for p in pairs]
ys = [p[1] for p in pairs]

ACCENT = '#1B6B7A'   # DM-1 table accent (print-safe)
GREY = '#90989F'

fig, ax = plt.subplots(figsize=(8.6, 4.4), constrained_layout=True)
bars = ax.barh(xs, ys, color=ACCENT, height=0.62)
for b, v in zip(bars, ys):
    ax.text(v + 0.4, b.get_y() + b.get_height() / 2, str(v),
            va='center', ha='left', fontsize=9, color='#162235')
ax.set_xlabel('Candidate datasets found (Hugging Face Hub search, 252 unique total)', fontsize=9)
ax.set_title('Training-data candidates discovered per AEGIS domain', fontsize=11,
             color='#162235', fontweight='bold', pad=10)
ax.tick_params(axis='y', labelsize=9)
ax.tick_params(axis='x', labelsize=8, colors=GREY)
ax.set_xlim(0, max(ys) + 3)
for spine in ('top', 'right'):
    ax.spines[spine].set_visible(False)
ax.spines['left'].set_color('#C8DDE2')
ax.spines['bottom'].set_color('#C8DDE2')
ax.xaxis.grid(True, color='#EDF3F5', linewidth=0.8)
ax.set_axisbelow(True)

out = '/home/z/my-project/aegis/research/domain_candidates.png'
fig.savefig(out, dpi=200)
print('saved', out, '| domains:', len(ys), '| total unique:', len(catalog['datasets']))
