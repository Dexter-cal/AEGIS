#!/usr/bin/env python3
"""Post-process the report docx per skill toc.md rules:
1. Remove empty <w:pgNumType/> (cover section artifact).
2. Patch footer PAGE fields: front-matter footer -> \\* ROMAN, body footer -> \\* arabic.
Footer-to-section mapping resolved via document.xml sectPr order + rels."""
import re
import shutil
import sys
import zipfile

DOCX = "/home/z/my-project/download/AEGIS_Research_Report_v2.5.docx"
TMP = DOCX + ".tmp"

with zipfile.ZipFile(DOCX) as z:
    names = z.namelist()
    data = {n: z.read(n) for n in names}

doc = data["word/document.xml"].decode("utf-8")

# 1. drop empty pgNumType
doc = doc.replace("<w:pgNumType/>", "")

# 1b. remove the stray first TOC hyperlink entry (empty PAGEREF result) that
#     duplicates heading 1 without a page number. IMPORTANT: it lives in the same
#     <w:p> as the TOC field begin/instrText/separate runs — remove ONLY the
#     <w:hyperlink ...>...</w:hyperlink> block, never the paragraph.
m = re.search(
    r'<w:hyperlink w:history="1" w:anchor="_Toc1">.*?</w:hyperlink>',
    doc, flags=re.S)
if m and "PAGEREF _Toc1" in m.group(0):
    doc = doc[:m.start()] + doc[m.end():]
    print("removed stray TOC hyperlink entry (empty PAGEREF duplicate)")
else:
    print("no stray TOC hyperlink entry found (ok if script version changed)")

# 2. map sections -> footer files (in document order)
rels = data["word/_rels/document.xml.rels"].decode("utf-8")
rel_map = dict(re.findall(r'Id="([^"]+)"[^>]*Target="(footer\d+\.xml)"', rels))

sect_blocks = re.findall(r"<w:sectPr[ >].*?</w:sectPr>", doc, flags=re.S)
section_footers = []
for blk in sect_blocks:
    m = re.search(r'<w:footerReference[^>]*w:type="default"[^>]*r:id="([^"]+)"', blk)
    section_footers.append(rel_map.get(m.group(1)) if m else None)
print("sections found:", len(sect_blocks), "| footer refs in order:", section_footers)

# Expect: [None (cover), footerRoman (front matter), footerArabic (body)]
if len(section_footers) < 3 or section_footers[0] is not None:
    print("WARN: unexpected section layout; skipping blind assignment")
else:
    roman_file = section_footers[1]
    arabic_file = section_footers[2]
    for fname, fmt in ((roman_file, "ROMAN"), (arabic_file, "arabic")):
        if not fname:
            continue
        xml = data["word/" + fname].decode("utf-8")
        xml2 = re.sub(
            r"(<w:instrText[^>]*>)\s*PAGE\s*(</w:instrText>)",
            r"\1 PAGE \\* " + fmt + r" \\* MERGEFORMAT \2",
            xml)
        xml2 = re.sub(r'w:instr="\s*PAGE\s*"', 'w:instr=" PAGE \\\\* ' + fmt + ' \\\\* MERGEFORMAT "', xml2)
        if xml2 != xml:
            data["word/" + fname] = xml2.encode("utf-8")
            print(f"patched {fname} -> {fmt}")
        else:
            print(f"no PAGE field matched in {fname} (may already carry format)")

data["word/document.xml"] = doc.encode("utf-8")

with zipfile.ZipFile(TMP, "w", zipfile.ZIP_DEFLATED) as z:
    for n in names:
        z.writestr(n, data[n])
shutil.move(TMP, DOCX)
print("OK: patched", DOCX)
