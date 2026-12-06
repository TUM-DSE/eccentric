"""Layout check for the Matchmaker paper: body length and hanging lines.

    python3 check_layout.py <paper dir>/main.pdf [--min 0.40] [--json out.json]

Body length: the page and height at which the References heading starts (the CFP's 10 pages exclude the
references and the AI Use Disclosure). Hanging lines: in justified text every line but the last of a paragraph
ends at the right edge of its block, so a line that ends short of it closes a paragraph (or box, caption, list
item). Its width over the column width must be at least --min (the user's rule: 0.40; 0.30 is the hard floor).
Uses pdftotext -bbox-layout (poppler). Lines shorter than 7.5 pt (figure text) and one-line blocks (headings)
are skipped, and so is any line that does not follow a full justified line (tables,
figure labels, headings); review-mode line numbers in the margins are dropped.
"""
import argparse
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

NS = "{http://www.w3.org/1999/xhtml}"


def layout(pdf):
    xml = subprocess.run(["pdftotext", "-bbox-layout", pdf, "-"], capture_output=True, text=True, check=True).stdout
    xml = re.sub(r"<!DOCTYPE[^>]*>", "", xml)
    xml = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", xml)  # control characters from math glyphs
    return ET.fromstring(xml)


def words_of(line):
    return [(float(w.get("xMin")), float(w.get("xMax")), w.text or "") for w in line.iter(NS + "word")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--min", type=float, default=0.40)
    ap.add_argument("--json")
    a = ap.parse_args()
    root = layout(a.pdf)
    pages = list(root.iter(NS + "page"))
    pw = float(pages[0].get("width"))
    # Column geometry from the body text: the two most common line starts
    starts = {}
    for p in pages:
        for ln in p.iter(NS + "line"):
            ws = [w for w in words_of(ln) if not re.fullmatch(r"\d{1,4}", w[2])]
            if ws and float(ln.get("yMax")) - float(ln.get("yMin")) > 7.5:
                x = round(ws[0][0])
                starts[x] = starts.get(x, 0) + 1
    cols = sorted(sorted(starts, key=starts.get, reverse=True)[:2])
    left = [cols[0], cols[1]]
    # Column width from the longest lines in the left column
    ends = sorted(float(ln.get("xMax")) for p in pages for ln in p.iter(NS + "line")
                  if abs(float(ln.get("xMin")) - left[0]) < 15 and float(ln.get("xMax")) < pw / 2 + 10)
    colw = ends[int(0.97 * len(ends))] - left[0] if ends else (pw - 2 * left[0]) / 2

    refs = None
    in_refs = False  # the reference list is not checked; the AI Use Disclosure after it is
    hanging = []
    for pi, p in enumerate(pages, 1):
        for blk in p.iter(NS + "block"):
            lines = []
            for ln in blk.iter(NS + "line"):
                ws = words_of(ln)
                # drop review line numbers in the margins
                ws = [w for w in ws if not (re.fullmatch(r"\d{1,4}", w[2]) and (w[1] < left[0] + 2 or w[0] > left[1] + colw - 2))]
                if not ws:
                    continue
                h = float(ln.get("yMax")) - float(ln.get("yMin"))
                text = " ".join(w[2] for w in ws)
                lines.append(dict(x0=min(w[0] for w in ws), x1=max(w[1] for w in ws), y=float(ln.get("yMin")), h=h, text=text))
            for l in lines:
                if refs is None and re.fullmatch(r"REFERENCES|References", l["text"].strip()):
                    refs = (pi, l["y"] / float(p.get("height")))
                    in_refs = True
                if re.fullmatch(r"AI USE DISCLOSURE|AI Use Disclosure", l["text"].strip()):
                    in_refs = False
            if len(lines) < 2 or in_refs:
                continue
            right = max(l["x1"] for l in lines)
            for i, l in enumerate(lines):
                if i == 0 or l["h"] < 7.5:
                    continue
                if right - l["x1"] < 4:  # ends at the block's right edge: justified, not a paragraph end
                    continue
                prev = lines[i - 1]
                # a paragraph's last line follows a full, justified line of the same column (tables, figure
                # labels and headings do not)
                if (prev["x1"] - prev["x0"]) < 0.8 * colw or abs(prev["x0"] - l["x0"]) > 15 or right - prev["x1"] > 4:
                    continue
                ratio = (l["x1"] - l["x0"]) / colw
                if ratio < a.min:
                    col = 1 if l["x0"] < pw / 2 else 2
                    hanging.append(dict(page=pi, column=col, ratio=round(ratio, 2), text=l["text"][:70]))
    out = dict(pages=len(pages), column_width_pt=round(colw, 1), references_start=refs, hanging=hanging)
    if refs:
        body = refs[0] - 1 + refs[1]
        out["body_pages"] = round(body, 2)
    print(f"PDF pages: {len(pages)}; references start on page {refs[0] if refs else '?'} at "
          f"{100 * refs[1]:.0f}% of its height" if refs else f"PDF pages: {len(pages)}; no References heading found")
    print(f"column width {colw:.1f} pt; lines ending a paragraph below {100 * a.min:.0f}% of it: {len(hanging)}")
    for h in hanging:
        print(f"  p{h['page']} c{h['column']} {100 * h['ratio']:3.0f}%  {h['text']}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
