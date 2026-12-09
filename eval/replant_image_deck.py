"""Re-plant the 10 Candel errors directly into the slide IMAGES (the visible layer).

For each edit: sample background + text colour from the image, size a DM Sans font so the
original string matches the original pixel width, wipe the old value, draw the new value,
and (if the new value is a different length) slide the rest of the line along so spacing
stays natural. The edited image replaces the original in the PDF. The hidden text layer is
also updated so text-reading models see the same planted values.
"""
import io, sys
import numpy as np
import fitz
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/google-fonts/ofl/dmsans/DMSans[opsz,wght].ttf"

def font(size, weight):
    f = ImageFont.truetype(FONT, size)
    f.set_variation_by_axes([min(max(size * 0.75, 9), 40), weight])
    return f

def fit_font(old, width, weight):
    lo, hi = 4.0, 80.0
    for _ in range(30):
        mid = (lo + hi) / 2
        if font(mid, weight).getlength(old) > width: hi = mid
        else: lo = mid
    return font(lo, weight)

def ink_box(a, bg, x0, x1, y0, y1):
    sub = a[y0:y1 + 1, x0:x1 + 1]
    dist = np.abs(sub - bg).sum(2)
    m = dist > dist.max() * 0.4
    ys, xs = np.where(m)
    return x0 + xs.min(), x0 + xs.max(), y0 + ys.min(), y0 + ys.max(), sub[m].reshape(-1, 3), dist[m]

def text_mask(s, f):
    l, t, r, b = f.getbbox(s)
    W, H = int(r) + 20, int(b) + 20
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).text((0, 0), s, font=f, fill=255)
    return m, (l, t, r, b)

def edit(img, x0, x1, y0, y1, old, new, weight=400, tail_end=None):
    a = np.asarray(img).astype(int)
    pad = 4
    ring = np.concatenate([a[y0 - pad - 2, x0:x1], a[y0:y1, x0 - 4], a[y0:y1, x1 + 3]])
    bg = np.median(ring, axis=0)
    ix0, ix1, iy0, iy1, px, dist = ink_box(a, bg, x0 - 2, x1 + 2, y0 - 3, y1 + 3)
    fg = px[dist >= dist.max() * 0.8].mean(0)
    # calibrate size on the first letter/digit only (avoids %, ~, parentheses, ascenders)
    j = next(i for i, ch in enumerate(old) if ch.isalnum())
    ch = old[j]
    f0 = font(40, weight)
    frac0 = f0.getlength(old[:j]) / f0.getlength(old); frac1 = f0.getlength(old[:j + 1]) / f0.getlength(old)
    cx0 = ix0 + int(frac0 * (ix1 - ix0)); cx1 = ix0 + max(1, int(frac1 * (ix1 - ix0)))
    _, _, cy0, cy1, _, _ = ink_box(a, bg, cx0, cx1, iy0, iy1)
    cl, ct, cr, cb = f0.getbbox(ch)
    size = 40 * (cy1 - cy0 + 1) / (cb - ct)
    f = font(size, weight)
    l, t, r, b = f.getbbox(old)
    k = (ix1 - ix0 + 1) / (r - l)
    k = min(max(k, 0.85), 1.25)
    ct = f.getbbox(ch)[1]
    m, (nl, nt, nr, nb) = text_mask(new, f)
    m = m.resize((max(1, int(round(m.width * k))), m.height), Image.LANCZOS)
    ox = int(round(ix0 - nl * k)); oy = int(round(cy0 - ct))
    new_right = int(round(ox + nr * k))
    desc = int(0.4 * (cy1 - cy0 + 1)) + 1
    top, bot = iy0 - pad, iy1 + desc
    end = tail_end if tail_end else ix1 + 2
    tail = img.crop((ix1 + 3, top, tail_end, bot + 1)) if tail_end else None
    d = ImageDraw.Draw(img)
    d.rectangle([ix0 - 2, top, end + 2, bot], fill=tuple(int(v) for v in bg))
    img.paste(Image.new("RGB", m.size, tuple(int(v) for v in fg)), (ox, oy), m)
    if tail is not None:
        img.paste(tail, (new_right + 3, top))
    return img

# slide: list of (x0, x1, y0, y1, old, new, weight, tail_end)
EDITS = {
    6:  [(327, 481, 523, 537, "(2034, method of use);", "(2041, composition of matter);", 410, 962)],
    10: [(77, 97, 263, 278, "62", "112", 470, 238)],
    18: [(1041, 1139, 152, 164, "NCT01436968", "NCT01436986", 450, None)],
    24: [(378, 546, 502, 519, "0.70 (0.52, 0.94),", "0.58 (0.41, 0.81),", 800, 647)],
    28: [(486, 540, 247, 262, "67.1%", "71.4%", 450, None)],
    29: [(629, 690, 156, 173, "79.9%", "86.9%", 430, None)],
    44: [(247, 349, 611, 622, "NCT04495153.", "NCT04495135.", 450, None)],
    50: [(174, 233, 76, 98, "25.4", "31.4", 700, 1119),
         (454, 499, 226, 243, "25.4", "31.4", 700, 590)],
    63: [(211, 264, 416, 429, "N~500", "N~800", 450, None)],
    66: [(151, 184, 75, 96, "1b", "2", 650, 1020)],
}
# hidden text layer replacements (same as before)
TEXT = {6: [("2034, method of use", "2041, composition of matter")], 10: [("62 patients", "112 patients")],
        18: [("NCT01436968", "NCT01436986")], 24: [("0.70 (0.52, 0.94)", "0.58 (0.41, 0.81)")],
        28: [("67.1%", "71.4%")], 29: [("79.9%", "86.9%")], 44: [("NCT04495153", "NCT04495135")],
        50: [("25.4", "31.4")], 63: [("N~500", "N~800")], 66: [("Phase 1b", "Phase 2")]}

def main(src, dst, preview_dir):
    doc = fitz.open(src)
    for s, edits in EDITS.items():
        page = doc[s - 1]
        xref = page.get_images(full=True)[0][0]
        img = Image.open(io.BytesIO(doc.extract_image(xref)["image"])).convert("RGB")
        for e in edits:
            img = edit(img, *e)
        img.save(f"{preview_dir}/slide{s}.png")
        buf = io.BytesIO(); img.save(buf, "JPEG", quality=92)
        page.replace_image(xref, stream=buf.getvalue())
        # hidden text layer: redact old run, write new one invisibly in the same place
        for old, new in TEXT.get(s, []):
            for r in page.search_for(old):
                page.add_redact_annot(r, fill=False)
                page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)
                page.insert_text((r.x0, r.y1), new, fontsize=max(r.height * 0.8, 0.5), render_mode=3)
    doc.save(dst, garbage=3, deflate=True)

if __name__ == "__main__":
    main(*sys.argv[1:4])
