"""Render a synthetic 1920x1080 'IDE screenshot' (flat UI chrome + anti-aliased code text).

Usage: python make_screenshot.py <source_text_file> <out.png>
"""
import sys

from PIL import Image, ImageDraw, ImageFont

src, out = sys.argv[1], sys.argv[2]
W, H = 1920, 1080
img = Image.new("RGB", (W, H), (30, 31, 34))
d = ImageDraw.Draw(img)
mono = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 15)
sans = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)

# title bar, activity bar, sidebar, tab strip, status bar
d.rectangle([0, 0, W, 34], fill=(43, 45, 48))
for i, c in enumerate([(255, 95, 87), (254, 188, 46), (40, 200, 64)]):
    d.ellipse([12 + i * 22, 10, 26 + i * 22, 24], fill=c)
d.text((W // 2 - 120, 9), "lib.rs - jxl-coding - Editor", font=sans, fill=(200, 200, 200))
d.rectangle([0, 34, 48, H - 24], fill=(43, 45, 48))
for i in range(6):
    d.rounded_rectangle([12, 50 + i * 48, 36, 74 + i * 48], 4, outline=(150, 150, 150), width=2)
d.rectangle([48, 34, 320, H - 24], fill=(37, 38, 41))
files = ["Cargo.toml", "README.md", "src/", "  ans.rs", "  error.rs", "  lib.rs", "  permutation.rs",
         "  prefix.rs", "tests/", "  decode.rs", "benches/", "  entropy.rs"]
for i, f in enumerate(files):
    col = (230, 230, 230) if "lib.rs" in f else (170, 170, 170)
    if "lib.rs" in f:
        d.rectangle([48, 60 + i * 24, 320, 82 + i * 24], fill=(55, 60, 75))
    d.text((64, 62 + i * 24), f, font=sans, fill=col)
d.rectangle([320, 34, W, 66], fill=(43, 45, 48))
for i, t in enumerate(["lib.rs", "ans.rs", "prefix.rs"]):
    d.rectangle([320 + i * 140, 34, 459 + i * 140, 66], fill=(30, 31, 34) if i == 0 else (43, 45, 48))
    d.text((340 + i * 140, 42), t, font=sans, fill=(220, 220, 220))
d.rectangle([0, H - 24, W, H], fill=(0, 122, 204))
d.text((10, H - 20), "main   Ln 120, Col 17   UTF-8   LF   Rust", font=sans, fill=(255, 255, 255))

kw = {"fn", "let", "pub", "impl", "struct", "enum", "use", "mod", "if", "else", "match", "for", "in",
      "return", "mut", "const", "self", "Self", "while", "loop", "as", "where", "type"}
lines = open(src, encoding="utf-8").read().splitlines()[:56]
y = 74
for ln, line in enumerate(lines, 1):
    d.text((330, y), f"{ln:4d}", font=mono, fill=(110, 110, 110))
    x = 390
    stripped = line.lstrip()
    if stripped.startswith("//"):
        d.text((x, y), line, font=mono, fill=(106, 153, 85))
    else:
        for tok in line.replace("(", " ( ").replace(")", " ) ").split(" "):
            col = (86, 156, 214) if tok in kw else (212, 212, 212)
            if tok.startswith('"'):
                col = (206, 145, 120)
            elif tok[:1].isdigit():
                col = (181, 206, 168)
            d.text((x, y), tok, font=mono, fill=col)
            x += int(d.textlength(tok + " ", font=mono))
    y += 18
# minimap-ish strip
for i in range(0, H - 100, 3):
    d.line([W - 90, 70 + i, W - 90 + (i * 37) % 60, 70 + i], fill=(80, 80, 90))
img.save(out)
