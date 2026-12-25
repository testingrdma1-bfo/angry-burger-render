"""Draw PLACEHOLDER cutout art so the pipeline can be timed.

This is not creative work. The Creative Director owns the real characters.
Layout follows the proposed constraints: transparent PNG layers, one canvas
size per character, letters/digits/underscores in file names.

Per character: <id>_body.png, <id>_head.png, <id>_mouth_<A..H,X>.png
Mouth letters follow Rhubarb Lip Sync: A to F basic, G H X extended.
"""
import sys

from PIL import Image, ImageDraw

from common import ROOT, folder, load_config, load_scene

CW, CH = 640, 1080  # character canvas, same for every layer of one character
HEAD_C = (320, 360)
MOUTH_C = (320, 445)
DARK = (40, 20, 25, 255)
PINK = (225, 110, 120, 255)
WHITE = (250, 250, 250, 255)
SKINS = [(240, 200, 160, 255), (190, 140, 100, 255), (120, 85, 60, 255)]
SHIRTS = [(70, 120, 200, 255), (200, 90, 70, 255), (90, 170, 100, 255)]


def blank():
    return Image.new("RGBA", (CW, CH), (0, 0, 0, 0))


def body_layer(shirt):
    im = blank()
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([170, 540, 470, 1040], radius=60, fill=shirt, outline=DARK, width=6)
    return im


def head_layer(skin):
    im = blank()
    d = ImageDraw.Draw(im)
    cx, cy = HEAD_C
    d.ellipse([cx - 170, cy - 170, cx + 170, cy + 170], fill=skin, outline=DARK, width=6)
    for ex in (-65, 65):
        d.ellipse([cx + ex - 24, cy - 60 - 24, cx + ex + 24, cy - 60 + 24], fill=WHITE, outline=DARK, width=4)
        d.ellipse([cx + ex - 9, cy - 60 - 9, cx + ex + 9, cy - 60 + 9], fill=DARK)
    return im


def mouth_layer(letter):
    im = blank()
    d = ImageDraw.Draw(im)
    cx, cy = MOUTH_C
    if letter == "A":
        d.line([cx - 45, cy, cx + 45, cy], fill=DARK, width=9)
    elif letter == "X":
        d.line([cx - 32, cy + 3, cx + 32, cy + 3], fill=DARK, width=5)
    elif letter == "B":
        d.ellipse([cx - 45, cy - 10, cx + 45, cy + 12], fill=DARK)
    elif letter == "C":
        d.ellipse([cx - 50, cy - 22, cx + 50, cy + 25], fill=DARK)
    elif letter == "D":
        d.ellipse([cx - 56, cy - 38, cx + 56, cy + 46], fill=DARK)
        d.ellipse([cx - 28, cy + 8, cx + 28, cy + 40], fill=PINK)
    elif letter == "E":
        d.ellipse([cx - 30, cy - 30, cx + 30, cy + 32], fill=DARK)
    elif letter == "F":
        d.ellipse([cx - 17, cy - 17, cx + 17, cy + 19], fill=DARK, outline=PINK, width=5)
    elif letter == "G":
        d.ellipse([cx - 48, cy - 18, cx + 48, cy + 20], fill=DARK)
        d.rectangle([cx - 36, cy - 17, cx + 36, cy - 5], fill=WHITE)
    elif letter == "H":
        d.ellipse([cx - 45, cy - 24, cx + 45, cy + 28], fill=DARK)
        d.ellipse([cx - 20, cy - 20, cx + 20, cy - 1], fill=PINK)
    return im


def make_background():
    w, h = 1920, 1080
    im = Image.new("RGBA", (w, h), (170, 205, 235, 255))
    d = ImageDraw.Draw(im)
    for y in range(0, 700, 4):
        shade = 235 - int(y * 0.08)
        d.rectangle([0, y, w, y + 4], fill=(shade - 60, shade - 25, shade, 255))
    d.rectangle([0, 760, w, h], fill=(105, 115, 100, 255))
    d.rectangle([0, 750, w, 764], fill=(70, 75, 70, 255))
    return im


def main():
    cfg = load_config()
    scene = load_scene(cfg)
    art = folder(cfg, "work_dir") / "art"
    art.mkdir(parents=True, exist_ok=True)
    make_background().save(art / "background.png")
    ids = list(scene["characters"].keys())
    for i, cid in enumerate(ids):
        d = art / cid
        d.mkdir(parents=True, exist_ok=True)
        body_layer(SHIRTS[i % 3]).save(d / f"{cid}_body.png")
        head_layer(SKINS[i % 3]).save(d / f"{cid}_head.png")
        for letter in "ABCDEFGHX":
            mouth_layer(letter).save(d / f"{cid}_mouth_{letter}.png")
    # contact sheet of one character's mouth set, for a human to review
    first = ids[0]
    sheet = Image.new("RGBA", (9 * 160, 200), (255, 255, 255, 255))
    head = Image.open(art / first / f"{first}_head.png")
    for k, letter in enumerate("ABCDEFGHX"):
        comp = Image.alpha_composite(head, Image.open(art / first / f"{first}_mouth_{letter}.png"))
        crop = comp.crop((320 - 90, 445 - 70, 320 + 90, 445 + 70)).resize((160, 124))
        sheet.paste(crop, (k * 160, 40), crop)
        ImageDraw.Draw(sheet).text((k * 160 + 70, 10), letter, fill=(0, 0, 0, 255))
    sheet.convert("RGB").save(art / "mouth_sheet.png")
    print(f"placeholder art written for {ids} in {art}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
