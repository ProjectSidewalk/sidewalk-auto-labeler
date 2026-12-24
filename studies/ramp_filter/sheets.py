"""Render the deck as numbered contact sheets (4 x 3 cards, 380 px) on klone. Usage: sheets.py WORK_DIR"""
import csv, io, os, sys, tarfile, glob
from PIL import Image, ImageDraw
W = sys.argv[1]; K = list(csv.DictReader(open(f"{W}/deck_key.csv"))); S = 380
idx = {}
for d in ("crops_rio", "crops_ps"):
    for t in glob.glob(f"{W}/{d}/*.tar"):
        tf = tarfile.open(t)
        for m in tf.getmembers(): idx[(d, m.name)] = (tf, m)
os.makedirs(f"{W}/sheets", exist_ok=True)
for s in range(0, len(K), 12):
    im = Image.new("RGB", (4 * S, 3 * (S + 18)), "white"); dr = ImageDraw.Draw(im)
    for j, k in enumerate(K[s:s + 12]):
        a, b = k["src"].split("|")
        if a == "ai": c = Image.open("/gscratch/makelab/jfroehli/ai-labels-2026-10/" + b)
        else: tf, m = idx[(a, b.replace(":", "_") + ".jpg")]; c = Image.open(io.BytesIO(tf.extractfile(m).read()))
        c = c.convert("RGB").resize((S, S), Image.LANCZOS); x, y = (j % 4) * S, (j // 4) * (S + 18)
        im.paste(c, (x, y + 18)); dr.text((x + 4, y + 3), "card " + k["card"], fill="black")
        q = y + 18 + S // 2; e = x + S // 2; dr.ellipse((e - 5, q - 5, e + 5, q + 5), outline="red", width=2)
    im.save(f"{W}/sheets/{s // 12:02d}.jpg", quality=88)
