import os, sys
from PIL import Image
src_dir = r"C:\chess-scenes\images"
dst_dir = r"C:\chess-scenes\images_small"
os.makedirs(dst_dir, exist_ok=True)
files = sorted(f for f in os.listdir(src_dir) if f.lower().endswith(".png"))
total_in = total_out = 0
for i, f in enumerate(files, 1):
    s = os.path.join(src_dir, f)
    d = os.path.join(dst_dir, f[:-4] + ".webp")
    if os.path.exists(d):
        continue
    with Image.open(s) as im:
        im.convert("RGB").save(d, "WEBP", quality=75, method=4)
    total_in += os.path.getsize(s); total_out += os.path.getsize(d)
    if i % 500 == 0:
        print(f"{i}/{len(files)} done", flush=True)
print(f"DONE {len(files)} files: {total_in/1e9:.2f} GB -> {total_out/1e9:.2f} GB")
