import urllib.request, sys, time, os
url = "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/v1-5-pruned-emaonly.safetensors"
out = r"C:\Users\USERNAME\AppData\Local\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI\models\checkpoints\sd-v1-5-pruned-emaonly.safetensors"
tmp = out + ".part"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
t0 = time.time(); last = t0; lastn = 0
with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
    total = int(r.headers.get("Content-Length", 0))
    while True:
        chunk = r.read(1 << 20)
        if not chunk: break
        f.write(chunk)
        now = time.time()
        if now - last >= 5:
            n = f.tell()
            print(f"{n/1e6:.0f} MB / {total/1e6:.0f} MB  {(n-lastn)/1e6/(now-last):.1f} MB/s", flush=True)
            last, lastn = now, n
os.replace(tmp, out)
print(f"DONE {os.path.getsize(out)/1e9:.2f} GB in {(time.time()-t0)/60:.1f} min")
