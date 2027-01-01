"""Batch-generate chess scene images via ComfyUI API (resumable).

Usage:
  python run_comfy.py [--start N] [--end N] [--width W] [--height H] [--steps S] [--ckpt NAME]

Reads C:\chess-scenes\prompts.json, writes C:\chess-scenes\images\<theme-slug>.png
Skips themes whose output file already exists. Logs progress to C:\chess-scenes\run.log
"""
import argparse, json, os, random, sys, time, urllib.request, urllib.error, uuid

BASE = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
PROMPTS = r"C:\chess-scenes\prompts.json"
OUT_DIR = r"C:\chess-scenes\images"
LOG = r"C:\chess-scenes\run.log"

NEG = ("lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, "
       "fewer digits, cropped, worst quality, low quality, jpeg artifacts, signature, "
       "watermark, username, blurry, people, person, humans, faces, "
       "chessboard, chess pieces, chess set, flags, banners")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def api(url, data=None):
    req = urllib.request.Request(url, data=json.dumps(data).encode() if data else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def queue_prompt(prompt):
    return api(BASE + "/prompt", {"prompt": prompt})["prompt_id"]


def build_workflow(ckpt, pos, neg, w, h, steps, seed, cfg=7.0):
    # SD1.5 text-to-image, classic KSampler, latent 512x768-ish
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": pos, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0],
            "latent_image": ["4", 0], "seed": seed, "steps": steps, "cfg": cfg,
            "sampler_name": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage", "inputs": {"filename_prefix": "scene", "images": ["6", 0]}},
    }


def wait_for(pid, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            h = api(BASE + f"/history/{pid}")
            if pid in h:
                return h[pid]
        except Exception:
            pass
        time.sleep(1)
    raise TimeoutError(f"prompt {pid} timed out")


def slug(theme):
    return theme.replace(" ", "_").replace("/", "-")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10**9)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--ckpt", default="sd-v1-5-pruned-emaonly.safetensors")
    ap.add_argument("--limit", type=int, default=0, help="max images this run (0=all)")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    rows = json.load(open(PROMPTS, encoding="utf-8"))
    rng = random.Random(1234)
    done = skipped = failed = 0
    t_start = time.time()

    for i, row in enumerate(rows):
        if i < args.start or i >= args.end:
            continue
        if args.limit and done >= args.limit:
            break
        theme = row["theme"]
        out = os.path.join(OUT_DIR, slug(theme) + ".png")
        if os.path.exists(out) and os.path.getsize(out) > 1024:
            skipped += 1
            continue
        try:
            pid = queue_prompt(build_workflow(
                args.ckpt, row["prompt"], NEG, args.width, args.height,
                args.steps, rng.randrange(1, 2**31)))
            hist = wait_for(pid)
            imgs = hist.get("outputs", {}).get("7", {}).get("images", [])
            if not imgs:
                raise RuntimeError(f"no images in history: {hist}")
            src = imgs[0]
            # ComfyUI saves into its own output dir; copy to ours.
            comfy_out = os.environ.get("COMFY_OUTPUT",
                r"C:\Users\USERNAME\AppData\Local\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI\output")
            cand = os.path.join(comfy_out, src["subfolder"], src["filename"]) \
                if src.get("subfolder") else os.path.join(comfy_out, src["filename"])
            if not os.path.exists(cand):
                # fall back: find newest matching file
                cand = None
                for root, _, files in os.walk(comfy_out):
                    for fn in files:
                        if fn == src["filename"]:
                            cand = os.path.join(root, fn)
                            break
                    if cand:
                        break
            if not cand:
                raise RuntimeError(f"output file not found: {src}")
            os.replace(cand, out)
            done += 1
            if done % 10 == 0:
                el = time.time() - t_start
                rate = done / el
                eta = (10000 - skipped - done) / rate if rate else 0
                log(f"progress {done} done, {skipped} skipped, {failed} failed | "
                    f"{rate:.2f} img/s | ETA {eta/3600:.1f}h")
        except Exception as e:
            failed += 1
            log(f"FAIL [{i}] {theme}: {e}")
            time.sleep(2)

    log(f"DONE run: {done} generated, {skipped} skipped, {failed} failed in "
        f"{(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
