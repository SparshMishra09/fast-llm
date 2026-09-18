#!/usr/bin/env python3
"""Speed + quality benchmark for llama.cpp servers.

Usage: python bench.py <model_path> [--draft <draft_model>] [--port N] [--label NAME] [--ctx N] [--temp T] [--server-args "..."]
Starts llama-server itself, runs the eval, prints JSON + human summary, stops server.

Metrics:
  - tg (tokens/sec) measured server-side by timing the /completion or /chat/completions call
  - TTFT (time to first token) via streaming
  - Correctness on eval_prompts.json (keyword-match scoring)
"""
import argparse, json, os, signal, socket, subprocess, sys, time, threading
import urllib.request, urllib.error

TOOLS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS)

def find_free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port

def wait_server(port, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            return True
        except Exception:
            time.sleep(0.5)
    return False

def chat(port, messages, max_tokens=200, stream=True, timeout=600):
    body = json.dumps({
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    ttft = None
    tokens = 0
    text_parts = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if not stream:
            data = json.loads(r.read())
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            return {"wall": time.time()-t0, "ttft": None, "tokens": usage.get("completion_tokens", 0), "text": text}
        buf = b""
        for line in r:
            buf += line
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                raw = raw.strip()
                if not raw.startswith(b"data:"):
                    continue
                payload = raw[5:].strip()
                if payload == b"[DONE]":
                    continue
                try:
                    ev = json.loads(payload)
                except Exception:
                    continue
                delta = ev.get("choices", [{}])[0].get("delta", {})
                c = delta.get("content")
                if c:
                    if ttft is None:
                        ttft = time.time() - t0
                    text_parts.append(c)
                    tokens += 1  # approx: one chunk ~ one token
    return {"wall": time.time()-t0, "ttft": ttft, "tokens": tokens, "text": "".join(text_parts)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--draft", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--extra", default="")
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--spec-type", default="process")  # process | self
    ap.add_argument("--n-evals", type=int, default=24)
    args = ap.parse_args()

    port = args.port or find_free_port()
    exe = os.path.join(TOOLS, "llama.cpp", "llama-server.exe")
    if not os.path.exists(exe):
        print("ERROR: llama-server.exe not found at", exe, file=sys.stderr)
        sys.exit(1)

    cmd = [exe, "-m", args.model, "--port", str(port), "-ngl", str(args.ngl),
           "-c", str(args.ctx), "--temp", "0", "-fa", "on"]
    if args.draft:
        cmd += ["-md", args.draft, "--spec-type", "draft-simple",
                "--spec-draft-n-max", "16", "--spec-draft-n-min", "1"]
    if args.extra:
        cmd += args.extra.split()
    label = args.label or os.path.basename(args.model) + ("-spec" if args.draft else "")
    print(f"[bench] starting server: {' '.join(cmd)}", flush=True)
    server = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        if not wait_server(port):
            print("ERROR: server did not become healthy", file=sys.stderr)
            sys.exit(2)
        print(f"[bench] server healthy on port {port}", flush=True)

        prompts = json.load(open(os.path.join(TOOLS, "eval_prompts.json")))

        # ---- warmup ----
        chat(port, [{"role": "user", "content": "Hello."}], max_tokens=32)

        # ---- speed run: single fixed long-form question, non-stream for server-side token counts ----
        speed_prompt = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Write a detailed 300-word explanation of how photosynthesis works, covering light-dependent reactions and the Calvin cycle."}]
        speed_results = []
        for rep in range(3):
            r = chat(port, speed_prompt, max_tokens=300, stream=False)
            speed_results.append(r)
            time.sleep(0.3)
        best = max(speed_results, key=lambda r: r["tokens"] / max(r["wall"], 1e-9) if r["tokens"] else 0)

        # ---- streaming TTFT ----
        r = chat(port, speed_prompt, max_tokens=300, stream=True)
        ttft = r["ttft"]
        tps_stream = r["tokens"] / r["wall"] if r["wall"] else 0

        # ---- correctness ----
        correct = 0
        details = []
        for p in prompts:
            r = chat(port, [{"role": "user", "content": p["prompt"]}], max_tokens=200, stream=False)
            text = r["text"].strip()
            exp = p["expected"].lower()
            ok = any(k.lower() in text.lower() for k in [exp] + exp.split(";"))
            # for code tasks, do a loose check
            if p["category"] == "code":
                ok = ("def reverse_string" in text and ("[::-1]" in text or "reversed" in text)) or p["id"] == "code2" and all(x in text for x in ["0", "1", "4"])
            correct += ok
            details.append({"id": p["id"], "ok": ok, "text": text[:300]})
            time.sleep(0.1)

        tps = best["tokens"] / best["wall"] if best["wall"] else 0
        out = {
            "label": label,
            "model": args.model,
            "draft": args.draft,
            "params": vars(args),
            "pps": None,
            "tps": round(tps, 2),
            "tps_stream": round(tps_stream, 2),
            "ttft_s": round(ttft, 3) if ttft else None,
            "wall_best_s": round(best["wall"], 2),
            "tokens_best": best["tokens"],
            "eval_score": f"{correct}/{len(prompts)}",
            "eval_pct": round(100.0 * correct / len(prompts), 1),
            "details": details,
        }
        outpath = os.path.join(TOOLS, f"bench_{label}.json")
        with open(outpath, "w") as f:
            json.dump(out, f, indent=2)
        print("\n===== RESULTS =====")
        print(f"Label      : {label}")
        print(f"Tok/s      : {out['tps']}")
        print(f"TTFT (s)   : {out['ttft_s']}")
        print(f"Eval       : {out['eval_score']} ({out['eval_pct']}%)")
        print(f"Saved      : {outpath}")
    finally:
        server.terminate()
        try:
            server.wait(10)
        except Exception:
            server.kill()

if __name__ == "__main__":
    main()
