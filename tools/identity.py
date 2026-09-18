#!/usr/bin/env python3
"""Output-identity check: compare greedy outputs of two llama.cpp server configs.

Starts server A (reference), collects answers, stops it, then does the same for
server B, then reports exact-match rate and similarity.
Usage: python identity.py
"""
import json, os, subprocess, sys, time, socket
import urllib.request

TOOLS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS)
EXE = os.path.join(TOOLS, "llama.cpp", "llama-server.exe")

CONFIGS = {
    "baseline": ["-m", os.path.join(ROOT, "models", "qwen2.5-1.5b-instruct-q8_0.gguf")],
    "optimized": ["-m", os.path.join(ROOT, "models", "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
                  "--spec-type", "ngram-simple", "-ctk", "q8_0", "-ctv", "q8_0"],
}

PROMPTS = [
    "Explain the difference between weather and climate in simple terms.",
    "If I have three apples and buy two more bags of four apples each, how many apples do I have?",
    "Write a two-sentence bedtime story about a sleepy dragon.",
    "What are three tips for staying focused while studying?",
    "Why does ice float on water? Give the main reason.",
    "Translate 'Good morning, how are you?' into French.",
    "What is the next number in the sequence 2, 4, 8, 16, ...? Answer with just the number and one word why.",
    "Give me one advantage and one disadvantage of solar power.",
    "Rewrite this sentence more politely: 'Give me the report now.'",
    "What gas do plants absorb from the air for photosynthesis? Answer with one word.",
]

def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p

def wait(port, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2); return True
        except Exception: time.sleep(0.5)
    return False

def ask(port, prompt, max_tokens=200):
    body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0.0, "stream": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"].strip()

def run(name, extra):
    port = free_port()
    cmd = [EXE] + extra + ["--port", str(port), "-ngl", "99", "-c", "4096", "--temp", "0", "-fa", "on"]
    print(f"[identity] starting {name}...", flush=True)
    srv = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        if not wait(port): raise RuntimeError("server not healthy")
        ask(port, "Hello.", 16)  # warmup
        return [ask(port, p) for p in PROMPTS]
    finally:
        srv.terminate()
        try: srv.wait(10)
        except Exception: srv.kill()

def similar(a, b):
    """Crude word-overlap similarity (Jaccard)."""
    wa, wb = set(a.lower().split()), set(b.lower().split())
    if not wa or not wb: return 0.0
    return len(wa & wb) / len(wa | wb)

if __name__ == "__main__":
    results = {}
    for name, extra in CONFIGS.items():
        results[name] = run(name, extra)
        time.sleep(2)

    a, b = results["baseline"], results["optimized"]
    print("\n===== IDENTITY CHECK: baseline (Q8_0) vs optimized (Q4_K_M+ngram+kvq8) =====")
    exact = 0
    for i, p in enumerate(PROMPTS):
        same = a[i] == b[i]
        exact += same
        sim = similar(a[i], b[i])
        flag = "SAME" if same else f"DIFF (sim {sim:.0%})"
        print(f"\n--- Q{i+1}: {p[:60]}...  -> {flag}")
        if not same:
            print(f"  base: {a[i][:150]}")
            print(f"  opt : {b[i][:150]}")
    sims = [similar(x, y) for x, y in zip(a, b)]
    print(f"\nExact matches     : {exact}/{len(PROMPTS)}")
    print(f"Mean word overlap : {sum(sims)/len(sims):.0%}")
    out = {"exact": exact, "n": len(PROMPTS), "mean_jaccard": round(sum(sims)/len(sims), 3),
           "pairs": [{"prompt": p, "baseline": x, "optimized": y} for p, x, y in zip(PROMPTS, a, b)]}
    with open(os.path.join(TOOLS, "identity_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("Saved: tools/identity_results.json")
