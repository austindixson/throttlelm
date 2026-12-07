#!/usr/bin/env python3
"""parity_check.py - 3 fixed prompts, temperature 0; writes outputs to JSON path argv[1]. Port via CONC_PORT."""
import json, os, sys, urllib.request
P = ["Explain in two sentences why the sky is blue.", "Write a Python function that returns the n-th Fibonacci number iteratively.", "List five prime numbers greater than 100, separated by commas, and nothing else."]
out = []
for p in P:
    b = {"model": "Flash-V31-map", "messages": [{"role": "user", "content": p}], "max_tokens": 120, "temperature": 0, "stream": False}
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % os.environ["CONC_PORT"], json.dumps(b).encode(), {"content-type": "application/json"}), timeout=300)
    m = json.load(r)["choices"][0]["message"]; out.append({"prompt": p, "content": m.get("content"), "reasoning": m.get("reasoning_content")})
json.dump(out, open(sys.argv[1], "w"), indent=1); print("wrote", sys.argv[1], [len(o["content"] or "") for o in out])
