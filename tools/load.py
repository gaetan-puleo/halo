# N parallel chat requests against a local OpenAI-compatible server: aggregate generation throughput
import json, sys, threading, time, urllib.request
port, n, maxtok = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
topics = ["un robot jardinier", "une ville sous-marine", "un phare abandonné", "un chat astronaute", "une bibliothèque infinie",
          "un horloger distrait", "une forêt qui chante", "un train de nuit"]
res = [None] * n
def go(i):
    body = {"messages": [{"role": "user", "content": "Écris une courte histoire originale (numéro %d) sur %s." % (i, topics[i % len(topics)])}],
            "max_tokens": maxtok, "temperature": 0.7, "seed": i, "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time()
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(body).encode(),
                                                      {"Content-Type": "application/json"}), timeout=3600)
    d = json.load(r); res[i] = (d, time.time() - t0)
t0 = time.time()
th = [threading.Thread(target=go, args=(i,)) for i in range(n)]
for t in th: t.start()
for t in th: t.join()
el = time.time() - t0
tok = sum(d["usage"]["completion_tokens"] for d, _ in res)
ttft = sorted(d["timings"]["prompt_ms"] for d, _ in res)
print("%d requests, %d tokens generated in %.1f s -> %.1f tok/s aggregate | per request %.1f tok/s | prompt wait median %.0f ms, max %.0f ms" %
      (n, tok, el, tok / el, sum(d["timings"]["predicted_per_second"] for d, _ in res) / n, ttft[n // 2], ttft[-1]))
print("sample:", repr(res[0][0]["choices"][0]["message"]["content"][:160]))
