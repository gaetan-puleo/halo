import json, sys, threading, time, urllib.request
port = sys.argv[1]
def call(prompt, n, out=None, i=0):
    b = json.dumps({"messages":[{"role":"user","content":prompt}],"max_tokens":n,"temperature":0}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", b, {"Content-Type":"application/json"})))
    m = r["choices"][0]["message"]; t = m.get("reasoning_content","") + "|" + m.get("content","")
    if out is not None: out[i] = t
    return t
probe = "Explain in detail how a transformer language model computes attention, with one concrete numeric example. " * 6
filler = lambda k: ("Summarize the history of the city number %d of the world, its rivers, its trade and its wars. " % k) * (8 + k % 9)
res = {}
th = [threading.Thread(target=call, args=(filler(k), 96)) for k in range(10)]
for t in th[:5]: t.start()
time.sleep(0.8)
tp = threading.Thread(target=call, args=(probe, 96, res, 0)); tp.start()   # prefilled next to decoding sessions
time.sleep(0.5)
for t in th[5:]: t.start()                                                  # decodes next to later prefills
for t in th: t.join()
tp.join()
time.sleep(0.5)
solo = call(probe, 96)
print("mixed == solo:", res[0] == solo, "| len", len(solo)); print(solo[:160].replace("\n"," "))
