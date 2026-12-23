"""Runs the whole dataset without the browser. Only needs Python.

  python run_dataset.py --count 50              shots 1 to 50
  python run_dataset.py --shots 7,19,33 --seed 2000    another take of those shots
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("--workflow", default=os.path.join(HERE, "workflows", "kxena_dataset_api.json"))
p.add_argument("--host", default="http://127.0.0.1:8188")
p.add_argument("--start", type=int, default=1)
p.add_argument("--count", type=int, default=50)
p.add_argument("--shots", help="only these shot numbers, such as 7,19,33")
p.add_argument("--seed", type=int, help="base seed; change it to get different takes")
a = p.parse_args()

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def call(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(a.host.rstrip("/") + path, data, {"Content-Type": "application/json"})
    try:
        return json.load(opener.open(req, timeout=60))
    except urllib.error.HTTPError as e:
        sys.exit(f"ComfyUI refused the workflow:\n{e.read().decode()[:3000]}")
    except urllib.error.URLError as e:
        sys.exit(f"Cannot reach ComfyUI at {a.host}: {e.reason}")


with open(a.workflow, encoding="utf-8") as f:
    graph = json.load(f)
shot_node = next(n for n in graph.values() if n["class_type"] == "ImDiff_DatasetShot")
if a.seed is not None:
    shot_node["inputs"]["base_seed"] = a.seed
numbers = [int(x) for x in a.shots.split(",")] if a.shots else range(a.start, a.start + a.count)

failed = []
for n in numbers:
    shot_node["inputs"]["shot_number"] = n
    began = time.time()
    job = call("/prompt", {"prompt": graph})["prompt_id"]
    while not (done := call(f"/history/{job}")):
        time.sleep(0.5)
    status = done[job]["status"]
    if status["status_str"] == "success":
        print(f"shot {n}: done in {time.time() - began:.0f}s", flush=True)
    else:
        failed.append(n)
        why = [m[1].get("exception_message", "") for m in status["messages"] if m[0] == "execution_error"]
        print(f"shot {n}: FAILED {' '.join(why).strip()}", flush=True)
        if len(failed) == 3 and len(failed) == len(list(numbers)[:3]):
            sys.exit("The first three shots all failed, so I stopped.")
print(f"Finished. Failed shots: {failed or 'none'}")
