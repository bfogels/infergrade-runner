#!/usr/bin/env python3
"""Stand-in for `docker` and `nvidia-smi`, by the name it is called with. A "container" is fake_vllm_server.py as a local process.

Like the real one, a container outlives a killed `docker run`. Everything is kept in state/ beside this file, with every call.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

STATE, NAME, ARGS = Path(sys.argv[0]).resolve().parent / "state", Path(sys.argv[0]).name, sys.argv[1:]
WORLD = json.loads((STATE / "world.json").read_text())
CARDS = [("0", "GPU-aaaa", "NVIDIA GeForce RTX 4090"), ("1", "GPU-bbbb", "NVIDIA GeForce RTX 4090")]


def values(option):
    return [ARGS[place + 1] for place, word in enumerate(ARGS[:-1]) if word == option]


def things(kind):
    found = {path.name.split("-", 1)[1]: json.loads(path.read_text()) for path in STATE.glob(kind + "-*")}
    wanted = [value.removeprefix("label=") for value in values("--filter")]
    return {name: thing for name, thing in found.items() if all(label in thing["labels"] for label in wanted)}


def save(kind, name, thing):
    (STATE / (kind + "-" + name)).write_text(json.dumps(thing))


def running(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def fail(text, code=1):
    print(text, file=sys.stderr)
    sys.exit(code)


def run():
    name = values("--name")[0]
    time.sleep(WORLD.get("create_seconds", 0))
    if WORLD.get("run_fails"):
        fail(WORLD["run_fails"], 125)
    image = next(place for place, word in enumerate(ARGS) if "@sha256:" in word)
    mount = dict(part.split("=", 1) for part in values("--mount")[0].split(",") if "=" in part)
    environment = {"PATH": os.environ["PATH"], "FAKE_MODEL_DIR": mount["source"], "FAKE_LOGS": WORLD["logs"], "FAKE_HOST": "127.0.0.1", "FAKE_PORT": values("--publish")[0].split(":")[1],
                   "FAKE_LOGGED": json.dumps(WORLD.get("logged", {}))}  # what vLLM says about itself, whatever lies in the model folder
    server = subprocess.Popen([sys.executable, WORLD["server"], *ARGS[image + 1:]], env=environment, stdin=subprocess.DEVNULL, start_new_session=True)
    record = {"labels": values("--label"), "pid": server.pid, "cards": values("--gpus")[0].strip('"').removeprefix("device=").split(",")}
    save("container", name, record)
    code = server.wait()
    if (STATE / ("container-" + name)).exists():
        save("container", name, {**record, "state": {"Status": "exited", "ExitCode": code, "OOMKilled": bool(WORLD.get("host_out_of_memory"))}})
    sys.exit(code if code >= 0 else 128 - code)


def docker():
    with (STATE / "calls.jsonl").open("a") as calls:
        calls.write(json.dumps(ARGS) + "\n")
    if WORLD.get("no_daemon"):
        fail("Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?")
    verb = ARGS[0]
    if verb == "run":
        run()
    elif ARGS[:2] == ["image", "inspect"]:
        if WORLD.get("no_image"):
            fail("Error response from daemon: No such image: " + ARGS[-1])
        print(WORLD["image_id"])
    elif ARGS[:2] == ["network", "create"]:
        save("network", ARGS[-1], {"labels": values("--label")})
    elif ARGS[:2] == ["network", "ls"]:
        print("\n".join(things("network")))
    elif verb == "ps":
        print("\n".join(things("container")))
    elif ARGS[:2] == ["network", "rm"]:
        for name in ARGS[2:]:
            (STATE / ("network-" + name)).unlink(missing_ok=True)
    elif verb in ("stop", "rm", "top", "inspect"):
        if WORLD.get("keeps_containers") and verb == "rm":
            fail("Error response from daemon: cannot remove container")
        for name in [word for word in ARGS[1:] if word.startswith("infergrade-") or (STATE / ("container-" + word)).exists()]:
            thing = things("container").get(name) or fail("Error response from daemon: No such container: " + name)
            if verb == "top":
                print("PID\n%d" % thing["pid"])
            elif verb == "inspect":
                print(values("--format")[0].replace("{{.Image}}", WORLD.get("running_image", WORLD["image_id"])).replace("{{json .State}}", json.dumps(thing.get("state", {"Status": "running"}), separators=(",", ":"))))
            else:
                os.kill(thing["pid"], signal.SIGTERM if verb == "stop" else signal.SIGKILL) if running(thing["pid"]) else None
                deadline = time.time() + 2
                while running(thing["pid"]) and time.time() < deadline:
                    time.sleep(0.05)
                if verb == "rm":
                    (STATE / ("container-" + name)).unlink(missing_ok=True)


def real_containers():
    """With real Docker, pretend that every process of the stand-in server computes on card 0."""
    def ask(*words):
        return subprocess.run(["docker", *words], capture_output=True, text=True).stdout.split()
    return [{"pid": pid, "cards": ["GPU-aaaa"]} for name in ask("ps", "-q", "--filter", "label=infergrade.vllm-run") for pid in ask("top", name, "-eo", "pid")[1:]]


def nvidia_smi():
    if ARGS and ARGS[0].startswith("--query-gpu="):
        for index, uuid, name in CARDS[:WORLD.get("cards", 2)]:
            used = 300 + (int(WORLD.get("memory_mib", "21800")) if any(uuid in WORLD.get("really_on", thing["cards"]) for thing in things("container").values()) else 0)
            cells = {"index": index, "uuid": uuid, "name": name, "driver_version": WORLD.get("driver", "595.71.05"), "memory.total": "24564", "memory.used": str(used),
                     "memory.free": str(24564 - 464 - used), "utilization.gpu": "97", "temperature.gpu": "61", "power.draw": "410.50"}
            print(", ".join(cells[field] for field in ARGS[0].split("=")[1].split(",")))
    elif ARGS and ARGS[0].startswith("--query-compute-apps="):
        for row in WORLD.get("other_programs", []):
            print(", ".join(row))
        found = real_containers() if WORLD.get("real_docker") else things("container").values()
        for thing in found:
            for card in WORLD.get("really_on", thing["cards"]):
                print("%s, %s, %s" % (card, thing["pid"], WORLD.get("memory_mib", "21800")))
    else:
        print("| NVIDIA-SMI 595.71.05   Driver Version: 595.71.05   %s: %s |" % (WORLD.get("cuda_label", "CUDA Version"), WORLD.get("cuda", "13.2")))


docker() if NAME == "docker" else nvidia_smi()
