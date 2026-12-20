"""Finite, private two-host evaluation. Forward model packets, log only summary statistics."""

import argparse
import base64
import gzip
import hashlib
import json
import os
import shlex
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from .stream_io import MARK, STATUS

LIMIT = 32 * 1024 * 1024


def info(variant, source, data):
    print(variant, source, json.dumps(data, ensure_ascii=False), flush=True)


@contextmanager
def session(host, root, cmd, control=None):
    args = [
        "ssh",
        "-T",
        "-oBatchMode=yes",
        "-oServerAliveInterval=20",
        "-oServerAliveCountMax=6",
        "-oForwardAgent=no",
        "-oForwardX11=no",
        "-oStrictHostKeyChecking=yes",
        "-oConnectTimeout=30",
        "-oIPQoS=none",
        "-S",
        str(control or "none"),
        host,
        "set -eu; umask 077; cd " + shlex.quote(root) + "; exec " + shlex.join(cmd),
    ]
    local = host == "local"
    p = subprocess.Popen(
        cmd if local else args,
        cwd=root if local else None,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        yield p
    finally:
        p.stdin.close()
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(8)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        p.stdout.close()


def receive(p, variant, source, end=False):
    for line in iter(lambda: p.stdout.readline(LIMIT + 1), b""):
        if len(line) > LIMIT:
            raise ValueError("Oversize packet")
        if MARK in line:
            if end:
                raise ValueError("Unexpected additional packet")
            payload = line.split(MARK, 1)[1].strip()
            data = gzip.decompress(base64.b64decode(payload, validate=True))
            return MARK + payload + b"\n", json.loads(data)
        if STATUS in line:
            info(variant, source, json.loads(line.split(STATUS, 1)[1]))
        elif any(
            word in line.lower()
            for word in (
                b"error",
                b"failed",
                b"exception",
                b"denied",
                b"timed out",
                b"exited",
                b"aborted",
                b"slurmstepd:",
                b"connection closed",
            )
        ):
            # No generated chains or code are printed here.
            print(
                variant,
                source,
                line[-260:].decode(errors="replace").rstrip(),
                file=sys.stderr,
                flush=True,
            )
    code = p.wait(timeout=10)
    if not end or code:
        raise RuntimeError(f"{source} terminated, status {code}, closing={end}")


def send(p, packet):
    p.stdin.write(packet)
    p.stdin.flush()


def probe(args, prefix):
    cmd = [
        "python3",
        "-B",
        "-u",
        "-c",
        (
            "import sys;sys.path.insert(0,'pipeline-src');"
            "from motion1000.view1k.stream_io import emit,take;"
            "emit({'operation':'ready'});emit(take());emit(take())"
        ),
    ]
    with session(args.cpu, args.root, prefix + cmd, args.control) as p:
        if receive(p, "probe", "renderer")[1] != {"operation": "ready"}:
            raise RuntimeError("Renderer session unavailable")
        for length in (250000, 520000):
            obj = {"sample": base64.b64encode(os.urandom(length)).decode()}
            packet = MARK + base64.b64encode(gzip.compress(json.dumps(obj).encode())) + b"\n"
            send(p, packet)
            if receive(p, "probe", "renderer")[1] != obj:
                raise RuntimeError("Packet corrupted")
            info("probe", "round_trip", {"bytes": len(packet)})
        receive(p, "probe", "renderer", True)


def run(args):
    v = args.variant
    prefix = [
        "srun",
        "-p",
        args.partition,
        *(["-A", args.account] if args.account else []),
        "--job-name=zsy_eval",
        "--nodes=1",
        "--ntasks=1",
        "--input=0",
        "-c",
        "6",
        "--mem=18G",
        "--time=00:05:00" if v == "probe" else "--time=12:00:00",
    ]
    if v == "probe":
        probe(args, prefix)
        return
    student = ["bash", "student.sh", v]
    if args.local:
        if os.environ.get("MT_SLURM_SINGLE") != "1" or not os.environ.get("SLURM_JOB_ID"):
            raise RuntimeError("Local mode requires the allocated GPU job")
        args.cpu = args.gpu = "local"
        prefix = ["env", "-u", "PYTHONPATH", "-u", "CUDA_VISIBLE_DEVICES"]
        student = [sys.executable, "-B", "-u", "generate_student.py", v]
    renderer = ["bash", "pipeline-src/motion1000/view1k/rollout.sh", v]
    max_rounds = 7
    if args.extend:
        renderer.append(str(args.extend))
        max_rounds = 6
    if args.write_probe:
        if v != "lora" or args.local:
            raise ValueError("The first-write probe needs the original two-host LoRA setup")
        renderer = ["bash", "pipeline-src/motion1000/view1k/write_probe.sh", *args.write_probe]
        student = ["env", "MOTION_PROBE_WRITE=1", *student]
        max_rounds = 1
    with session(
        args.cpu,
        args.root,
        prefix + renderer,
        args.control,
    ) as cpu:
        raw, request = receive(cpu, v, "renderer")
        if args.extend and request == {"operation": "done"}:
            receive(cpu, v, "renderer", True)
            info(v, "finished", {"rounds": 0})
            return
        with session(args.gpu, args.student, student) as gpu:
            count = 0
            while request["operation"] == "generate":
                count += 1
                if count > max_rounds:
                    raise RuntimeError("Excess rounds")
                info(
                    v,
                    "request",
                    {
                        "number": count,
                        "size": len(raw),
                        "digest": hashlib.sha256(
                            json.dumps(request, sort_keys=True).encode()
                        ).hexdigest(),
                    },
                )
                send(gpu, raw)
                reply, result = receive(gpu, v, "student")
                if [x["task"] for x in request["requests"]] != [x["task"] for x in result["responses"]]:
                    raise ValueError("Response order")
                send(cpu, reply)
                raw, request = receive(cpu, v, "renderer")
            if request != {"operation": "done"}:
                raise RuntimeError("No stop marker")
            send(gpu, raw)
            receive(gpu, v, "student", True)
            receive(cpu, v, "renderer", True)
    info(v, "finished", {"rounds": count})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("variant", choices=["probe", "base", "lora"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--control", type=Path)
    group = ap.add_mutually_exclusive_group()
    group.add_argument(
        "--extend", type=int, help="Continue only timed-out cases from this renderer job"
    )
    group.add_argument(
        "--write-probe",
        nargs=2,
        metavar=("JOB", "SHA256"),
        help="Recheck only the original second reply under a reasoning cap",
    )
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--cpu", default="lovelace")
    ap.add_argument("--gpu", default="js2")
    ap.add_argument("--account", default=os.getenv("SLURM_ACCOUNT"))
    ap.add_argument("--partition", default="small")
    run(ap.parse_args())
