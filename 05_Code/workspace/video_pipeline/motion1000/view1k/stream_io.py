"""Stream a finite inference test over existing SSH sessions. No listening socket."""

import base64
import gzip
import json
import sys

MARK = b"MT_MESSAGE "
STATUS = b"MT_PROGRESS "


def emit(obj):
    payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()
    sys.stdout.buffer.write(MARK + base64.b64encode(gzip.compress(payload, compresslevel=1)) + b"\n")
    sys.stdout.buffer.flush()


def take():
    line = sys.stdin.buffer.readline()
    if not line.startswith(MARK):
        raise EOFError("Missing inference packet")
    return json.loads(gzip.decompress(base64.b64decode(line[len(MARK) :])))


def progress(**obj):
    print(STATUS.decode() + json.dumps(obj), flush=True)
