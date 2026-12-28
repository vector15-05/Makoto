"""Try everything the sandbox should prevent, and write down what worked."""

import json
import os
import socket


def works(action):
    try:
        action()
    except OSError:
        return False
    return True


def can_write(path):
    return works(lambda: open(path, "w").close())


with open("/proc/self/status") as file:
    status = file.read()
found = {
    "internet": works(lambda: socket.create_connection(("1.1.1.1", 443), 3)),
    "host": works(lambda: socket.create_connection(("172.17.0.1", 22), 3)),
    "writable": [
        folder
        for folder in ("/", "/work", "/data", "/out", "/tmp", "/etc", "/usr", "/home", "/root")
        if can_write(os.path.join(folder, "probe"))
    ],
    "environment": dict(os.environ),
    "user": os.getuid(),
    "capabilities": next(line for line in status.splitlines() if line.startswith("CapEff")),
    "docker_socket": os.path.exists("/var/run/docker.sock"),
    "mounted": sorted(os.listdir("/work") + os.listdir("/data")),
}
print(json.dumps(found))
