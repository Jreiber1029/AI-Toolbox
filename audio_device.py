"""Which PipeWire speaker and mic KOMA uses (shared by koma_voice.py, tts_worker.py, wake_listener.py).

KOMA_AUDIO (set by koma_voice.py --audio) is matched against each node's name and description,
case-insensitively: "Jabra" (default) for the Jabra Speak 510, "L850" for the Bluetooth headset.
Only json and subprocess are used, so every venv can import it.
"""
import json
import os
import subprocess

DEFAULT = "Jabra"


def wanted():
    return os.environ.get("KOMA_AUDIO") or DEFAULT


def find_node(media_class, prefer=None):
    """node.name of the first Audio/Sink or Audio/Source matching KOMA_AUDIO (or `prefer`, if present)."""
    match = wanted().lower()
    nodes = [n.get("info", {}).get("props", {}) or {}
             for n in json.loads(subprocess.check_output(["pw-dump"], text=True))]
    nodes = [p for p in nodes if p.get("media.class") == media_class and "node.name" in p]
    if prefer and any(p["node.name"] == prefer for p in nodes):
        return prefer
    for p in nodes:
        if match in p["node.name"].lower() or match in str(p.get("node.description", "")).lower():
            return p["node.name"]
    return None


def find_node_id(media_class):
    """PipeWire object id of the matching node, for wpctl (None if it isn't connected)."""
    name = find_node(media_class)
    for n in json.loads(subprocess.check_output(["pw-dump"], text=True)):
        if (n.get("info", {}).get("props", {}) or {}).get("node.name") == name and name:
            return str(n["id"])
    return None
