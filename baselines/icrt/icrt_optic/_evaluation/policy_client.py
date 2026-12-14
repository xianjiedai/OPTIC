"""Framed JSON over TCP (a 4-byte big-endian length, then UTF-8 JSON): the policy-server protocol of optic.policy."""
from __future__ import annotations
import json
import socket
import struct
from typing import Any

MAX_PACKET_BYTES = 32 * 1024 * 1024


def _receive_exact(connection: socket.socket, length: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < length:
        packet = connection.recv(length - len(chunks))
        if not packet:
            raise ConnectionError("Policy server disconnected")
        chunks.extend(packet)
    return bytes(chunks)


def send_json(connection: socket.socket, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, allow_nan=False).encode()
    if len(encoded) > MAX_PACKET_BYTES:
        raise ValueError("Oversized policy packet")
    connection.sendall(struct.pack("!I", len(encoded)) + encoded)


def receive_json(connection: socket.socket) -> dict[str, Any]:
    length = struct.unpack("!I", _receive_exact(connection, 4))[0]
    if length > MAX_PACKET_BYTES:
        raise ValueError("Oversized policy packet")
    return json.loads(_receive_exact(connection, length))

