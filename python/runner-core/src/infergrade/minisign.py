"""Check a minisign signature with the standard library alone: the kind that the desktop app's updater files (`.sig`) have.

Python has no Ed25519, and neither has the openssl that a Mac brings. So the check is here, after RFC 8032, section 5.1.7. It only ever
handles public data, so its time may depend on it. Nothing here can sign.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
from typing import NamedTuple, Optional, Tuple

P = 2 ** 255 - 19
ORDER = 2 ** 252 + 27742317777372353535851937790883648493
D = -121665 * pow(121666, P - 2, P) % P
ROOT = pow(2, (P - 1) // 4, P)  # of -1
Point = Tuple[int, int, int, int]  # x = X/Z, y = Y/Z, x*y = T/Z


class Signature(NamedTuple):
    key_id: bytes
    value: bytes
    comment: str  # signed too: the file's name, and in newer ones its version
    comment_value: bytes


def add(one: Point, other: Point) -> Point:
    a, b = (one[1] - one[0]) * (other[1] - other[0]) % P, (one[1] + one[0]) * (other[1] + other[0]) % P
    c, d = 2 * one[3] * other[3] * D % P, 2 * one[2] * other[2] % P
    e, f, g, h = b - a, d - c, d + c, b + a
    return e * f % P, g * h % P, f * g % P, e * h % P


def times(number: int, point: Point) -> Point:
    result = (0, 1, 1, 0)
    while number:
        if number & 1:
            result = add(result, point)
        point, number = add(point, point), number >> 1
    return result


def point_from(data: bytes) -> Optional[Point]:
    """None for bytes that are no point, or one written in another way than the only allowed one."""
    y = int.from_bytes(data, "little")
    sign, y = y >> 255, y & (1 << 255) - 1
    if len(data) != 32 or y >= P:
        return None
    square = (y * y - 1) * pow(D * y * y + 1, P - 2, P) % P
    x = pow(square, (P + 3) // 8, P)
    if (x * x - square) % P:
        x = x * ROOT % P
    if (x * x - square) % P or (x == 0 and sign):
        return None
    if x & 1 != sign:
        x = P - x
    return x, y, 1, x * y % P


BASE = point_from((4 * pow(5, P - 2, P) % P).to_bytes(32, "little"))


def ed25519_valid(key: bytes, message: bytes, value: bytes) -> bool:
    if len(value) != 64 or BASE is None:
        return False
    owner, random, scalar = point_from(key), point_from(value[:32]), int.from_bytes(value[32:], "little")
    if owner is None or random is None or scalar >= ORDER:
        return False
    challenge = int.from_bytes(hashlib.sha512(value[:32] + key + message).digest(), "little") % ORDER
    left, right = times(scalar, BASE), add(random, times(challenge, owner))
    return not (left[0] * right[2] - right[0] * left[2]) % P and not (left[1] * right[2] - right[1] * left[2]) % P


def read_key(text: str) -> Tuple[bytes, bytes]:
    """The key's id and the key, from the form that tauri.conf.json has: base64 of a minisign key file."""
    data = base64.b64decode(base64.b64decode(text, validate=True).decode("utf-8").splitlines()[1], validate=True)
    if len(data) != 42 or data[:2] != b"Ed":
        raise ValueError("not a minisign key")
    return data[2:10], data[10:]


def read_signature(text: str) -> Signature:
    """From a `.sig` file as Tauri writes it: base64 of a minisign signature file. ValueError if it is something else."""
    try:
        lines = base64.b64decode(text.strip(), validate=True).decode("utf-8").splitlines()
        data, comment_value = base64.b64decode(lines[1], validate=True), base64.b64decode(lines[3], validate=True)
    except (binascii.Error, UnicodeError, IndexError) as error:
        raise ValueError("not a minisign signature") from error
    # ED: the signature is of the file's BLAKE2b hash. The older kind, of the file itself, is not in use here
    if len(data) != 74 or data[:2] != b"ED" or not lines[2].startswith("trusted comment: "):
        raise ValueError("not a minisign signature of a hashed file")
    return Signature(data[2:10], data[10:], lines[2][len("trusted comment: "):], comment_value)


def comment_valid(key: str, signature: Signature) -> bool:
    return ed25519_valid(read_key(key)[1], signature.value + signature.comment.encode("utf-8"), signature.comment_value)


def valid(key: str, signature: Signature, blake2b: bytes) -> bool:
    """Whether the owner of this key signed the file with this BLAKE2b-512 hash, and the signature's comment."""
    key_id, public = read_key(key)
    return signature.key_id == key_id and ed25519_valid(public, blake2b, signature.value) and comment_valid(key, signature)
