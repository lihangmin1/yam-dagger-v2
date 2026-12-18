"""Length-framed NumPy messages over HTTP/pipes; never uses pickle."""
import io
import json
import struct

import numpy as np

MAX_MESSAGE = 32 * 1024 * 1024


def write_message(stream, metadata, **arrays):
    payload = io.BytesIO()
    np.savez(payload, _metadata=np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8), **arrays)
    data = payload.getvalue()
    if len(data) > MAX_MESSAGE:
        raise ValueError('RTC message too large')
    stream.write(struct.pack('!I', len(data)))
    stream.write(data)
    stream.flush()


def read_exact(stream, size):
    result = bytearray()
    while len(result) < size:
        chunk = stream.read(size - len(result))
        if not chunk:
            raise EOFError('RTC message stream closed')
        result.extend(chunk)
    return bytes(result)


def read_message(stream):
    size, = struct.unpack('!I', read_exact(stream, 4))
    if not 0 < size <= MAX_MESSAGE:
        raise ValueError('Invalid RTC message length')
    with np.load(io.BytesIO(read_exact(stream, size)), allow_pickle=False) as data:
        metadata = json.loads(data['_metadata'].tobytes())
        arrays = {key: data[key].copy() for key in data.files if key != '_metadata'}
    return metadata, arrays
