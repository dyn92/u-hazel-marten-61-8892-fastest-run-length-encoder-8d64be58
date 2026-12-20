"""Fastest run-length encoder.

Reads the single input file in /input (one line of lowercase letters)
and writes its run-length encoding to the matching file in /output:
aaabbc -> a3b2c1.

Three encoders, chosen from a small sample of the input because the
hidden lines differ a lot in shape:

* chunked: 128-byte chunks are encoded once and memoised. Periodic
  lines (alternating letters, a repeating alphabet, one long run)
  reuse a handful of chunk encodings, so almost all work is cache
  hits. If the line stops repeating, it falls back to the plain loop
  for the rest instead of letting the cache grow.
* bigint: a big-integer XOR of the line with itself shifted by one
  byte marks every run boundary at C speed; separators are inserted
  at the boundaries, the line is split into runs, and each run is
  mapped to its encoding through a small table. Best when runs are
  mostly length 1 (or very long), where a per-letter loop wastes
  time on letters that start a new run.
* plain: a tight per-letter loop, best for the middle ground of
  short-but-not-single runs.
"""

import os
from itertools import groupby

# Decimal counts 0..99 as bytes, for emitting a run length without
# formatting it each time.
TABLE = [str(i).encode() for i in range(100)]
LETTERS = tuple(bytes([c]) for c in range(97, 123))
# Translation for a boundary mask: 0 (same letter as before) becomes
# 0xff, a placeholder deleted later; anything else (a boundary)
# becomes 0x00, the separator the line is split on.
MASK_TRANS = bytes([255] + [0] * 255)


def encode_plain(data):
    """Per-letter loop; data is non-empty bytes of lowercase letters."""
    out = bytearray()
    append = out.append
    extend = out.extend
    table = TABLE
    prev = data[0]
    count = 1
    for c in data[1:]:
        if c == prev:
            count += 1
        else:
            append(prev)
            if count < 10:
                append(count + 48)
            elif count < 100:
                extend(table[count])
            else:
                extend(str(count).encode())
            prev = c
            count = 1
    append(prev)
    if count < 10:
        append(count + 48)
    elif count < 100:
        extend(table[count])
    else:
        extend(str(count).encode())
    return bytes(out)


def encode_bigint(data):
    """Boundary-mask encoder; data is non-empty bytes."""
    n = len(data)
    if n == 1:
        return data + b"1"
    # Little-endian: byte i of (x ^ (x << 8)) is data[i] ^ data[i-1],
    # which is zero exactly where a run continues.
    x = int.from_bytes(data, "little")
    mask = (x ^ (x << 8)).to_bytes(n + 1, "little")
    # Interleave letters with mask bytes, turn boundary marks into
    # separators and delete the placeholders, then split into runs.
    expanded = bytearray(2 * n - 1)
    expanded[0::2] = data
    expanded[1::2] = mask[1:n].translate(MASK_TRANS)
    runs = bytes(expanded).translate(None, b"\xff").split(b"\x00")
    # Every run of up to 8 identical letters maps through the table;
    # a longer run falls back to a table built from the runs present.
    table = {ch * length: ch + str(length).encode()
             for ch in LETTERS for length in range(1, 9)}
    try:
        return b"".join(map(table.__getitem__, runs))
    except KeyError:
        table = {run: run[:1] + str(len(run)).encode()
                 for run in set(runs)}
        return b"".join(map(table.__getitem__, runs))


def encode_chunked(data):
    """Memoised 128-byte chunks, merging runs across chunk edges."""
    cache = {}
    get = cache.get
    out = bytearray()
    append = out.append
    extend = out.extend
    table = TABLE
    pend_c = -1  # letter of the run not yet emitted, -1 for none
    pend_n = 0
    misses = 0
    step = 128
    for i in range(0, len(data), step):
        chunk = data[i:i + step]
        entry = get(chunk)
        if entry is None:
            misses += 1
            if misses > 1024:
                # The line stopped repeating; finish with the plain
                # loop, first merging the pending run with the run
                # that starts the remainder.
                rest = data[i:]
                if pend_c >= 0:
                    stripped = rest.lstrip(bytes((pend_c,)))
                    pend_n += len(rest) - len(stripped)
                    append(pend_c)
                    extend(table[pend_n] if pend_n < 100
                           else str(pend_n).encode())
                    rest = stripped
                if rest:
                    extend(encode_plain(rest))
                return bytes(out)
            runs = [(k, len(list(g))) for k, g in groupby(chunk)]
            if len(runs) == 1:
                # One run: last count 0 marks it, so merging only
                # has to grow the pending run.
                entry = (runs[0][0], runs[0][1], b"", runs[0][0], 0)
            else:
                middle = b"".join(
                    bytes((k,)) + (table[n] if n < 100
                                   else str(n).encode())
                    for k, n in runs[1:-1])
                entry = (runs[0][0], runs[0][1], middle,
                         runs[-1][0], runs[-1][1])
            cache[chunk] = entry
        first_c, first_n, middle, last_c, last_n = entry
        if last_n == 0:
            if first_c == pend_c:
                pend_n += first_n
            else:
                if pend_c >= 0:
                    append(pend_c)
                    if pend_n < 10:
                        append(pend_n + 48)
                    elif pend_n < 100:
                        extend(table[pend_n])
                    else:
                        extend(str(pend_n).encode())
                pend_c, pend_n = first_c, first_n
            continue
        if first_c == pend_c:
            pend_n += first_n
            append(pend_c)
            if pend_n < 10:
                append(pend_n + 48)
            elif pend_n < 100:
                extend(table[pend_n])
            else:
                extend(str(pend_n).encode())
        else:
            if pend_c >= 0:
                append(pend_c)
                if pend_n < 10:
                    append(pend_n + 48)
                elif pend_n < 100:
                    extend(table[pend_n])
                else:
                    extend(str(pend_n).encode())
            append(first_c)
            if first_n < 10:
                append(first_n + 48)
            elif first_n < 100:
                extend(table[first_n])
            else:
                extend(str(first_n).encode())
        extend(middle)
        pend_c, pend_n = last_c, last_n
    if pend_c >= 0:
        append(pend_c)
        if pend_n < 10:
            append(pend_n + 48)
        elif pend_n < 100:
            extend(table[pend_n])
        else:
            extend(str(pend_n).encode())
    return bytes(out)


def encode(data):
    n = len(data)
    if n < 2:
        return data + b"1" if n else b""
    if n < 20000:
        return encode_plain(data)
    # Periodic lines reuse a few 128-byte chunks; check the first
    # 16 KiB before committing to the memoised encoder.
    if len({data[i:i + 128] for i in range(0, 16384, 128)}) <= 32:
        return encode_chunked(data)
    # Average run length in the first 8 KiB, from the boundary mask:
    # mask byte i is zero exactly where a run continues.
    sample = data[:8192]
    x = int.from_bytes(sample, "little")
    mask = (x ^ (x << 8)).to_bytes(len(sample) + 1, "little")
    transitions = len(sample) - mask[1:len(sample)].count(0)
    avg_run = len(sample) / (transitions + 1)
    if avg_run < 1.3 or avg_run > 8:
        return encode_bigint(data)
    return encode_plain(data)


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as f:
        data = f.read()
    # Strip whatever line end is present (LF, CR LF, or none) so it
    # is never counted as a run.
    if data[-1:] in (b"\n", b"\r"):
        data = data.rstrip(b"\r\n")
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open("/output/" + out_name, "wb") as f:
        f.write(encode(data))
        f.write(b"\n")


if __name__ == "__main__":
    main()
