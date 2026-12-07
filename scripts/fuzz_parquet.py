"""Fuzz EvalSuite's Parquet reader with corrupted files (bit flips, hostile lengths, truncation, inserted bytes).

    python scripts/fuzz_parquet.py 20000

Every file must either read or raise ParquetError: any other exception, a read over 5 s, or a MemoryError fails.
Needs pyarrow (to write the valid seed files).
"""

import collections
import io
import random
import signal
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq

from evalsuite._parquet import ParquetError, read_parquet


class HangError(Exception):
    pass


def al(*_):
    raise HangError()


signal.signal(signal.SIGALRM, al)
t = pa.table(
    {
        "i": list(range(300)),
        "s": [f"x{i % 9}" for i in range(300)],
        "l": [[i, i + 1] for i in range(300)],
        "st": [{"a": [str(i)], "b": i} for i in range(300)],
    }
)
seeds = []
for comp in ("none", "snappy", "gzip"):
    for dic in (True, False):
        for ver in ("1.0", "2.0"):
            b = io.BytesIO()
            pq.write_table(
                t,
                b,
                compression=comp,
                use_dictionary=dic,
                data_page_version=ver,
                row_group_size=100,
                data_page_size=300,
            )
            seeds.append(b.getvalue())
b = io.BytesIO()
pq.write_table(t, b, use_dictionary=False, column_encoding={"i": "DELTA_BINARY_PACKED", "s": "DELTA_BYTE_ARRAY"})
seeds.append(b.getvalue())
rnd = random.Random(0)  # noqa: S311 - reproducible fuzzing, not cryptography
bad = collections.Counter()

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
start = time.time()
slow = 0
for _ in range(N):
    d = bytearray(rnd.choice(seeds))
    m = rnd.random()
    if m < 0.5:
        for _ in range(rnd.randint(1, 8)):
            i = rnd.randrange(len(d))
            d[i] = rnd.randrange(256)
    elif m < 0.7:
        i = rnd.randrange(len(d))
        d[i : i + 4] = rnd.choice([b"\xff\xff\xff\x7f", b"\x00\x00\x00\x80", b"\xff\xff\xff\xff"])
    elif m < 0.85:
        d = d[: rnd.randrange(len(d))] + d[-8:]
    else:
        i = rnd.randrange(len(d))
        d[i:i] = bytes(rnd.randrange(256) for _ in range(rnd.randint(1, 30)))
    signal.alarm(5)
    t0 = time.time()
    try:
        read_parquet(bytes(d))
    except ParquetError:
        pass
    except HangError:
        bad["HANG"] += 1
    except MemoryError:
        bad["MemoryError"] += 1
    except Exception as e:
        key = type(e).__name__ + ": " + str(e)[:80]
        bad[key] += 1
    finally:
        signal.alarm(0)
    if time.time() - t0 > 1:
        slow += 1
print(f"{N} mutated files in {time.time() - start:.0f}s; slow(>1s)={slow}")
for k, v in bad.most_common(10):
    print(v, k)
sys.exit(1 if bad else 0)
