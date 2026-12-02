#!/usr/bin/env python3
"""Read IGV .tdf files (GSE252908 dog whole-blood WGBS, CanFam3.1) at the TBS panel's CpGs, without igvtools.

TDF layout (IGV TDFReader, version 4, little-endian): magic 'TDF4', version, index position/size, header
(window functions, track type/line, track names, genome, flags); the index lists datasets ('/chr1/raw' ...)
and groups; each dataset has a tile table; tiles are zlib-compressed when flags & 1 and hold 'bed',
'variableStep' or 'fixedStep' records. Only the '/<chrom>/raw' datasets are read.

Panel CpGs (canFam4, 1-based C) are mapped to canFam3 through the UCSC canFam3ToCanFam4 chain, walked in
reverse (query side = canFam4). Methylpy-style levels are stored per C, so the C (+ strand) and the G of the
CpG (- strand, pos + 1 in canFam3 when the chain is forward) are averaged when both are present.

Usage: tdf_panel.py CHAIN PANEL_CPGS(chr:pos keys, one per line) OUT.tsv FILE.tdf [FILE.tdf ...]
"""
import bisect, gzip, struct, sys, zlib
from collections import defaultdict
import numpy as np


class R:
    def __init__(self, b): self.b, self.i = b, 0
    def int(self): v = struct.unpack_from("<i", self.b, self.i)[0]; self.i += 4; return v
    def long(self): v = struct.unpack_from("<q", self.b, self.i)[0]; self.i += 8; return v
    def float(self): v = struct.unpack_from("<f", self.b, self.i)[0]; self.i += 4; return v
    def str(self):
        j = self.b.index(b"\0", self.i); s = self.b[self.i:j].decode(); self.i = j + 1; return s
    def ints(self, n): v = np.frombuffer(self.b, "<i4", n, self.i); self.i += 4 * n; return v
    def floats(self, n): v = np.frombuffer(self.b, "<f4", n, self.i); self.i += 4 * n; return v


def read_tdf(path, wanted):
    """wanted: {chrom: sorted np.array of 0-based canFam3 positions}. Returns {(chrom, pos0): value}."""
    out = {}
    with open(path, "rb") as fh:
        h = R(fh.read(24))
        assert h.b[:4] == b"TDF4", "not a TDF4 file"
        h.i = 4; version = h.int(); ipos = h.long(); isize = h.int(); hsize = h.int()
        hdr = R(fh.read(hsize))
        for _ in range(hdr.int()): hdr.str()                     # window functions
        hdr.str(); hdr.str()                                    # track type, track line
        for _ in range(hdr.int()): hdr.str()                     # track names
        if version >= 3: hdr.str(); flags = hdr.int()
        else: flags = 0
        fh.seek(ipos); ix = R(fh.read(isize))
        dsets = {}
        for _ in range(ix.int()):
            name = ix.str(); p = ix.long(); s = ix.int(); dsets[name] = (p, s)
        for name, (p, s) in dsets.items():
            parts = name.strip("/").split("/")
            if len(parts) != 2 or parts[1] != "raw" or parts[0] not in wanted:
                continue
            chrom = parts[0]; want = wanted[chrom]
            fh.seek(p); d = R(fh.read(s))
            for _ in range(d.int()): d.str(); d.str()               # attributes
            d.str(); tile_w = d.float(); ntiles = d.int()
            tiles = [(d.long(), d.int()) for _ in range(ntiles)]
            for t, (tp, ts) in enumerate(tiles):
                if tp <= 0 or ts <= 0:
                    continue
                lo, hi = t * tile_w, (t + 1) * tile_w
                a, b = np.searchsorted(want, lo), np.searchsorted(want, hi)
                if b <= a:
                    continue                                   # no panel CpG in this tile: skip decompression
                fh.seek(tp); raw = fh.read(ts)
                tr = R(zlib.decompress(raw) if flags & 1 else raw)
                kind = tr.str()
                if kind in ("bed", "bedWithName"):
                    n = tr.int(); st = tr.ints(n); tr.ints(n); nt = tr.int(); v = tr.floats(n)
                elif kind == "variableStep":
                    tr.int(); tr.float(); n = tr.int(); st = tr.ints(n); nt = tr.int(); v = tr.floats(n)
                elif kind == "fixedStep":
                    n = tr.int(); s0 = tr.int(); span = tr.float(); nt = tr.int(); v = tr.floats(n)
                    st = (s0 + np.arange(n) * span).astype(int)
                else:
                    continue
                sel = np.isin(st, want[a:b])
                for x, y in zip(st[sel], v[sel]):
                    if np.isfinite(y):
                        out[(chrom, int(x))] = float(y)
    return out


def chain_q_to_t(path):
    """Index chain blocks by the QUERY side (canFam4) so canFam4 -> canFam3 lookups work: (qstart, qend, t, strand)."""
    blocks = defaultdict(list)
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("chain"):
                f = line.split(); tname, tstart = f[2], int(f[5]); qname, qsize, qstrand, qstart = f[7], int(f[8]), f[9], int(f[10])
                t, q = tstart, qstart; score = float(f[1]); continue
            f = line.split()
            if not f: continue
            size = int(f[0])
            if qstrand == "+":
                blocks[qname].append((q, q + size, tname, t, "+", score))
            else:                                               # store on + strand coordinates of the query
                blocks[qname].append((qsize - q - size, qsize - q, tname, t, "-", score))
            if len(f) == 3: t += size + int(f[1]); q += size + int(f[2])
    for c in blocks: blocks[c].sort()
    return {c: (b, [x[0] for x in b]) for c, b in blocks.items()}


def lift_back(idx, chrom, pos0):
    if chrom not in idx: return None
    b, st = idx[chrom]; i = bisect.bisect_right(st, pos0) - 1; best = None
    for j in range(max(0, i - 50), i + 1):
        q0, q1, tn, t0, strand, score = b[j]
        if q0 <= pos0 < q1 and (best is None or score > best[3]):
            tp = t0 + (pos0 - q0) if strand == "+" else t0 + (q1 - 1 - pos0)
            best = (tn, tp, strand, score)
    return best


def main():
    chain, keys_p, out, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    keys = [l.strip() for l in open(keys_p) if l.strip()]
    idx = chain_q_to_t(chain)
    m = {}
    wanted = defaultdict(set)
    for k in keys:
        c, p = k.split(":"); x = lift_back(idx, c, int(p) - 1)
        if not x: continue
        tn, tp, strand, _ = x
        cpos = tp if strand == "+" else tp - 1                   # C of the CpG on canFam3 (0-based)
        m[k] = (tn, cpos); wanted[tn].update((cpos, cpos + 1))   # methylpy stores C (+) and G (-) positions
    wanted = {c: np.array(sorted(v)) for c, v in wanted.items()}
    print(f"panel CpGs {len(keys)}, lifted to canFam3 {len(m)}", flush=True)
    cols = []
    for f in files:
        vals = read_tdf(f, wanted)
        col = {}
        for k, (c, p) in m.items():
            v = [vals[x] for x in ((c, p), (c, p + 1)) if x in vals]
            if v: col[k] = float(np.mean(v))
        cols.append((f.split("/")[-1].split(".")[0], col))
        print(f"{f}: {len(col)} panel CpGs with a value", flush=True)
    with open(out, "w") as fo:
        fo.write("k\t" + "\t".join(n for n, _ in cols) + "\n")
        for k in m:
            fo.write(k + "\t" + "\t".join(f"{c[k]:.4f}" if k in c else "" for _, c in cols) + "\n")


if __name__ == "__main__":
    main()
