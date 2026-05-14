# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
#   "polars>=1.40",
#   "pysam>=0.22",
# ]
# ///
"""
Generate tiny synthetic BAM (and optional CRAM) plus a simulated protein-abundance table.

Outputs under ``data/synthetic-omics/`` — small enough to commit (~tens of KB).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pysam

RNG = np.random.default_rng(42)

GENES = [
    "CD3E",
    "CD4",
    "CD8A",
    "IFNG",
    "TNF",
    "IL2",
    "IL6",
    "IL10",
    "FOXP3",
    "CTLA4",
    "PDCD1",
    "LAG3",
    "HAVCR2",
    "TIGIT",
    "ICOS",
    "CD28",
    "CD69",
    "GZMB",
    "PRF1",
    "EOMES",
    "TBX21",
    "RORC",
    "BCL6",
    "AICDA",
    "MS4A1",
    "CD19",
    "IGHM",
    "TRAC",
    "TRBC1",
    "TRBC2",
    "TRAV1-2",
    "STAT1",
    "STAT3",
    "NFKB1",
    "IRF4",
    "BATF",
    "TCF7",
    "LEF1",
    "CCR7",
    "CXCL9",
]

CONDITIONS = ["control", "IFNg", "TNFa", "IFNg_TNFa"]


def write_reference(fa_path: Path) -> None:
    """Two short chromosomes for toy alignments."""
    seq_a = "".join(RNG.choice(list("ACGT"), size=1800))
    seq_b = "".join(RNG.choice(list("ACGT"), size=1200))
    text = f">chrSynthA\n{seq_a}\n>chrSynthB\n{seq_b}\n"
    fa_path.parent.mkdir(parents=True, exist_ok=True)
    fa_path.write_text(text)


def write_protein_table(csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    n_per = 6
    for ci, cond in enumerate(CONDITIONS):
        for rep in range(n_per):
            sid = f"{cond}_rep{rep + 1}"
            for gi, gene in enumerate(GENES):
                base = 8.0 + 0.15 * gi + 0.4 * ci
                noise = RNG.normal(0, 0.55)
                treat = 0.0
                if cond == "IFNg" and gene in ("STAT1", "IFNG", "CXCL9"):
                    treat += 2.2
                if cond == "TNFa" and gene in ("TNF", "NFKB1", "IL6"):
                    treat += 1.8
                if cond == "IFNg_TNFa" and gene in ("STAT1", "NFKB1", "IL6", "IFNG"):
                    treat += 2.5
                abundance = float(base + noise + treat)
                rows.append(
                    {
                        "sample_id": sid,
                        "condition": cond,
                        "gene": gene,
                        "abundance_log2": abundance,
                    }
                )
    pl.DataFrame(rows).write_csv(csv_path)


def _fake_read(
    header: Any,
    qname: str,
    chrom: str,
    start: int,
    seq: str,
    *,
    is_rev: bool = False,
    flag_extra: int = 0,
    mapq: int = 60,
) -> pysam.AlignedSegment:
    """Single-end synthetic read (simpler than fake pairs for toy BAMs)."""
    a = pysam.AlignedSegment(header=header)
    a.query_name = qname
    a.query_sequence = seq
    a.flag = flag_extra
    if is_rev:
        a.flag |= 0x10
    a.reference_name = chrom
    a.reference_start = start
    a.mapping_quality = mapq
    a.cigar = [(pysam.CMATCH, len(seq))]
    a.set_tags([("RG", "demo2026")])
    return a


def chrom_lens_from_fa(fa_path: Path) -> dict[str, int]:
    lens: dict[str, int] = {}
    cur: str | None = None
    for line in fa_path.read_text().splitlines():
        if line.startswith(">"):
            cur = line[1:].strip().split()[0]
            lens[cur] = 0
        elif cur and line.strip():
            lens[cur] += len(line.strip())
    return lens


def write_bam(bam_path: Path, chrom_lens: dict[str, int]) -> None:
    header = {
        "HD": {"VN": "1.6", "SO": "coordinate"},
        "SQ": [{"SN": n, "LN": ln} for n, ln in chrom_lens.items()],
        "RG": [{"ID": "demo2026", "SM": "synthetic_pool", "PL": "ILLUMINA"}],
    }
    bam_path.parent.mkdir(parents=True, exist_ok=True)
    reads: list[pysam.AlignedSegment] = []
    with pysam.AlignmentFile(str(bam_path), "wb", header=header) as out:
        hdr = out.header
        ridx = 0
        for chrom, ln in chrom_lens.items():
            for pos in range(40, min(ln - 60, 900), 28):
                ridx += 1
                seq = "".join(RNG.choice(list("ACGT"), size=48))
                mq = int(RNG.integers(0, 61))
                reads.append(
                    _fake_read(
                        hdr,
                        f"read{ridx:05d}",
                        chrom,
                        pos,
                        seq,
                        is_rev=bool(ridx % 3),
                        mapq=mq,
                    )
                )
        reads.append(
            _fake_read(
                hdr,
                "read_secondary_001",
                "chrSynthA",
                100,
                "G" * 40,
                flag_extra=0x100,
                mapq=0,
            )
        )
        order = {out.references[i]: i for i in range(out.nreferences)}
        reads.sort(key=lambda a: (order[a.reference_name], a.reference_start, a.flag))
        for a in reads:
            out.write(a)
    pysam.index(str(bam_path))


def maybe_write_cram(bam_path: Path, ref_path: Path, cram_path: Path) -> bool:
    st = shutil.which("samtools")
    if st is None:
        return False
    try:
        subprocess.run(
            [st, "view", "-C", "-T", str(ref_path), "-o", str(cram_path), str(bam_path)],
            check=True,
            capture_output=True,
        )
        subprocess.run([st, "index", str(cram_path)], check=True, capture_output=True)
    except subprocess.CalledProcessError:
        return False
    return True


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    out_dir = root / "data" / "synthetic-omics"
    ref = out_dir / "reference" / "mini_chr.fa"
    bam = out_dir / "alignments" / "mini_demo.bam"
    cram = out_dir / "alignments" / "mini_demo.cram"
    csv_path = out_dir / "tables" / "protein_abundance_simulated.csv"

    write_reference(ref)
    chrom_lens = chrom_lens_from_fa(ref)
    write_bam(bam, chrom_lens)
    write_protein_table(csv_path)
    wrote_cram = maybe_write_cram(bam, ref, cram)

    print("Wrote:", ref, bam, f"{bam}.bai", csv_path, sep="\n  ")
    if wrote_cram:
        print("  ", cram, f"{cram}.crai", sep="\n  ")
    else:
        print("(samtools not found — skipped CRAM; notebook still uses BAM.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
