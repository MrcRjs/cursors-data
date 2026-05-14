# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "typer",
#   "pysam>=0.22",
# ]
# ///
"""
Inspect RNA-seq (or DNA-seq) alignments in BAM/CRAM for lab QC and spot-checks.

Typical immunology / RNA-seq workflow uses STAR, HISAT2, or similar emitters that
produce coordinate-sorted BAM or CRAM. This CLI helps you:

- confirm an index exists and the header matches expectations,
- run ``samtools flagstat`` when installed (full-library stats),
- print a small sample of alignments as TSV for spreadsheet review,
- count reads overlapping intervals from a BED (e.g. MHC / TCR loci on hg38).

**CRAM** requires ``--reference`` (same FASTA used at alignment time).

For production QC (Picard RNA-seq metrics, strand-specificity, gene counts), pair
this tool with established pipelines (nf-core/rnaseq, etc.); this script targets
fast interactive inspection on experiment day.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import TextIO

import pysam
import typer

app = typer.Typer(add_completion=False, help=__doc__ or "BAM/CRAM alignment inspector.")


def _open_alignment(
    path: Path,
    *,
    reference: Path | None,
) -> pysam.AlignmentFile:
    path = path.expanduser().resolve()
    suffix = path.suffix.lower()
    if suffix == ".cram":
        if reference is None:
            raise typer.BadParameter("CRAM inputs require --reference / -r (FASTA used when aligning).")
        ref = str(reference.expanduser().resolve())
        return pysam.AlignmentFile(str(path), "rc", reference_filename=ref)
    return pysam.AlignmentFile(str(path), "rb")


@app.command("header")
def cmd_header(
    alignment: Path = typer.Argument(..., exists=True, dir_okay=False, path_type=Path),
    reference: Path | None = typer.Option(
        None,
        "--reference",
        "-r",
        help="Reference FASTA (required for CRAM).",
    ),
) -> None:
    """Print SAM header text (@HD, @SQ, @RG, @PG)."""
    with _open_alignment(alignment, reference=reference) as af:
        typer.echo(af.text)


@app.command("index-check")
def cmd_index_check(
    alignment: Path = typer.Argument(..., exists=True, dir_okay=False, path_type=Path),
    reference: Path | None = typer.Option(None, "--reference", "-r"),
) -> None:
    """Verify that a BAI/CRAI index is present and readable."""
    with _open_alignment(alignment, reference=reference) as af:
        if not af.has_index():
            typer.secho("No index found (expected .bai beside BAM, or .crai beside CRAM).", fg=typer.colors.RED)
            raise typer.Exit(code=1)
        typer.secho("Index OK.", fg=typer.colors.GREEN)


def _run_flagstat(alignment: Path, samtools: str, reference: Path | None) -> str:
    """Run samtools flagstat; return stdout. Raises RuntimeError on failure."""
    alignment = alignment.expanduser().resolve()
    if shutil.which(samtools) is None:
        raise RuntimeError(f"'{samtools}' not found on PATH")
    cmd: list[str] = [samtools, "flagstat", str(alignment)]
    if reference is not None and alignment.suffix.lower() == ".cram":
        cmd = [samtools, "flagstat", "-T", str(reference.expanduser().resolve()), str(alignment)]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr or proc.stdout or "flagstat failed")
    return proc.stdout


def _write_bed_counts(
    alignment: Path,
    bed: Path,
    reference: Path | None,
    stream: TextIO,
) -> None:
    with _open_alignment(alignment, reference=reference) as af:
        if not af.has_index():
            raise RuntimeError("Indexed alignment required for bed-counts.")
        stream.write("chrom\tstart\tend\tname\tread_count\n")
        for raw in bed.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith("browser") or line.startswith("track"):
                continue
            cols = line.split()
            if len(cols) < 3:
                continue
            chrom, start_s, end_s = cols[0], cols[1], cols[2]
            name = cols[3] if len(cols) > 3 else "."
            start, end = int(start_s), int(end_s)
            n_reads = af.count(chrom, start, end)
            stream.write(f"{chrom}\t{start}\t{end}\t{name}\t{n_reads}\n")


@app.command("flagstat")
def cmd_flagstat(
    alignment: Path = typer.Argument(..., exists=True, dir_okay=False, path_type=Path),
    samtools: str = typer.Option("samtools", help="samtools binary on PATH."),
    reference: Path | None = typer.Option(None, "--reference", "-r"),
) -> None:
    """
    Run ``samtools flagstat`` for full-file mapping statistics.

    Falls back to a short message if ``samtools`` is not installed; install
    samtools for accurate totals on large files.
    """
    try:
        typer.echo(_run_flagstat(alignment, samtools, reference))
    except RuntimeError as exc:
        typer.secho(f"{exc}. Install HTSlib samtools for full-library flagstat.", fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from exc


def _flag_description(flag: int) -> str:
    parts: list[str] = []
    if flag & 0x1:
        parts.append("paired")
    if flag & 0x2:
        parts.append("proper_pair")
    if flag & 0x4:
        parts.append("unmapped")
    if flag & 0x8:
        parts.append("mate_unmapped")
    if flag & 0x10:
        parts.append("reverse")
    if flag & 0x20:
        parts.append("mate_reverse")
    if flag & 0x40:
        parts.append("read1")
    if flag & 0x80:
        parts.append("read2")
    if flag & 0x100:
        parts.append("secondary")
    if flag & 0x200:
        parts.append("qc_fail")
    if flag & 0x400:
        parts.append("duplicate")
    if flag & 0x800:
        parts.append("supplementary")
    return ";".join(parts) if parts else "primary"


@app.command("sample")
def cmd_sample(
    alignment: Path = typer.Argument(..., exists=True, dir_okay=False, path_type=Path),
    n: int = typer.Option(15, min=1, max=500, help="Number of alignment records to print."),
    skip_secondary: bool = typer.Option(True, help="Skip secondary/supplementary alignments."),
    reference: Path | None = typer.Option(None, "--reference", "-r"),
) -> None:
    """Emit the first N alignments as TSV (read name, flag, contig, pos, MAPQ, CIGAR, flag labels)."""
    with _open_alignment(alignment, reference=reference) as af:
        typer.echo("query_name\tflag\tflag_labels\treference_name\tpos\tmapping_quality\tcigar\tis_duplicate\tseq_len")
        emitted = 0
        for read in af:
            if skip_secondary and (read.is_secondary or read.is_supplementary):
                continue
            seq = read.query_sequence or ""
            ref_name = read.reference_name if not read.is_unmapped else "*"
            pos = 0 if read.is_unmapped else read.reference_start + 1
            typer.echo(
                f"{read.query_name}\t{read.flag}\t{_flag_description(read.flag)}\t"
                f"{ref_name}\t{pos}\t{read.mapping_quality}\t"
                f"{read.cigarstring or '*'}\t{read.is_duplicate}\t{len(seq)}"
            )
            emitted += 1
            if emitted >= n:
                break


@app.command("bed-counts")
def cmd_bed_counts(
    alignment: Path = typer.Argument(..., exists=True, dir_okay=False, path_type=Path),
    bed: Path = typer.Argument(..., exists=True, dir_okay=False, path_type=Path),
    reference: Path | None = typer.Option(None, "--reference", "-r"),
    out: Path | None = typer.Option(None, help="Write TSV here instead of stdout."),
) -> None:
    """
    Count primary alignments overlapping each BED interval (requires index).

    Uses ``pysam`` ``count`` (read pairs may contribute two hits). For RNA-seq
    over long MHC intervals this is usually an intentional “signal density” view.
    """
    bed = bed.expanduser().resolve()
    stream: TextIO = open(out, "w") if out else sys.stdout  # noqa: SIM115
    try:
        try:
            _write_bed_counts(alignment, bed, reference, stream)
        except RuntimeError as exc:
            typer.secho(str(exc), fg=typer.colors.RED)
            raise typer.Exit(code=1) from exc
    finally:
        if out is not None:
            stream.close()


@app.command("report")
def cmd_report(
    alignment: Path = typer.Argument(..., exists=True, dir_okay=False, path_type=Path),
    reference: Path | None = typer.Option(None, "--reference", "-r"),
    bed: Path | None = typer.Option(
        None,
        help="Optional BED (e.g. repo data/rnaseq-alignment-examples/regions_hg38_MHC_and_TRAC_stub.bed).",
    ),
    samtools: str = typer.Option("samtools"),
) -> None:
    """One-page lab summary: index status, @RG lines, optional flagstat, optional BED counts."""
    alignment = alignment.expanduser().resolve()
    typer.echo(f"=== Alignment file ===\n{alignment}\n")
    with _open_alignment(alignment, reference=reference) as af:
        typer.echo("=== Index ===")
        typer.echo("OK\n" if af.has_index() else "MISSING — create with samtools index\n")
        typer.echo("=== Read groups (@RG) ===")
        for line in af.text.splitlines():
            if line.startswith("@RG"):
                typer.echo(line)
        typer.echo("\n=== Reference sequence count (@SQ) ===")
        sq = sum(1 for line in af.text.splitlines() if line.startswith("@SQ"))
        typer.echo(f"{sq} sequences in header\n")

    if shutil.which(samtools):
        typer.echo("=== samtools flagstat ===")
        try:
            typer.echo(_run_flagstat(alignment, samtools, reference))
        except RuntimeError as exc:
            typer.secho(str(exc), fg=typer.colors.RED)
            raise typer.Exit(code=1) from exc
        typer.echo()
    else:
        typer.secho("(samtools not on PATH — skipped flagstat)\n", fg=typer.colors.YELLOW)

    if bed is not None:
        typer.echo(f"=== BED overlap counts: {bed} ===")
        try:
            _write_bed_counts(alignment, bed.expanduser().resolve(), reference, sys.stdout)
        except RuntimeError as exc:
            typer.secho(str(exc), fg=typer.colors.RED)
            raise typer.Exit(code=1) from exc


def main() -> None:
    app()


if __name__ == "__main__":
    main()
