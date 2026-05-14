# /// script
# dependencies = [
#     "marimo",
#     "plotly==6.7.0",
#     "polars==1.40.1",
#     "numpy",
#     "pysam>=0.22",
# ]
# requires-python = ">=3.13"
# ///

import marimo

__generated_with = "0.23.6"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def notebook_imports():
    import json
    import math
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    import polars as pl
    import pysam
    from plotly.subplots import make_subplots

    return Path, go, json, make_subplots, math, mo, np, pl, pysam


@app.cell(hide_code=True)
def intro_markdown(mo):
    mo.md(r"""
    # Protein Engineering Demo

    This notebook is a complete assay-to-structure workflow for enzyme engineering.
    We start from tabular mutational assay data, identify signal in sequence space,
    and then project those effects onto a 3D protein structure for interactive exploration.
    """)
    return


@app.cell(hide_code=True)
def data_loading_markdown(mo):
    mo.md(r"""
    ## Load assay tables

    We use two assay views of the same engineering problem:
    - `cs1c02786_si_002.csv`: conversion activity (`mean`)
    - `cs1c02786_si_003.csv`: chiral selectivity (`r_enantiomeric_excess`)

    Keeping these tables separate helps us reason about multi-objective tradeoffs.
    """)
    return


@app.cell(hide_code=True)
def load_conversion_table(Path, pl):
    conversion_table_path = Path("data/ired-novartis/cs1c02786_si_002.csv")
    df_conversion = pl.read_csv(conversion_table_path)
    df_conversion
    return (df_conversion,)


@app.cell(hide_code=True)
def chirality_loading_markdown(mo):
    mo.md(r"""
    ## Load chirality table

    This table tracks enantiomeric excess values for selected mutants.
    """)
    return


@app.cell(hide_code=True)
def load_chirality_table(Path, pl):
    chirality_table_path = Path("data/ired-novartis/cs1c02786_si_003.csv")
    df_chirality = pl.read_csv(chirality_table_path)
    df_chirality
    return (df_chirality,)


@app.cell(hide_code=True)
def correlation_analysis_markdown(mo):
    mo.md(r"""
    ## Correlation between conversion and chirality

    First, we quantify whether improved conversion tends to co-occur with improved selectivity.
    We restrict to mutants present in both tables, then compare their joint behavior.
    """)
    return


@app.cell(hide_code=True)
def prepare_intersection_dataset(df_chirality, df_conversion):
    intersection_cols = ["mutation", "r_enantiomeric_excess", "mean"]

    chirality_selected = df_chirality.select(["mutation", "r_enantiomeric_excess"])
    conversion_selected = df_conversion.select(["mutation", "mean"])

    df_intersection = (
        chirality_selected.join(conversion_selected, on="mutation", how="inner")
        .drop_nulls(intersection_cols)
        .unique(subset=["mutation"])
        .sort("mutation")
        .with_row_index(name="mutation_index")
    )

    df_intersection
    return (df_intersection,)


@app.cell(hide_code=True)
def plotly_intersection_scatter(df_intersection, go):
    scatter_plot = go.Figure(
        data=go.Scatter(
            x=df_intersection["mean"].to_list(),
            y=df_intersection["r_enantiomeric_excess"].to_list(),
            mode="markers",
            text=df_intersection["mutation"].to_list(),
            marker=dict(size=8, opacity=0.75),
            hovertemplate=(
                "mutation=%{text}<br>"
                "mean=%{x:.4f}<br>"
                "r_enantiomeric_excess=%{y:.4f}<extra></extra>"
            ),
        )
    )
    scatter_plot.update_layout(
        title="Intersection mutants: conversion vs chirality",
        xaxis_title="mean (conversion)",
        yaxis_title="r_enantiomeric_excess (chirality)",
    )
    scatter_plot
    return


@app.cell(hide_code=True)
def scatter_interpretation_note(mo):
    mo.md(r"""
    **Interpretation:** I do not see a clear correlation between `r_enantiomeric_excess` and `mean` in the intersection scatter plot.
    """)
    return


@app.cell(hide_code=True)
def plotly_value_ecdfs(df_intersection, go):
    def ecdf(values: list[float]) -> tuple[list[float], list[float]]:
        sorted_values = sorted(values)
        n = len(sorted_values)
        y = [(i + 1) / n for i in range(n)]
        return sorted_values, y


    mean_values = [float(v) for v in df_intersection["mean"].to_list()]
    chirality_values = [
        float(v) for v in df_intersection["r_enantiomeric_excess"].to_list()
    ]

    x_mean, y_mean = ecdf(mean_values)
    x_chiral, y_chiral = ecdf(chirality_values)

    ecdf_plot = go.Figure()
    ecdf_plot.add_trace(
        go.Scatter(
            x=x_mean,
            y=y_mean,
            mode="lines",
            name="mean (conversion)",
            line=dict(shape="hv"),
        )
    )
    ecdf_plot.add_trace(
        go.Scatter(
            x=x_chiral,
            y=y_chiral,
            mode="lines",
            name="r_enantiomeric_excess (chirality)",
            line=dict(shape="hv"),
        )
    )
    ecdf_plot.update_layout(
        title="ECDFs for conversion and chirality values",
        xaxis_title="Value",
        yaxis_title="ECDF",
    )
    ecdf_plot
    return


@app.cell(hide_code=True)
def single_point_heatmap_markdown(mo):
    mo.md(r"""
    ## Single-point mutant landscape

    To make residue-level interpretation easier, we focus on canonical single substitutions
    (mutations matching `WT + position + MUT`, no `;`).

    This heatmap shows:
    - x-axis: sequence position
    - y-axis: mutated amino-acid letter
    - color: conversion `mean`

    Hover also reports chirality when available.
    """)
    return


@app.cell(hide_code=True)
def plot_single_point_heatmap(df_chirality, df_conversion, go, pl):
    df_single_point = (
        df_conversion.filter(pl.col("mutation").is_not_null())
        .filter(~pl.col("mutation").str.contains(";"))
        .filter(pl.col("mutation").str.contains(r"^[A-Z]\d+[A-Z]$"))
        .with_columns(
            [
                pl.col("mutation")
                .str.extract(r"^[A-Z](\d+)[A-Z]$", 1)
                .cast(pl.Int64)
                .alias("position"),
                pl.col("mutation")
                .str.extract(r"^[A-Z]\d+([A-Z])$", 1)
                .alias("mut_aa"),
            ]
        )
    )

    df_single_point_joined = df_single_point.join(
        df_chirality.select(["mutation", "r_enantiomeric_excess"]),
        on="mutation",
        how="left",
    )

    df_single_point_heatmap = df_single_point_joined.group_by(
        ["position", "mut_aa"]
    ).agg(
        [
            pl.col("mean").mean().alias("mean"),
            pl.col("mutation").first().alias("example_mutation"),
            pl.col("r_enantiomeric_excess").mean().alias("r_enantiomeric_excess"),
            pl.len().alias("n_records"),
        ]
    )

    x_positions = sorted(
        df_single_point_heatmap.get_column("position").unique().to_list()
    )
    y_letters = sorted(
        df_single_point_heatmap.get_column("mut_aa").unique().to_list()
    )

    x_index = {position: idx for idx, position in enumerate(x_positions)}
    y_index = {letter: idx for idx, letter in enumerate(y_letters)}

    z_matrix = [[None for _ in x_positions] for _ in y_letters]
    text_matrix = [["" for _ in x_positions] for _ in y_letters]

    for row in df_single_point_heatmap.iter_rows(named=True):
        i = y_index[row["mut_aa"]]
        j = x_index[row["position"]]
        z_matrix[i][j] = row["mean"]
        chirality_value = row["r_enantiomeric_excess"]
        chirality_text = (
            "NA" if chirality_value is None else f"{chirality_value:.4f}"
        )
        text_matrix[i][j] = (
            f"mutation={row['example_mutation']}<br>"
            f"r_enantiomeric_excess={chirality_text}<br>"
            f"n_records={row['n_records']}"
        )

    single_point_heatmap = go.Figure(
        data=go.Heatmap(
            x=x_positions,
            y=y_letters,
            z=z_matrix,
            text=text_matrix,
            colorscale="Viridis",
            colorbar=dict(title="mean"),
            hovertemplate=(
                "position=%{x}<br>"
                "mutation_letter=%{y}<br>"
                "mean=%{z:.4f}<br>"
                "%{text}<extra></extra>"
            ),
        )
    )

    single_point_heatmap.update_layout(
        title="Single-point mutants: conversion heatmap",
        xaxis_title="Position",
        yaxis_title="Mutation letter",
    )

    single_point_heatmap
    return (df_single_point,)


@app.cell(hide_code=True)
def single_point_heatmap_interpretation_note(mo):
    mo.md(r"""
    **Interpretation:** I am seeing hotspot positions with potentially strong mutational effects, suggesting there are beneficial mutations to target at those sites.
    """)
    return


@app.cell(hide_code=True)
def average_effect_by_position_markdown(mo):
    mo.md(r"""
    ## Average mutational effect by position

    Here we collapse amino-acid identity and ask a simpler question:
    *on average, how sensitive is each position to mutation?*

    This gives a position-level prioritization signal before moving to structure.
    """)
    return


@app.cell(hide_code=True)
def plot_average_effect_by_position(df_single_point, go, pl):
    df_position_effect = (
        df_single_point.group_by("position")
        .agg(pl.col("mean").mean().alias("average_mutational_effect"))
        .sort("position")
    )

    position_effect_plot = go.Figure(
        data=go.Scatter(
            x=df_position_effect["position"].to_list(),
            y=df_position_effect["average_mutational_effect"].to_list(),
            mode="lines+markers",
            marker=dict(size=5),
            line=dict(width=2),
            hovertemplate=(
                "position=%{x}<br>"
                "average_mutational_effect=%{y:.4f}<extra></extra>"
            ),
        )
    )

    position_effect_plot.update_layout(
        title="Average mutational effect by position",
        xaxis_title="Position",
        yaxis_title="Average mutational effect",
    )

    position_effect_plot
    return


@app.cell(hide_code=True)
def build_position_effect_tables(df_chirality, df_single_point, pl):
    df_single_point_chirality = (
        df_chirality.filter(pl.col("mutation").is_not_null())
        .filter(~pl.col("mutation").str.contains(";"))
        .filter(pl.col("mutation").str.contains(r"^[A-Z]\d+[A-Z]$"))
        .with_columns(
            pl.col("mutation")
            .str.extract(r"^[A-Z](\d+)[A-Z]$", 1)
            .cast(pl.Int64)
            .alias("position")
        )
    )

    # Backward-compatible names: these remain the mean summaries.
    df_position_effect_conversion = (
        df_single_point.group_by("position")
        .agg(pl.col("mean").mean().alias("avg_conversion"))
        .sort("position")
    )

    df_position_effect_chirality = (
        df_single_point_chirality.group_by("position")
        .agg(pl.col("r_enantiomeric_excess").mean().alias("avg_chirality"))
        .sort("position")
    )

    # Additional max summaries for structure coloring control.
    df_position_effect_conversion_max = (
        df_single_point.group_by("position")
        .agg(pl.col("mean").max().alias("max_conversion"))
        .sort("position")
    )

    df_position_effect_chirality_max = (
        df_single_point_chirality.group_by("position")
        .agg(pl.col("r_enantiomeric_excess").max().alias("max_chirality"))
        .sort("position")
    )

    all_positions = (
        pl.concat(
            [
                df_position_effect_conversion.select("position"),
                df_position_effect_conversion_max.select("position"),
                df_position_effect_chirality.select("position"),
                df_position_effect_chirality_max.select("position"),
            ]
        )
        .unique()
        .sort("position")
    )

    df_position_effects = (
        all_positions.join(
            df_position_effect_conversion, on="position", how="left"
        )
        .join(df_position_effect_conversion_max, on="position", how="left")
        .join(df_position_effect_chirality, on="position", how="left")
        .join(df_position_effect_chirality_max, on="position", how="left")
    )

    df_position_effects
    return (
        df_position_effect_chirality,
        df_position_effect_chirality_max,
        df_position_effect_conversion,
        df_position_effect_conversion_max,
    )


@app.cell(hide_code=True)
def structure_mapping_markdown(mo):
    mo.md(r"""
    ## Sequence-to-structure mapping

    Before coloring the structure, we validate that assay residue numbering aligns with PDB residue numbering.
    We infer the best residue offset by matching wild-type letters, then build residue-level effect maps
    indexed by PDB residue number.
    """)
    return


@app.cell(hide_code=True)
def pdb_sequence_validation_and_effect_maps(
    Path,
    df_position_effect_chirality,
    df_position_effect_chirality_max,
    df_position_effect_conversion,
    df_position_effect_conversion_max,
    df_single_point,
    json,
    mo,
    pl,
):
    AA3_TO_AA1 = {
        "ALA": "A",
        "ARG": "R",
        "ASN": "N",
        "ASP": "D",
        "CYS": "C",
        "GLN": "Q",
        "GLU": "E",
        "GLY": "G",
        "HIS": "H",
        "ILE": "I",
        "LEU": "L",
        "LYS": "K",
        "MET": "M",
        "MSE": "M",
        "PHE": "F",
        "PRO": "P",
        "SER": "S",
        "THR": "T",
        "TRP": "W",
        "TYR": "Y",
        "VAL": "V",
    }


    def parse_pdb_chain_residues(pdb_text: str, chain_id: str) -> dict[int, str]:
        residues: dict[int, str] = {}
        for line in pdb_text.splitlines():
            if len(line) < 27:
                continue
            record = line[0:6].strip()
            if record not in {"ATOM", "HETATM"}:
                continue
            if line[21:22] != chain_id:
                continue
            resname = line[17:20].strip()
            try:
                resseq = int(line[22:26])
            except ValueError:
                continue
            aa = AA3_TO_AA1.get(resname)
            if aa is None:
                continue
            residues[resseq] = aa
        return residues


    def build_effect_map(table, value_col: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for row in table.iter_rows(named=True):
            val = row[value_col]
            if val is None:
                continue
            pdb_res = int(row["position"]) + pdb_residue_offset
            out[str(pdb_res)] = float(val)
        return out


    pdb_path = Path("data/ired-novartis/7OG3.pdb")
    pdb_text = pdb_path.read_text()
    pdb_chain = "A"
    pdb_residues = parse_pdb_chain_residues(pdb_text, pdb_chain)

    wt_by_position = (
        df_single_point.group_by("position")
        .agg(pl.col("mutation").str.slice(0, 1).first().alias("wt_aa"))
        .sort("position")
    )

    positions = wt_by_position.get_column("position").to_list()
    wt_aas = wt_by_position.get_column("wt_aa").to_list()

    best_offset = 0
    best_score = -1
    for offset in range(-20, 21):
        score = 0
        for pos, wt in zip(positions, wt_aas):
            pdb_aa = pdb_residues.get(pos + offset)
            if pdb_aa == wt:
                score += 1
        if score > best_score:
            best_score = score
            best_offset = offset

    pdb_residue_offset = best_offset

    mapping_rows = []
    for pos, wt in zip(positions, wt_aas):
        pdb_resi = pos + pdb_residue_offset
        pdb_aa = pdb_residues.get(pdb_resi)
        mapping_rows.append(
            {
                "assay_position": pos,
                "pdb_residue": pdb_resi,
                "wt_aa": wt,
                "pdb_aa": pdb_aa,
                "match": pdb_aa == wt if pdb_aa is not None else False,
                "has_structure": pdb_aa is not None,
            }
        )

    df_pdb_mapping_validation = pl.DataFrame(mapping_rows)

    mapping_matched = df_pdb_mapping_validation.filter(pl.col("match")).height
    mapping_mismatch = df_pdb_mapping_validation.filter(
        pl.col("has_structure") & (~pl.col("match"))
    ).height
    mapping_unmapped = df_pdb_mapping_validation.filter(
        ~pl.col("has_structure")
    ).height

    # Mean maps (legacy + new names)
    effects_conversion_mean = build_effect_map(
        df_position_effect_conversion, "avg_conversion"
    )
    effects_chirality_mean = build_effect_map(
        df_position_effect_chirality, "avg_chirality"
    )

    # Max maps
    effects_conversion_max = build_effect_map(
        df_position_effect_conversion_max, "max_conversion"
    )
    effects_chirality_max = build_effect_map(
        df_position_effect_chirality_max, "max_chirality"
    )

    # Keep original names for compatibility
    effects_conversion_json = json.dumps(effects_conversion_mean)
    effects_chirality_json = json.dumps(effects_chirality_mean)

    # Explicit mean/max names for new controls
    effects_conversion_mean_json = json.dumps(effects_conversion_mean)
    effects_conversion_max_json = json.dumps(effects_conversion_max)
    effects_chirality_mean_json = json.dumps(effects_chirality_mean)
    effects_chirality_max_json = json.dumps(effects_chirality_max)

    mo.vstack(
        [
            mo.md(
                f"PDB mapping chain **{pdb_chain}**, residue offset **{pdb_residue_offset}** "
                f"(best agreement with assay wild-type letters): matched **{mapping_matched}**, "
                f"mismatch **{mapping_mismatch}**, unmapped **{mapping_unmapped}**."
            ),
            df_pdb_mapping_validation.filter(
                pl.col("has_structure") & (~pl.col("match"))
            ).head(12),
        ]
    )
    return (
        effects_chirality_json,
        effects_chirality_max_json,
        effects_chirality_mean_json,
        effects_conversion_json,
        effects_conversion_max_json,
        effects_conversion_mean_json,
        pdb_chain,
        pdb_residue_offset,
        pdb_text,
    )


@app.cell(hide_code=True)
def structure_python_projection_markdown(mo):
    mo.md(r"""
    ## Structure view (pure Python)

    The figure is **static SVG** (no JavaScript, no CDN, no extra pip packages beyond this notebook’s declared stack):
    Cα atoms are parsed from the PDB in Python, projected with **`math`**, and each consecutive backbone segment is stroked using the same residue-level effect maps as the tables above.
    Use the **dropdowns** and read the **legend**, then scroll to the **Cα backbone plot** rendered immediately **below the legend**.
    """)
    return



@app.cell(hide_code=True)
def structure_viewer_markdown(mo):
    mo.md(r"""
    ## Interactive structure coloring

    Use the controls in the next cell, read the legend, then inspect the **Cα backbone** plot rendered below the legend.

    - **Color mode:**
      - `conversion` maps activity-like signal
      - `chirality` maps enantiomeric-excess signal
    - **Mutational effect summary:**
      - `mean` highlights average behavior across substitutions
      - `max` highlights best-case opportunities at each position

    Colormaps:
    - conversion: blue -> white -> red
    - chirality: purple -> white -> orange

    Unmeasured residues remain neutral gray.
    """)
    return


@app.cell(hide_code=True)
def protein_structure_coloring_controls(mo):
    color_mode_dropdown = mo.ui.dropdown(
        options=["conversion", "chirality"],
        value="conversion",
        label="Color mode",
    )
    aggregation_mode_dropdown = mo.ui.dropdown(
        options=["mean", "max"],
        value="mean",
        label="Mutational effect summary",
    )
    mo.vstack([color_mode_dropdown, aggregation_mode_dropdown])
    return aggregation_mode_dropdown, color_mode_dropdown


@app.cell(hide_code=True)
def structure_viewer_color_legend(
    aggregation_mode_dropdown,
    color_mode_dropdown,
    effects_chirality_max_json,
    effects_chirality_mean_json,
    effects_conversion_max_json,
    effects_conversion_mean_json,
    json,
    mo,
):
    mode = color_mode_dropdown.value
    aggregation = aggregation_mode_dropdown.value

    if mode == "chirality":
        effect_map = (
            json.loads(effects_chirality_max_json)
            if aggregation == "max"
            else json.loads(effects_chirality_mean_json)
        )
        low_color = "purple"
        high_color = "orange"
        metric_base = "r_enantiomeric_excess"
    else:
        effect_map = (
            json.loads(effects_conversion_max_json)
            if aggregation == "max"
            else json.loads(effects_conversion_mean_json)
        )
        low_color = "blue"
        high_color = "red"
        metric_base = "conversion (mean column)"

    summary_word = "maximum" if aggregation == "max" else "average"
    metric = f"{summary_word} {metric_base}"

    vals = [float(v) for v in effect_map.values()]
    vmin = min(vals) if vals else 0.0
    vmax = max(vals) if vals else 0.0

    mo.md(
        f"""
    ### Color legend ({mode}, {aggregation})

    - **Low {metric}** -> **{low_color}** (min = `{vmin:.4f}`)
    - **Mid-range values** -> **white**
    - **High {metric}** -> **{high_color}** (max = `{vmax:.4f}`)
    - **Gray residues** -> no measurement available
    """
    )
    return


@app.cell(hide_code=True)
def protein_ca_backbone_svg_show(
    aggregation_mode_dropdown,
    color_mode_dropdown,
    effects_chirality_max_json,
    effects_chirality_mean_json,
    effects_conversion_max_json,
    effects_conversion_mean_json,
    json,
    math,
    mo,
    pdb_chain,
    pdb_text,
):
    def parse_ca_trace(text: str, chain: str) -> list[tuple[float, float, float, int]]:
        by_res: dict[int, tuple[float, float, float]] = {}
        for line in text.splitlines():
            if len(line) < 54:
                continue
            if line[0:6].strip() != "ATOM":
                continue
            if line[21:22] != chain:
                continue
            if line[12:16].strip() != "CA":
                continue
            try:
                resi = int(line[22:26])
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            by_res[resi] = (x, y, z)
        return [(by_res[r][0], by_res[r][1], by_res[r][2], r) for r in sorted(by_res)]

    def select_effect_map() -> dict[str, float]:
        mode = color_mode_dropdown.value
        agg = aggregation_mode_dropdown.value
        if mode == "chirality":
            raw = (
                effects_chirality_max_json
                if agg == "max"
                else effects_chirality_mean_json
            )
        else:
            raw = (
                effects_conversion_max_json
                if agg == "max"
                else effects_conversion_mean_json
            )
        try:
            m = json.loads(raw or "{}")
        except json.JSONDecodeError:
            return {}
        out: dict[str, float] = {}
        for k, v in m.items():
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv):
                out[str(k)] = fv
        return out

    def clamp01(x: float) -> float:
        return max(0.0, min(1.0, x))

    def lerp(a: float, b: float, t: float) -> float:
        return a + (b - a) * t

    def interp_rgb(
        stops: list[tuple[float, tuple[int, int, int]]], t_raw: float
    ) -> tuple[int, int, int]:
        t = clamp01(t_raw)
        left = stops[0]
        right = stops[-1]
        for i in range(1, len(stops)):
            if t <= stops[i][0]:
                left = stops[i - 1]
                right = stops[i]
                break
        denom = (right[0] - left[0]) or 1.0
        lt = clamp01((t - left[0]) / denom)
        r = int(round(lerp(float(left[1][0]), float(right[1][0]), lt)))
        g = int(round(lerp(float(left[1][1]), float(right[1][1]), lt)))
        b = int(round(lerp(float(left[1][2]), float(right[1][2]), lt)))
        return r, g, b

    conversion_stops = [
        (0.0, (49, 54, 149)),
        (0.35, (69, 117, 180)),
        (0.5, (247, 247, 247)),
        (0.7, (253, 174, 97)),
        (1.0, (165, 0, 38)),
    ]
    chirality_stops = [
        (0.0, (94, 60, 153)),
        (0.35, (178, 171, 210)),
        (0.5, (247, 247, 247)),
        (0.7, (253, 184, 99)),
        (1.0, (230, 97, 1)),
    ]

    def rgb_for_value(
        mode: str, value: float | None, lo: float, hi: float
    ) -> str:
        if value is None or not math.isfinite(value):
            return "#d2d2d2"
        span = hi - lo or 1.0
        t = clamp01((value - lo) / span)
        stops = chirality_stops if mode == "chirality" else conversion_stops
        r, g, b = interp_rgb(stops, t)
        return f"#{r:02x}{g:02x}{b:02x}"

    def project(x: float, y: float, z: float) -> tuple[float, float]:
        ry = 0.55
        rx = 0.45
        cy, sy = math.cos(ry), math.sin(ry)
        cx, sx = math.cos(rx), math.sin(rx)
        x1 = cy * x + sy * z
        z1 = -sy * x + cy * z
        u = cx * x1 - sx * z1
        v = sx * x1 + cx * z1
        return u, v

    trace = parse_ca_trace(pdb_text, pdb_chain)
    if len(trace) < 2:
        out = mo.md("_No Cα atoms found for that chain in the PDB._")
    else:
        effects = select_effect_map()
        effect_vals = list(effects.values())
        lo = min(effect_vals) if effect_vals else 0.0
        hi = max(effect_vals) if effect_vals else 1.0
        color_mode = color_mode_dropdown.value

        projected: list[tuple[float, float, int]] = []
        for x, y, z, resi in trace:
            u, v = project(x, y, z)
            projected.append((u, v, resi))
        us = [p[0] for p in projected]
        vs = [p[1] for p in projected]
        proj_umin, proj_umax = min(us), max(us)
        proj_vmin, proj_vmax = min(vs), max(vs)
        pad = 24.0
        w, h = 920.0, 560.0
        du = (proj_umax - proj_umin) or 1.0
        dv = (proj_vmax - proj_vmin) or 1.0
        scale = min((w - 2 * pad) / du, (h - 2 * pad) / dv)

        def sx(u: float) -> float:
            return pad + (u - proj_umin) * scale

        def sy(v: float) -> float:
            return pad + (proj_vmax - v) * scale

        parts: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {int(w)} {int(h)}">',
            f'<rect width="100%" height="100%" fill="#ffffff"/>',
        ]
        for seg_idx in range(len(projected) - 1):
            u1, v1, r1 = projected[seg_idx]
            u2, v2, r2 = projected[seg_idx + 1]
            if r2 != r1 + 1:
                continue
            k1 = str(r1)
            val1 = effects.get(k1)
            col = rgb_for_value(color_mode, val1, lo, hi)
            xa, ya = sx(u1), sy(v1)
            xb, yb = sx(u2), sy(v2)
            parts.append(
                f'<line x1="{xa:.2f}" y1="{ya:.2f}" x2="{xb:.2f}" y2="{yb:.2f}" '
                f'stroke="{col}" stroke-width="3" stroke-linecap="round"/>'
            )
        parts.append("</svg>")
        out = mo.Html("".join(parts))
    out


@app.cell(hide_code=True)
def structure_viewer_interpretation_note(mo):
    mo.md(r"""
    **Reading the map:** Hotter colors mark positions where the *average* mutational effect is higher in the selected assay. Cooler colors mark lower averages. Residues without measurements stay neutral gray.
    """)
    return


@app.cell(hide_code=True)
def viewer_validation_markdown(mo):
    mo.md(r"""
    ## Visualization consistency check

    We close by validating that the residue-level JSON maps match the aggregated Polars tables.
    This confirms the colors used in the Python/SVG backbone view are faithful to the underlying data.
    """)
    return


@app.cell(hide_code=True)
def structure_viewer_spot_check_verify(
    df_position_effect_chirality,
    df_position_effect_conversion,
    effects_chirality_json,
    effects_conversion_json,
    json,
    pdb_residue_offset,
    pl,
):
    spot_check_positions = [42, 111, 116]
    spot_rows = []
    conv_map = json.loads(effects_conversion_json)
    chiral_map = json.loads(effects_chirality_json)
    for check_resnum in spot_check_positions:
        key = str(check_resnum)
        assay_pos = check_resnum - pdb_residue_offset
        conv_tbl = df_position_effect_conversion.filter(
            pl.col("position") == assay_pos
        )
        ch_tbl = df_position_effect_chirality.filter(
            pl.col("position") == assay_pos
        )
        spot_rows.append(
            {
                "pdb_residue": check_resnum,
                "assay_position": assay_pos,
                "conversion_avg_table": conv_tbl.get_column(
                    "avg_conversion"
                ).first()
                if conv_tbl.height
                else None,
                "conversion_json": conv_map.get(key),
                "chirality_avg_table": ch_tbl.get_column("avg_chirality").first()
                if ch_tbl.height
                else None,
                "chirality_json": chiral_map.get(key),
            }
        )
    pl.DataFrame(spot_rows)
    return


@app.cell(hide_code=True)
def synthetic_omics_intro_markdown(mo):
    mo.md(r"""
    # Synthetic omics: toy BAM + simulated protein abundance

    The repo ships **tiny** synthetic assets under `data/synthetic-omics/` (regenerate with
    `uv run scripts/synthetic_omics/generate_demo_assets.py`). Use the **BAM** for alignment QC
    charts; **CRAM** is written only when `samtools` is available on the machine that ran the
    generator. The CSV mimics **log2 protein intensity** across stimulation conditions for quick
    immunology-style plots (not real MS quantification).
    """)
    return


@app.cell(hide_code=True)
def synthetic_omics_file_paths(Path):
    _root = Path("data/synthetic-omics")
    synthetic_bam_path = _root / "alignments" / "mini_demo.bam"
    synthetic_cram_path = _root / "alignments" / "mini_demo.cram"
    synthetic_protein_csv_path = _root / "tables" / "protein_abundance_simulated.csv"
    synthetic_reference_fasta_path = _root / "reference" / "mini_chr.fa"
    return (
        synthetic_bam_path,
        synthetic_cram_path,
        synthetic_protein_csv_path,
        synthetic_reference_fasta_path,
    )


@app.cell(hide_code=True)
def synthetic_cram_status_markdown(mo, synthetic_cram_path):
    _has_cram = synthetic_cram_path.is_file()
    mo.md(
        f"**CRAM on disk:** `{'yes' if _has_cram else 'no'}` (`{synthetic_cram_path.name}`). "
        "Open CRAM in IGV or `pysam` with the same FASTA used at alignment time (`mini_chr.fa`)."
    )
    return


@app.cell(hide_code=True)
def load_simulated_protein_abundance(pl, synthetic_protein_csv_path):
    df_simulated_protein_long = pl.read_csv(synthetic_protein_csv_path)
    df_simulated_protein_long
    return (df_simulated_protein_long,)


@app.cell(hide_code=True)
def build_simulated_protein_wide_matrix(df_simulated_protein_long, pl):
    _pivot = df_simulated_protein_long.pivot(
        values="abundance_log2",
        index="sample_id",
        on="gene",
    )
    _meta = df_simulated_protein_long.select(["sample_id", "condition"]).unique()
    df_simulated_protein_wide = _pivot.join(_meta, on="sample_id", how="left")
    df_simulated_protein_wide
    return (df_simulated_protein_wide,)


@app.cell(hide_code=True)
def scan_synthetic_bam_reads(pysam, pl, synthetic_bam_path):
    _rows = []
    with pysam.AlignmentFile(str(synthetic_bam_path), "rb") as af:
        for _aln in af:
            _rows.append(
                {
                    "qname": _aln.query_name,
                    "flag": _aln.flag,
                    "ref": _aln.reference_name or "*",
                    "pos": _aln.reference_start + 1 if _aln.reference_id >= 0 else None,
                    "mapq": _aln.mapping_quality,
                    "is_secondary": _aln.is_secondary,
                    "is_supplementary": _aln.is_supplementary,
                    "is_unmapped": _aln.is_unmapped,
                }
            )
    df_synthetic_bam_reads = pl.DataFrame(_rows)
    df_synthetic_bam_reads
    return (df_synthetic_bam_reads,)


@app.cell(hide_code=True)
def figure_simulated_protein_violin_facets(df_simulated_protein_long, go, make_subplots):
    _genes_panel = ["CD3E", "IFNG", "NFKB1", "PDCD1"]
    _sub_df = df_simulated_protein_long.filter(pl.col("gene").is_in(_genes_panel))
    fig_syn_violin = make_subplots(rows=2, cols=2, subplot_titles=_genes_panel)
    _grid_pos = [(1, 1), (1, 2), (2, 1), (2, 2)]
    for _gene_sym, (_gr, _gc) in zip(_genes_panel, _grid_pos):
        _gdf = _sub_df.filter(pl.col("gene") == _gene_sym)
        fig_syn_violin.add_trace(
            go.Violin(
                x=_gdf["condition"].to_list(),
                y=_gdf["abundance_log2"].to_list(),
                box_visible=True,
                meanline_visible=True,
                name=_gene_sym,
                showlegend=False,
            ),
            row=_gr,
            col=_gc,
        )
    fig_syn_violin.update_layout(
        title="Simulated protein intensity by condition (selected genes)",
        height=640,
        violingroupgap=0.05,
    )
    fig_syn_violin
    return


@app.cell(hide_code=True)
def figure_simulated_protein_heatmap_top_variance(df_simulated_protein_long, go, pl):
    _var_tbl = (
        df_simulated_protein_long.group_by("gene")
        .agg(pl.col("abundance_log2").var().alias("gv"))
        .sort("gv", descending=True)
        .head(18)
    )
    _top_genes_list = _var_tbl["gene"].to_list()
    _pivot_df = (
        df_simulated_protein_long.filter(pl.col("gene").is_in(_top_genes_list))
        .pivot(values="abundance_log2", index="sample_id", on="gene")
        .sort("sample_id")
    )
    _ordered = [g for g in _top_genes_list if g in _pivot_df.columns]
    _pivot_df = _pivot_df.select(["sample_id"] + _ordered)
    _z_data = _pivot_df.drop("sample_id").to_numpy().astype(float)
    _x_labels = _ordered
    _y_labels = _pivot_df["sample_id"].to_list()
    fig_syn_heatmap_tv = go.Figure(
        data=go.Heatmap(
            z=_z_data,
            x=_x_labels,
            y=_y_labels,
            colorscale="Viridis",
            colorbar=dict(title="log2 intensity"),
        )
    )
    fig_syn_heatmap_tv.update_layout(title="Top variable proteins × samples", height=520, xaxis_title="gene")
    fig_syn_heatmap_tv
    return


@app.cell(hide_code=True)
def figure_simulated_pca_by_condition(df_simulated_protein_wide, go, np, pl):
    _gene_mtx = df_simulated_protein_wide.drop("sample_id", "condition")
    _Xmat = _gene_mtx.to_numpy().astype(float)
    _Xmat = _Xmat - _Xmat.mean(axis=0, keepdims=True)
    _u_svd, _, _ = np.linalg.svd(_Xmat, full_matrices=False)
    _pcs = _u_svd[:, :2]
    _conds = df_simulated_protein_wide["condition"].to_list()
    _sids = df_simulated_protein_wide["sample_id"].to_list()
    fig_syn_pca = go.Figure(
        data=go.Scatter(
            x=_pcs[:, 0],
            y=_pcs[:, 1],
            mode="markers",
            marker=dict(size=11, opacity=0.85),
            text=[f"{s}<br>{c}" for s, c in zip(_sids, _conds)],
            hovertemplate="%{text}<extra></extra>",
        )
    )
    fig_syn_pca.update_layout(
        title="PCA on simulated protein matrix (rows = samples)",
        xaxis_title="PC1",
        yaxis_title="PC2",
        height=520,
    )
    fig_syn_pca
    return


@app.cell(hide_code=True)
def figure_simulated_volcano_ifng_vs_control(df_simulated_protein_long, go, pl):
    _tab_ctrl = (
        df_simulated_protein_long.filter(pl.col("condition") == "control")
        .group_by("gene")
        .agg(pl.col("abundance_log2").mean().alias("m0"))
    )
    _tab_ifn = (
        df_simulated_protein_long.filter(pl.col("condition") == "IFNg")
        .group_by("gene")
        .agg(pl.col("abundance_log2").mean().alias("m1"))
    )
    _df_volc = (
        _tab_ctrl.join(_tab_ifn, on="gene", how="inner")
        .with_columns((pl.col("m1") - pl.col("m0")).alias("log2fc"))
        .with_columns((0.35 + pl.col("log2fc").abs() * 1.15).alias("neglog10p"))
    )
    fig_syn_volcano = go.Figure(
        data=go.Scatter(
            x=_df_volc["log2fc"].to_list(),
            y=_df_volc["neglog10p"].to_list(),
            mode="markers",
            text=_df_volc["gene"].to_list(),
            marker=dict(size=9, opacity=0.7),
            hovertemplate="gene=%{text}<br>log2fc=%{x:.2f}<br>neglog10p=%{y:.2f}<extra></extra>",
        )
    )
    fig_syn_volcano.update_layout(
        title="Volcano-style view (IFNg vs control; y-axis is synthetic emphasis, not real p-values)",
        xaxis_title="log2 fold-change (mean IFNg − mean control)",
        yaxis_title="synthetic −log10 p",
        height=520,
    )
    fig_syn_volcano
    return


@app.cell(hide_code=True)
def figure_simulated_ma_ifng_vs_control(df_simulated_protein_long, go, pl):
    _t0 = (
        df_simulated_protein_long.filter(pl.col("condition") == "control")
        .group_by("gene")
        .agg(pl.col("abundance_log2").mean().alias("m0"))
    )
    _t1 = (
        df_simulated_protein_long.filter(pl.col("condition") == "IFNg")
        .group_by("gene")
        .agg(pl.col("abundance_log2").mean().alias("m1"))
    )
    _df_ma = _t0.join(_t1, on="gene", how="inner").with_columns(
        (0.5 * (pl.col("m0") + pl.col("m1"))).alias("A"),
        (pl.col("m1") - pl.col("m0")).alias("M"),
    )
    fig_syn_ma = go.Figure(
        data=go.Scatter(
            x=_df_ma["A"].to_list(),
            y=_df_ma["M"].to_list(),
            mode="markers",
            text=_df_ma["gene"].to_list(),
            marker=dict(size=8, opacity=0.65),
            hovertemplate="gene=%{text}<extra></extra>",
        )
    )
    fig_syn_ma.update_layout(title="MA-style (IFNg vs control)", xaxis_title="A = mean intensity", yaxis_title="M = difference", height=500)
    fig_syn_ma
    return


@app.cell(hide_code=True)
def figure_simulated_mean_abundance_by_condition(df_simulated_protein_long, go, pl):
    _df_agg_cond = (
        df_simulated_protein_long.group_by("condition")
        .agg(pl.col("abundance_log2").mean().alias("mu"))
        .sort("condition")
    )
    fig_syn_cond_bar = go.Figure(
        data=go.Bar(
            x=_df_agg_cond["condition"].to_list(),
            y=_df_agg_cond["mu"].to_list(),
            marker=dict(color=["#636EFA", "#EF553B", "#00CC96", "#AB63FA"]),
        )
    )
    fig_syn_cond_bar.update_layout(title="Global mean log2 intensity by condition", yaxis_title="mean log2", height=420)
    fig_syn_cond_bar
    return


@app.cell(hide_code=True)
def figure_simulated_sample_correlation_heatmap(df_simulated_protein_wide, go, np, pl):
    _sample_ids = df_simulated_protein_wide["sample_id"].to_list()
    _num_mat = df_simulated_protein_wide.drop("sample_id", "condition").to_numpy().astype(float)
    _corr_mat = np.corrcoef(_num_mat)
    fig_syn_corr = go.Figure(
        data=go.Heatmap(
            z=_corr_mat,
            x=_sample_ids,
            y=_sample_ids,
            colorscale="RdBu_r",
            zmid=0,
            colorbar=dict(title="Pearson r"),
        )
    )
    fig_syn_corr.update_layout(title="Sample–sample correlation (based on simulated protein vector)", height=640)
    fig_syn_corr
    return


@app.cell(hide_code=True)
def figure_simulated_line_genes_across_samples(df_simulated_protein_long, go, pl):
    _genes_line = ["STAT1", "IL6", "FOXP3", "CD8A", "GZMB"]
    _sub_ln = (
        df_simulated_protein_long.filter(pl.col("gene").is_in(_genes_line))
        .sort(["gene", "sample_id"])
    )
    fig_syn_lines = go.Figure()
    for _gx in _genes_line:
        _sdf = _sub_ln.filter(pl.col("gene") == _gx)
        fig_syn_lines.add_trace(
            go.Scatter(
                x=_sdf["sample_id"].to_list(),
                y=_sdf["abundance_log2"].to_list(),
                mode="lines+markers",
                name=_gx,
            )
        )
    fig_syn_lines.update_layout(
        title="Line profiles across samples (selected genes)",
        xaxis_title="sample",
        yaxis_title="log2 intensity",
        height=560,
        xaxis=dict(tickangle=45),
    )
    fig_syn_lines
    return


@app.cell(hide_code=True)
def figure_simulated_box_ifng_markers(df_simulated_protein_long, go, pl):
    _genes_box = ["IFNG", "STAT1", "CXCL9"]
    _sub_bx = df_simulated_protein_long.filter(pl.col("gene").is_in(_genes_box))
    fig_syn_box = go.Figure()
    for _bx_g in _genes_box:
        _bx_df = _sub_bx.filter(pl.col("gene") == _bx_g)
        fig_syn_box.add_trace(
            go.Box(
                y=_bx_df["abundance_log2"].to_list(),
                x=_bx_df["condition"].to_list(),
                name=_bx_g,
                boxmean="sd",
            )
        )
    fig_syn_box.update_layout(
        title="IFNg program markers by condition",
        boxmode="group",
        height=480,
        yaxis_title="log2 intensity",
    )
    fig_syn_box
    return


@app.cell(hide_code=True)
def figure_simulated_gene_mean_vs_variance(df_simulated_protein_long, go, pl):
    _gene_stats = df_simulated_protein_long.group_by("gene").agg(
        pl.col("abundance_log2").mean().alias("mu"),
        pl.col("abundance_log2").std().alias("sigma"),
    )
    fig_syn_mu_sigma = go.Figure(
        data=go.Scatter(
            x=_gene_stats["mu"].to_list(),
            y=_gene_stats["sigma"].to_list(),
            mode="markers",
            text=_gene_stats["gene"].to_list(),
            marker=dict(size=10, opacity=0.65, color=_gene_stats["sigma"].to_list(), colorscale="Turbo", showscale=True),
            hovertemplate="gene=%{text}<br>mean=%{x:.2f}<br>std=%{y:.2f}<extra></extra>",
        )
    )
    fig_syn_mu_sigma.update_layout(title="Gene-wise mean vs dispersion", xaxis_title="mean log2", yaxis_title="std dev", height=500)
    fig_syn_mu_sigma
    return


@app.cell(hide_code=True)
def figure_synthetic_bam_reads_per_reference(df_synthetic_bam_reads, go, pl):
    _ref_counts = (
        df_synthetic_bam_reads.filter(~pl.col("is_unmapped"))
        .group_by("ref")
        .agg(pl.len().alias("reads"))
        .sort("ref")
    )
    fig_syn_bam_ref = go.Figure(
        data=go.Bar(x=_ref_counts["ref"].to_list(), y=_ref_counts["reads"].to_list(), marker=dict(color="#2a9d8f"))
    )
    fig_syn_bam_ref.update_layout(title="Toy BAM: aligned records per reference sequence", yaxis_title="count", height=400)
    fig_syn_bam_ref
    return


@app.cell(hide_code=True)
def figure_synthetic_bam_mapq_distribution(df_synthetic_bam_reads, go, pl):
    _mq_list = df_synthetic_bam_reads.filter(~pl.col("is_secondary"))["mapq"].to_list()
    fig_syn_mapq = go.Figure(data=go.Histogram(x=_mq_list, nbinsx=20, marker=dict(color="#e76f51")))
    fig_syn_mapq.update_layout(title="MAPQ distribution (excluding secondary)", xaxis_title="MAPQ", yaxis_title="reads", height=400)
    fig_syn_mapq
    return


@app.cell(hide_code=True)
def figure_synthetic_bam_alignment_start_histogram(df_synthetic_bam_reads, go, pl):
    _pos_list = df_synthetic_bam_reads.filter(pl.col("pos").is_not_null())["pos"].to_list()
    fig_syn_start_hist = go.Figure(data=go.Histogram(x=_pos_list, nbinsx=30, marker=dict(color="#264653")))
    fig_syn_start_hist.update_layout(title="1-based alignment start positions (toy library)", xaxis_title="position", height=400)
    fig_syn_start_hist
    return


@app.cell(hide_code=True)
def figure_synthetic_bam_flag_composition(df_synthetic_bam_reads, go, pl):
    _n_pri = df_synthetic_bam_reads.filter(~pl.col("is_secondary")).height
    _n_sec = df_synthetic_bam_reads.filter(pl.col("is_secondary")).height
    fig_syn_pie = go.Figure(
        data=go.Pie(
            labels=["primary", "secondary"],
            values=[_n_pri, _n_sec],
            hole=0.35,
        )
    )
    fig_syn_pie.update_layout(title="Primary vs secondary alignments (toy BAM)", height=420)
    fig_syn_pie
    return


@app.cell(hide_code=True)
def figure_synthetic_bam_multi_panel_dashboard(df_synthetic_bam_reads, df_simulated_protein_long, go, make_subplots, pl):
    _rpr = (
        df_synthetic_bam_reads.filter(~pl.col("is_unmapped"))
        .group_by("ref")
        .agg(pl.len().alias("n"))
    )
    _mq_series = df_synthetic_bam_reads.filter(~pl.col("is_secondary"))["mapq"]
    _cmean = (
        df_simulated_protein_long.group_by("condition")
        .agg(pl.col("abundance_log2").mean().alias("mu"))
        .sort("condition")
    )
    fig_syn_dash = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=("Reads per contig", "MAPQ histogram", "Mean protein by condition", "Reads: reverse strand fraction"),
        specs=[[{"type": "bar"}, {"type": "histogram"}], [{"type": "bar"}, {"type": "bar"}]],
    )
    fig_syn_dash.add_trace(
        go.Bar(x=_rpr["ref"].to_list(), y=_rpr["n"].to_list(), showlegend=False),
        row=1,
        col=1,
    )
    fig_syn_dash.add_trace(go.Histogram(x=_mq_series.to_list(), nbinsx=16, showlegend=False), row=1, col=2)
    fig_syn_dash.add_trace(
        go.Bar(
            x=_cmean["condition"].to_list(),
            y=_cmean["mu"].to_list(),
            showlegend=False,
            marker=dict(color="#7209b7"),
        ),
        row=2,
        col=1,
    )
    _n_rev = df_synthetic_bam_reads.filter((pl.col("flag") & 16) != 0).height
    _n_fwd = df_synthetic_bam_reads.filter((pl.col("flag") & 16) == 0).height
    fig_syn_dash.add_trace(
        go.Bar(x=["forward", "reverse"], y=[_n_fwd, _n_rev], showlegend=False, marker=dict(color=["#118ab2", "#06d6a0"])),
        row=2,
        col=2,
    )
    fig_syn_dash.update_layout(title_text="Combined QC dashboard (synthetic BAM + protein table)", height=720, showlegend=False)
    fig_syn_dash
    return


@app.cell(hide_code=True)
def figure_simulated_stacked_area_top_genes(df_simulated_protein_long, go, pl):
    _top_sa = (
        df_simulated_protein_long.group_by("gene")
        .agg(pl.col("abundance_log2").var().alias("gv"))
        .sort("gv", descending=True)
        .head(8)["gene"]
        .to_list()
    )
    _sub_st = df_simulated_protein_long.filter(pl.col("gene").is_in(_top_sa)).sort(["sample_id", "gene"])
    _wide_st = _sub_st.pivot(values="abundance_log2", index="sample_id", on="gene").sort("sample_id")
    _xs_st = _wide_st["sample_id"].to_list()
    fig_syn_stack = go.Figure()
    for _gc in [c for c in _wide_st.columns if c != "sample_id"]:
        _yc = _wide_st[_gc].to_list()
        fig_syn_stack.add_trace(go.Scatter(x=_xs_st, y=_yc, stackgroup="one", name=_gc, mode="lines"))
    fig_syn_stack.update_layout(title="Stacked area (top variable genes, per-sample mean intensity)", height=520, xaxis=dict(tickangle=50))
    fig_syn_stack
    return


@app.cell(hide_code=True)
def figure_simulated_ecdf_by_condition(df_simulated_protein_long, go, pl):
    fig_syn_ecdf = go.Figure()
    for _cond_lab in (
        df_simulated_protein_long["condition"].unique().sort().to_list()
    ):
        _ecdf_x = (
            df_simulated_protein_long.filter(pl.col("condition") == _cond_lab)
            .sort("abundance_log2")["abundance_log2"]
            .to_list()
        )
        _n_ecdf = len(_ecdf_x)
        _ecdf_y = [(i + 1) / _n_ecdf for i in range(_n_ecdf)] if _n_ecdf else []
        fig_syn_ecdf.add_trace(go.Scatter(x=_ecdf_x, y=_ecdf_y, mode="lines", name=_cond_lab))
    fig_syn_ecdf.update_layout(title="ECDF of all protein intensities by condition", xaxis_title="log2", yaxis_title="F(x)", height=480)
    fig_syn_ecdf
    return


if __name__ == "__main__":
    app.run()
