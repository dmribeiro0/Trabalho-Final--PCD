#!/usr/bin/env python3
"""
plot_results.py — Gera tabelas e gráficos comparativos a partir dos CSVs de benchmark.

Compara os modos (pipeline com os 5 filtros aplicados em sequência):
  - seq     (Sequencial / Normal)
  - omp     (OpenMP)
  - pthread (Pthreads)
  - mpi     (MPI)

Suporta um único CSV ou múltiplos CSVs (ex.: P = 2 e P = 4), gerando:
  - Relatórios e gráficos individuais por P (results/reports/p2, p4 e results/plots/p2, p4)
  - Relatório e gráficos comparativos de escalabilidade P=2 vs P=4 (comparativo/)

Uso:
  python3 scripts/plot_results.py \
      --csv results/csv/benchmark_90_cycles_p2.csv results/csv/benchmark_90_cycles_p4.csv \
      --plots-dir results/plots \
      --reports-dir results/reports
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODE_ORDER = ["seq", "omp", "pthread", "mpi"]
PARALLEL_MODES = ["omp", "pthread", "mpi"]
MODE_LABELS = {
    "seq": "Sequencial",
    "omp": "OpenMP",
    "pthread": "Pthreads",
    "mpi": "MPI",
}
MODE_COLORS = {
    "seq": "#4C566A",
    "omp": "#2E86AB",
    "pthread": "#F18F01",
    "mpi": "#C73E1D",
}
MODE_MARKERS = {
    "seq": "s",
    "omp": "o",
    "pthread": "^",
    "mpi": "D",
}
SIZE_BUCKETS = [
    "Pequena (<0.3 MP)",
    "Média (0.3-1.0 MP)",
    "Grande (1.0-3.0 MP)",
    "Muito Grande (>3.0 MP)",
]


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
    })


def classify_size(megapixels: float) -> str:
    if megapixels < 0.3:
        return SIZE_BUCKETS[0]
    if megapixels < 1.0:
        return SIZE_BUCKETS[1]
    if megapixels < 3.0:
        return SIZE_BUCKETS[2]
    return SIZE_BUCKETS[3]


def df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for v in row:
            if pd.isna(v):
                vals.append("N/A")
            elif isinstance(v, (float, np.floating)):
                vals.append(f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def df_to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = list(df.columns)
    align = "l" + "r" * (len(cols) - 1)
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{align}}}",
        "\\hline",
        " & ".join(str(c).replace("_", "\\_").replace("%", "\\%") for c in cols) + " \\\\",
        "\\hline",
    ]
    for _, row in df.iterrows():
        vals = []
        for v in row:
            if pd.isna(v):
                vals.append("N/A")
            elif isinstance(v, (float, np.floating)):
                vals.append(f"{v:.4f}")
            else:
                vals.append(str(v).replace("_", "\\_").replace("%", "\\%"))
        lines.append(" & ".join(vals) + " \\\\")
    lines += [
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
    ]
    return "\n".join(lines)


def save_table(df: pd.DataFrame, reports_dir: Path, stem: str, caption: str) -> str:
    df.to_csv(reports_dir / f"{stem}.csv", index=False)
    md = df_to_markdown(df)
    (reports_dir / f"{stem}.md").write_text(md + "\n", encoding="utf-8")
    tex = df_to_latex(df, caption=caption, label=f"tab:{stem}")
    (reports_dir / f"{stem}.tex").write_text(tex + "\n", encoding="utf-8")
    return md


def load_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        sys.exit(f"Erro: arquivo CSV não encontrado: {csv_path}")

    df = pd.read_csv(csv_path, na_values=["NA", "N/A", ""])
    required = {
        "mode", "image", "image_w", "image_h", "kernel",
        "run_index", "threads_p", "time_s", "mflops", "speedup", "efficiency",
    }
    missing = required - set(df.columns)
    if missing:
        sys.exit(f"Erro: colunas obrigatórias ausentes no CSV {csv_path}: {sorted(missing)}")

    df = df[df["mode"].isin(MODE_ORDER)].copy()
    if df.empty:
        sys.exit(f"Erro: nenhuma linha válida para seq/omp/pthread/mpi em {csv_path}.")

    df["megapixels"] = (df["image_w"] * df["image_h"]) / 1e6
    df["size_bucket"] = df["megapixels"].apply(classify_size)
    df["image_name"] = df["image"].apply(lambda p: os.path.basename(str(p)))
    df["efficiency_pct"] = df["efficiency"] * 100.0
    return df


def infer_config_p(df: pd.DataFrame) -> int:
    par = df[df["mode"] != "seq"]
    if not par.empty:
        return int(round(par["threads_p"].median()))
    return 1


def build_tables(df: pd.DataFrame, reports_dir: Path, title_suffix: str = "") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    present_modes = [m for m in MODE_ORDER if m in df["mode"].unique()]

    cycle_totals = (
        df.groupby(["run_index", "mode"], as_index=False)["time_s"]
        .sum()
        .rename(columns={"time_s": "cycle_time_s"})
    )
    seq_cycle_mean = cycle_totals.loc[cycle_totals["mode"] == "seq", "cycle_time_s"].mean()

    # Tabela 1: Resumo geral por modo
    rows_general = []
    for m in present_modes:
        sub = df[df["mode"] == m]
        cyc = cycle_totals[cycle_totals["mode"] == m]["cycle_time_s"]
        p_val = int(round(sub["threads_p"].median()))
        t_mean = sub["time_s"].mean()
        t_std = sub["time_s"].std(ddof=1) if len(sub) > 1 else 0.0
        cyc_mean = cyc.mean()
        cyc_std = cyc.std(ddof=1) if len(cyc) > 1 else 0.0
        speedup_ratio = (seq_cycle_mean / cyc_mean) if (pd.notna(seq_cycle_mean) and cyc_mean > 0) else np.nan
        eff_ratio_pct = (speedup_ratio / p_val * 100.0) if (pd.notna(speedup_ratio) and p_val > 0) else np.nan

        rows_general.append({
            "Modo": MODE_LABELS[m],
            "P": p_val,
            "Ciclos": int(sub["run_index"].nunique()),
            "Amostras": int(len(sub)),
            "Tempo Medio/Img (s)": t_mean,
            "DP/Img (s)": t_std,
            "Mediana/Img (s)": sub["time_s"].median(),
            "Tempo Medio/Ciclo (s)": cyc_mean,
            "DP/Ciclo (s)": cyc_std,
            "Speedup Medio": sub["speedup"].mean(),
            "Speedup Global (T_seq/T_p)": speedup_ratio,
            "Eficiencia Media (%)": sub["efficiency_pct"].mean(),
            "Eficiencia Global (%)": eff_ratio_pct,
            "MFLOPS Medio": sub["mflops"].mean(),
            "Energia Media (J)": sub["energy_joules"].mean() if "energy_joules" in sub else np.nan,
            "MFLOPS/W Medio": sub["mflops_per_watt"].mean() if "mflops_per_watt" in sub else np.nan,
        })
    tbl_general = pd.DataFrame(rows_general)

    # Tabela 2: Por faixa de tamanho da imagem x Modo
    rows_size = []
    for bucket in SIZE_BUCKETS:
        b_df = df[df["size_bucket"] == bucket]
        if b_df.empty:
            continue
        n_imgs = int(b_df["image_name"].nunique())
        seq_b_mean = b_df.loc[b_df["mode"] == "seq", "time_s"].mean()
        for m in present_modes:
            sub = b_df[b_df["mode"] == m]
            if sub.empty:
                continue
            p_val = int(round(sub["threads_p"].median()))
            t_mean = sub["time_s"].mean()
            sp_glob = (seq_b_mean / t_mean) if (pd.notna(seq_b_mean) and t_mean > 0) else np.nan
            eff_glob = (sp_glob / p_val * 100.0) if (pd.notna(sp_glob) and p_val > 0) else np.nan
            rows_size.append({
                "Faixa de Resolucao": bucket,
                "Imagens": n_imgs,
                "Modo": MODE_LABELS[m],
                "P": p_val,
                "Tempo Medio (s)": t_mean,
                "Desvio Padrao (s)": sub["time_s"].std(ddof=1) if len(sub) > 1 else 0.0,
                "Speedup Medio": sub["speedup"].mean(),
                "Speedup Global": sp_glob,
                "Eficiencia Global (%)": eff_glob,
                "MFLOPS Medio": sub["mflops"].mean(),
            })
    tbl_size = pd.DataFrame(rows_size)

    # Tabela 3: Top 10 maiores imagens
    top_imgs = (
        df[["image_name", "image_w", "image_h", "megapixels"]]
        .drop_duplicates("image_name")
        .sort_values("megapixels", ascending=False)
        .head(10)
    )
    rows_top = []
    for _, irow in top_imgs.iterrows():
        iname = irow["image_name"]
        sub_img = df[df["image_name"] == iname]
        seq_t = sub_img[sub_img["mode"] == "seq"]["time_s"].mean()
        entry = {
            "Imagem": iname,
            "Resolucao": f"{int(irow['image_w'])}x{int(irow['image_h'])}",
            "MP": float(irow["megapixels"]),
            "Seq (s)": seq_t,
        }
        for m in PARALLEL_MODES:
            mt = sub_img[sub_img["mode"] == m]["time_s"].mean()
            entry[f"{MODE_LABELS[m]} (s)"] = mt
            entry[f"Spd {MODE_LABELS[m]}"] = (seq_t / mt) if (pd.notna(seq_t) and pd.notna(mt) and mt > 0) else np.nan
        rows_top.append(entry)
    tbl_top = pd.DataFrame(rows_top)

    md_gen = save_table(tbl_general, reports_dir, "tabela_geral_modos",
                        f"Resumo comparativo geral — pipeline 5 filtros {title_suffix}".strip())
    md_siz = save_table(tbl_size, reports_dir, "tabela_por_tamanho_imagem",
                        f"Desempenho por faixa de resolução da imagem {title_suffix}".strip())
    md_top = save_table(tbl_top, reports_dir, "tabela_top_imagens",
                        f"Desempenho nas 10 maiores imagens do conjunto {title_suffix}".strip())

    report_md = [
        f"# Relatório Comparativo — Pipeline de 5 Filtros Convolucionais {title_suffix}".strip(),
        "",
        f"- **Ciclos executados**: {int(df['run_index'].nunique())}",
        f"- **Imagens avaliadas**: {int(df['image_name'].nunique())}",
        "- **Pipeline por imagem**: Laplaciano -> Sobel H -> Sobel V -> Sharpen -> Box Blur (5 filtros encadeados em sequência)",
        f"- **Total de medições no CSV**: {len(df)}",
        "",
        "## 1. Resumo Geral por Modo",
        "",
        md_gen,
        "",
        "## 2. Desempenho por Faixa de Resolução da Imagem",
        "",
        md_siz,
        "",
        "## 3. Desempenho nas Maiores Imagens",
        "",
        md_top,
        "",
    ]
    (reports_dir / "resumo_comparativo.md").write_text("\n".join(report_md), encoding="utf-8")

    print(f"\n=== RESUMO GERAL POR MODO {title_suffix} ===".strip())
    print(md_gen)

    return tbl_general, tbl_size, tbl_top, cycle_totals


def plot_general_time(cycle_totals: pd.DataFrame, df: pd.DataFrame, plots_dir: Path, title_suffix: str = "") -> None:
    present_modes = [m for m in MODE_ORDER if m in df["mode"].unique()]
    labels = [MODE_LABELS[m] for m in present_modes]
    colors = [MODE_COLORS[m] for m in present_modes]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    cyc_means = [cycle_totals[cycle_totals["mode"] == m]["cycle_time_s"].mean() for m in present_modes]
    cyc_stds = [cycle_totals[cycle_totals["mode"] == m]["cycle_time_s"].std(ddof=1) for m in present_modes]
    cyc_stds = [0.0 if pd.isna(s) else s for s in cyc_stds]

    bars0 = axes[0].bar(labels, cyc_means, yerr=cyc_stds, capsize=5, color=colors, edgecolor="black", linewidth=0.6)
    axes[0].set_title("Tempo Médio por Ciclo Completo\n(Todas as Imagens × Pipeline 5 Filtros)")
    axes[0].set_ylabel("Tempo por ciclo (s)")
    for b, val in zip(bars0, cyc_means):
        axes[0].text(b.get_x() + b.get_width() / 2, val + max(cyc_means) * 0.02,
                     f"{val:.3f}s", ha="center", va="bottom", fontsize=9, fontweight="bold")

    exec_means = [df[df["mode"] == m]["time_s"].mean() * 1000.0 for m in present_modes]
    exec_medians = [df[df["mode"] == m]["time_s"].median() * 1000.0 for m in present_modes]

    x = np.arange(len(present_modes))
    width = 0.36
    b1 = axes[1].bar(x - width / 2, exec_means, width, label="Média", color=colors, edgecolor="black", linewidth=0.6)
    b2 = axes[1].bar(x + width / 2, exec_medians, width, label="Mediana", color=colors, alpha=0.55, edgecolor="black", linewidth=0.6, hatch="//")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_title("Tempo por Imagem (Pipeline 5 Filtros)\n(Média vs Mediana)")
    axes[1].set_ylabel("Tempo (ms)")
    axes[1].legend()
    for b, val in zip(b1, exec_means):
        axes[1].text(b.get_x() + b.get_width() / 2, val + max(exec_means) * 0.02,
                     f"{val:.1f}", ha="center", va="bottom", fontsize=8)
    for b, val in zip(b2, exec_medians):
        axes[1].text(b.get_x() + b.get_width() / 2, val + max(exec_means) * 0.02,
                     f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle(f"Comparação de Tempo de Execução {title_suffix}".strip(), fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(plots_dir / "01_tempo_medio_por_modo.png")
    plt.close(fig)


def plot_speedup_and_efficiency(df: pd.DataFrame, cycle_totals: pd.DataFrame, plots_dir: Path, title_suffix: str = "") -> None:
    present_modes = [m for m in MODE_ORDER if m in df["mode"].unique()]
    parallel_modes = [m for m in present_modes if m != "seq"]
    p_ref = int(round(df.loc[df["mode"] != "seq", "threads_p"].median())) if parallel_modes else 4

    seq_cyc = cycle_totals[cycle_totals["mode"] == "seq"]["cycle_time_s"].mean()
    labels = [MODE_LABELS[m] for m in present_modes]
    colors = [MODE_COLORS[m] for m in present_modes]

    sp_global = []
    sp_mean = []
    eff_global = []
    for m in present_modes:
        m_cyc = cycle_totals[cycle_totals["mode"] == m]["cycle_time_s"].mean()
        p_val = int(round(df[df["mode"] == m]["threads_p"].median()))
        sg = (seq_cyc / m_cyc) if (pd.notna(seq_cyc) and m_cyc > 0) else 0.0
        sp_global.append(sg)
        sp_mean.append(float(df[df["mode"] == m]["speedup"].mean()))
        eff_global.append((sg / p_val) * 100.0 if p_val > 0 else 0.0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    x = np.arange(len(present_modes))
    width = 0.36
    b1 = axes[0].bar(x - width / 2, sp_global, width, label="Speedup Global (ΣT_seq / ΣT_p)",
                     color=colors, edgecolor="black", linewidth=0.6)
    b2 = axes[0].bar(x + width / 2, sp_mean, width, label="Speedup Médio por Imagem",
                     color=colors, alpha=0.55, edgecolor="black", linewidth=0.6, hatch="//")
    axes[0].axhline(p_ref, color="#333333", linestyle=":", linewidth=1.3, label=f"Speedup Ideal ({p_ref}x)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Speedup (x)")
    axes[0].set_title("Speedup por Modo")
    axes[0].legend(fontsize=8.5)
    for b, val in zip(b1, sp_global):
        axes[0].text(b.get_x() + b.get_width() / 2, val + 0.05, f"{val:.2f}x", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for b, val in zip(b2, sp_mean):
        axes[0].text(b.get_x() + b.get_width() / 2, val + 0.05, f"{val:.2f}x", ha="center", va="bottom", fontsize=8)

    bars_e = axes[1].bar(labels, eff_global, color=colors, edgecolor="black", linewidth=0.6)
    axes[1].axhline(100.0, color="#333333", linestyle=":", linewidth=1.3, label="Eficiência Ideal (100%)")
    axes[1].set_ylabel("Eficiência Paralela (%)")
    axes[1].set_ylim(0, max(115.0, max(eff_global) * 1.15))
    axes[1].set_title("Eficiência Paralela Global (Speedup / P)")
    axes[1].legend(fontsize=8.5)
    for b, val in zip(bars_e, eff_global):
        axes[1].text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.1f}%",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.suptitle(f"Speedup e Eficiência Paralela {title_suffix}".strip(), fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(plots_dir / "02_speedup_eficiencia.png")
    plt.close(fig)


def plot_mflops(df: pd.DataFrame, plots_dir: Path, title_suffix: str = "") -> None:
    present_modes = [m for m in MODE_ORDER if m in df["mode"].unique()]
    labels = [MODE_LABELS[m] for m in present_modes]
    colors = [MODE_COLORS[m] for m in present_modes]

    means = [df[df["mode"] == m]["mflops"].mean() for m in present_modes]
    stds = [df[df["mode"] == m]["mflops"].std(ddof=1) for m in present_modes]
    stds = [0.0 if pd.isna(s) else s for s in stds]

    fig, ax = plt.subplots(figsize=(9.5, 5))
    bars = ax.bar(labels, means, yerr=stds, capsize=5, color=colors, edgecolor="black", linewidth=0.6)
    for b, val in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, val + max(means) * 0.02, f"{val:.1f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Throughput (MFLOPS)")
    ax.set_title(f"Desempenho Computacional Médio (MFLOPS) {title_suffix}".strip())
    plt.tight_layout()
    fig.savefig(plots_dir / "03_mflops_throughput.png")
    plt.close(fig)


def plot_cycle_boxplot(cycle_totals: pd.DataFrame, plots_dir: Path, title_suffix: str = "") -> None:
    present_modes = [m for m in MODE_ORDER if m in cycle_totals["mode"].unique()]
    data = [cycle_totals[cycle_totals["mode"] == m]["cycle_time_s"].values for m in present_modes]
    labels = [MODE_LABELS[m] for m in present_modes]

    fig, ax = plt.subplots(figsize=(9, 5))
    bp = ax.boxplot(data, patch_artist=True, showmeans=True,
                    meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black"})
    ax.set_xticklabels(labels)
    for patch, m in zip(bp["boxes"], present_modes):
        patch.set_facecolor(MODE_COLORS[m])
        patch.set_alpha(0.75)

    n_cycles = int(cycle_totals["run_index"].nunique())
    ax.set_ylabel("Tempo total por ciclo (s)")
    ax.set_title(f"Distribuição do Tempo Total por Ciclo ({n_cycles} ciclos) {title_suffix}".strip())
    plt.tight_layout()
    fig.savefig(plots_dir / "04_boxplot_distribuicao_tempos.png")
    plt.close(fig)


def plot_cycle_evolution(cycle_totals: pd.DataFrame, plots_dir: Path, title_suffix: str = "") -> None:
    present_modes = [m for m in MODE_ORDER if m in cycle_totals["mode"].unique()]
    n_cycles = int(cycle_totals["run_index"].nunique())

    fig, ax = plt.subplots(figsize=(12, 5))
    for m in present_modes:
        sub = cycle_totals[cycle_totals["mode"] == m].sort_values("run_index")
        ax.plot(sub["run_index"], sub["cycle_time_s"], marker="o", markersize=3,
                linewidth=1.6, label=MODE_LABELS[m], color=MODE_COLORS[m])

    ax.set_xlabel("Ciclo de Execução (1..N)")
    ax.set_ylabel("Tempo total do ciclo (s)")
    ax.set_title(f"Evolução do Tempo ao Longo dos {n_cycles} Ciclos {title_suffix}".strip())
    ax.legend(title="Modo")
    plt.tight_layout()
    fig.savefig(plots_dir / "05_evolucao_90_ciclos.png")
    plt.close(fig)


def plot_image_size_scaling(df: pd.DataFrame, plots_dir: Path, title_suffix: str = "") -> None:
    present_modes = [m for m in MODE_ORDER if m in df["mode"].unique()]
    present_buckets = [b for b in SIZE_BUCKETS if b in df["size_bucket"].unique()]
    if not present_buckets:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    x = np.arange(len(present_buckets))
    width = 0.8 / max(len(present_modes), 1)

    for idx, m in enumerate(present_modes):
        means = [df[(df["mode"] == m) & (df["size_bucket"] == b)]["time_s"].mean() * 1000.0 for b in present_buckets]
        offset = (idx - (len(present_modes) - 1) / 2.0) * width
        axes[0].bar(x + offset, means, width, label=MODE_LABELS[m],
                    color=MODE_COLORS[m], edgecolor="black", linewidth=0.5)

    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(present_buckets, rotation=12, ha="right")
    axes[0].set_ylabel("Tempo médio por imagem (ms, escala log)")
    axes[0].set_title("Tempo de Execução por Porte da Imagem")
    axes[0].legend(fontsize=8.5)

    for idx, m in enumerate(present_modes):
        speedups = []
        for b in present_buckets:
            seq_b = df[(df["mode"] == "seq") & (df["size_bucket"] == b)]["time_s"].mean()
            m_b = df[(df["mode"] == m) & (df["size_bucket"] == b)]["time_s"].mean()
            speedups.append((seq_b / m_b) if (pd.notna(seq_b) and pd.notna(m_b) and m_b > 0) else 0.0)
        offset = (idx - (len(present_modes) - 1) / 2.0) * width
        bars = axes[1].bar(x + offset, speedups, width, label=MODE_LABELS[m],
                           color=MODE_COLORS[m], edgecolor="black", linewidth=0.5)
        for b_bar, val in zip(bars, speedups):
            axes[1].text(b_bar.get_x() + b_bar.get_width() / 2, val + 0.04, f"{val:.2f}x",
                         ha="center", va="bottom", fontsize=7.5)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(present_buckets, rotation=12, ha="right")
    axes[1].set_ylabel("Speedup Global (T_seq / T_p)")
    axes[1].set_title("Speedup por Porte da Imagem")
    axes[1].legend(fontsize=8.5)

    fig.suptitle(f"Escalabilidade em Função do Tamanho da Imagem {title_suffix}".strip(), fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(plots_dir / "06_escalabilidade_tamanho_imagem.png")
    plt.close(fig)


def plot_top_images(df: pd.DataFrame, plots_dir: Path, title_suffix: str = "") -> None:
    present_modes = [m for m in MODE_ORDER if m in df["mode"].unique()]
    top_names = (
        df[["image_name", "megapixels"]]
        .drop_duplicates("image_name")
        .sort_values("megapixels", ascending=False)
        .head(10)["image_name"]
        .tolist()
    )
    if not top_names:
        return

    x = np.arange(len(top_names))
    width = 0.8 / max(len(present_modes), 1)
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    for idx, m in enumerate(present_modes):
        means = [df[(df["mode"] == m) & (df["image_name"] == name)]["time_s"].mean() for name in top_names]
        offset = (idx - (len(present_modes) - 1) / 2.0) * width
        ax.bar(x + offset, means, width, label=MODE_LABELS[m],
               color=MODE_COLORS[m], edgecolor="black", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(top_names, rotation=22, ha="right")
    ax.set_ylabel("Tempo médio — Pipeline 5 filtros (s)")
    ax.set_title(f"Comparação nas 10 Maiores Imagens {title_suffix}".strip())
    ax.legend(title="Modo")
    plt.tight_layout()
    fig.savefig(plots_dir / "07_top_imagens_comparativo.png")
    plt.close(fig)


def plot_energy_if_available(df: pd.DataFrame, plots_dir: Path, title_suffix: str = "") -> None:
    if "energy_joules" not in df.columns or df["energy_joules"].dropna().empty:
        return

    present_modes = [m for m in MODE_ORDER if m in df["mode"].unique()]
    labels = [MODE_LABELS[m] for m in present_modes]
    colors = [MODE_COLORS[m] for m in present_modes]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    e_means = [df[df["mode"] == m]["energy_joules"].mean() for m in present_modes]
    mpw_means = [df[df["mode"] == m]["mflops_per_watt"].mean() for m in present_modes]

    bars0 = axes[0].bar(labels, e_means, color=colors, edgecolor="black", linewidth=0.6)
    axes[0].set_ylabel("Energia média por imagem (J)")
    axes[0].set_title("Consumo Energético Médio (RAPL)")
    for b, val in zip(bars0, e_means):
        axes[0].text(b.get_x() + b.get_width() / 2, val, f"{val:.3f} J", ha="center", va="bottom", fontsize=8.5)

    bars1 = axes[1].bar(labels, mpw_means, color=colors, edgecolor="black", linewidth=0.6)
    axes[1].set_ylabel("MFLOPS / Watt")
    axes[1].set_title("Eficiência Energética (MFLOPS/Watt)")
    for b, val in zip(bars1, mpw_means):
        axes[1].text(b.get_x() + b.get_width() / 2, val, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5)

    fig.suptitle(f"Análise Energética entre Modos {title_suffix}".strip(), fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(plots_dir / "08_energia_mflops_por_watt.png")
    plt.close(fig)


def process_single_dataset(df: pd.DataFrame, plots_dir: Path, reports_dir: Path, title_suffix: str = "") -> pd.DataFrame:
    plots_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    _, _, _, cycle_totals = build_tables(df, reports_dir, title_suffix=title_suffix)
    plot_general_time(cycle_totals, df, plots_dir, title_suffix=title_suffix)
    plot_speedup_and_efficiency(df, cycle_totals, plots_dir, title_suffix=title_suffix)
    plot_mflops(df, plots_dir, title_suffix=title_suffix)
    plot_cycle_boxplot(cycle_totals, plots_dir, title_suffix=title_suffix)
    plot_cycle_evolution(cycle_totals, plots_dir, title_suffix=title_suffix)
    plot_image_size_scaling(df, plots_dir, title_suffix=title_suffix)
    plot_top_images(df, plots_dir, title_suffix=title_suffix)
    plot_energy_if_available(df, plots_dir, title_suffix=title_suffix)
    return cycle_totals


def generate_multi_p_comparison(datasets: dict[int, pd.DataFrame], plots_dir: Path, reports_dir: Path) -> None:
    comp_plots = plots_dir / "comparativo"
    comp_reports = reports_dir / "comparativo"
    comp_plots.mkdir(parents=True, exist_ok=True)
    comp_reports.mkdir(parents=True, exist_ok=True)

    p_values = sorted(datasets.keys())
    p_tag = "_vs_".join(f"p{p}" for p in p_values)
    p_title = " vs ".join(f"P={p}" for p in p_values)

    rows = []
    seq_cycles_all = []
    seq_mflops_all = []
    for p, df in sorted(datasets.items()):
        cyc = df.groupby(["run_index", "mode"], as_index=False)["time_s"].sum()
        seq_cyc = cyc[cyc["mode"] == "seq"]["time_s"]
        seq_cycles_all.extend(seq_cyc.tolist())
        seq_mflops_all.extend(df[df["mode"] == "seq"]["mflops"].tolist())

    seq_cycle_ref = float(np.mean(seq_cycles_all)) if seq_cycles_all else np.nan
    seq_cycle_std = float(np.std(seq_cycles_all, ddof=1)) if len(seq_cycles_all) > 1 else 0.0
    seq_mflops_ref = float(np.mean(seq_mflops_all)) if seq_mflops_all else np.nan

    rows.append({
        "Modo": MODE_LABELS["seq"],
        "P": 1,
        "Tempo Medio/Ciclo (s)": seq_cycle_ref,
        "DP/Ciclo (s)": seq_cycle_std,
        "Speedup Global": 1.0,
        "Eficiencia Global (%)": 100.0,
        "MFLOPS Medio": seq_mflops_ref,
    })

    scaling_time = {m: {1: seq_cycle_ref} for m in PARALLEL_MODES}
    scaling_std = {m: {1: seq_cycle_std} for m in PARALLEL_MODES}
    scaling_speedup = {m: {1: 1.0} for m in PARALLEL_MODES}
    scaling_eff = {m: {1: 100.0} for m in PARALLEL_MODES}
    scaling_mflops = {m: {1: seq_mflops_ref} for m in PARALLEL_MODES}

    for p in p_values:
        df = datasets[p]
        cyc = df.groupby(["run_index", "mode"], as_index=False)["time_s"].sum()
        seq_p_cyc = cyc[cyc["mode"] == "seq"]["time_s"].mean()
        for m in PARALLEL_MODES:
            sub = df[df["mode"] == m]
            sub_cyc = cyc[cyc["mode"] == m]["time_s"]
            if sub.empty:
                continue
            c_mean = float(sub_cyc.mean())
            c_std = float(sub_cyc.std(ddof=1)) if len(sub_cyc) > 1 else 0.0
            sp = (seq_p_cyc / c_mean) if (pd.notna(seq_p_cyc) and c_mean > 0) else np.nan
            eff = (sp / p * 100.0) if (pd.notna(sp) and p > 0) else np.nan
            mf = float(sub["mflops"].mean())

            scaling_time[m][p] = c_mean
            scaling_std[m][p] = c_std
            scaling_speedup[m][p] = sp
            scaling_eff[m][p] = eff
            scaling_mflops[m][p] = mf

            rows.append({
                "Modo": MODE_LABELS[m],
                "P": p,
                "Tempo Medio/Ciclo (s)": c_mean,
                "DP/Ciclo (s)": c_std,
                "Speedup Global": sp,
                "Eficiencia Global (%)": eff,
                "MFLOPS Medio": mf,
            })

    tbl_comp = pd.DataFrame(rows)
    md_comp = save_table(tbl_comp, comp_reports, f"tabela_comparativa_{p_tag}",
                         f"Comparação de escalabilidade entre modos ({p_title})")

    # Tabela comparativa por faixa de resolução x modo x P
    rows_sz = []
    present_buckets = [b for b in SIZE_BUCKETS if any(b in d["size_bucket"].unique() for d in datasets.values())]
    for b in present_buckets:
        for m in PARALLEL_MODES:
            for p in p_values:
                df = datasets[p]
                seq_b = df[(df["mode"] == "seq") & (df["size_bucket"] == b)]["time_s"].mean()
                sub = df[(df["mode"] == m) & (df["size_bucket"] == b)]
                if sub.empty:
                    continue
                t_m = float(sub["time_s"].mean())
                sp = (seq_b / t_m) if (pd.notna(seq_b) and t_m > 0) else np.nan
                eff = (sp / p * 100.0) if (pd.notna(sp) and p > 0) else np.nan
                rows_sz.append({
                    "Faixa de Resolucao": b,
                    "Modo": MODE_LABELS[m],
                    "P": p,
                    "Tempo Medio (s)": t_m,
                    "Speedup Global": sp,
                    "Eficiencia Global (%)": eff,
                    "MFLOPS Medio": float(sub["mflops"].mean()),
                })
    tbl_sz = pd.DataFrame(rows_sz)
    md_sz = save_table(tbl_sz, comp_reports, f"tabela_por_tamanho_{p_tag}",
                       f"Escalabilidade por faixa de resolução da imagem ({p_title})")

    report_md = [
        f"# Comparativo de Escalabilidade ({p_title}) — Pipeline 5 Filtros",
        "",
        "## 1. Resumo Comparativo (Sequencial P=1 vs Modos Paralelos)",
        "",
        md_comp,
        "",
        "## 2. Escalabilidade por Faixa de Resolução",
        "",
        md_sz,
        "",
    ]
    (comp_reports / f"resumo_comparativo_{p_tag}.md").write_text("\n".join(report_md), encoding="utf-8")

    print(f"\n=== TABELA COMPARATIVA DE ESCALABILIDADE ({p_title}) ===")
    print(md_comp)

    # Gráfico 1: Tempo médio por ciclo (P=1, P=2, P=4)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    bar_labels = ["Sequencial\n(P=1)"]
    bar_vals = [seq_cycle_ref]
    bar_errs = [seq_cycle_std]
    bar_colors = [MODE_COLORS["seq"]]
    bar_hatches = [""]

    hatch_map = {p_values[i]: ("" if i == 0 else "//") for i in range(len(p_values))}
    for m in PARALLEL_MODES:
        for p in p_values:
            if p in scaling_time[m]:
                bar_labels.append(f"{MODE_LABELS[m]}\n(P={p})")
                bar_vals.append(scaling_time[m][p])
                bar_errs.append(scaling_std[m][p])
                bar_colors.append(MODE_COLORS[m])
                bar_hatches.append(hatch_map[p])

    bars = ax.bar(bar_labels, bar_vals, yerr=bar_errs, capsize=4,
                  color=bar_colors, edgecolor="black", linewidth=0.6)
    for b, h, val in zip(bars, bar_hatches, bar_vals):
        if h:
            b.set_hatch(h)
        ax.text(b.get_x() + b.get_width() / 2, val + max(bar_vals) * 0.02,
                f"{val:.3f}s", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_ylabel("Tempo médio por ciclo (s)")
    ax.set_title(f"Tempo por Ciclo — Sequencial vs Modos Paralelos ({p_title})")
    plt.tight_layout()
    fig.savefig(comp_plots / f"01_comparativo_tempo_{p_tag}.png")
    plt.close(fig)

    # Gráfico 2: Curvas de Strong Scaling (Speedup e Eficiência para P = 1, 2, 4)
    all_ps = [1] + p_values
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    axes[0].plot(all_ps, all_ps, linestyle=":", color="#333333", linewidth=1.5, label="Speedup Ideal (y = P)")
    for m in PARALLEL_MODES:
        xs = [p for p in all_ps if p in scaling_speedup[m]]
        ys = [scaling_speedup[m][p] for p in xs]
        axes[0].plot(xs, ys, marker=MODE_MARKERS[m], markersize=7, linewidth=2.0,
                     color=MODE_COLORS[m], label=MODE_LABELS[m])
        for x_pt, y_pt in zip(xs, ys):
            if x_pt > 1:
                axes[0].annotate(f"{y_pt:.2f}x", (x_pt, y_pt), textcoords="offset points",
                                 xytext=(0, 8), ha="center", fontsize=8.5, color=MODE_COLORS[m], fontweight="bold")
    axes[0].set_xticks(all_ps)
    axes[0].set_xlabel("Número de Threads / Processos (P)")
    axes[0].set_ylabel("Speedup Global (T_seq / T_p)")
    axes[0].set_title("Escalabilidade Forte — Speedup")
    axes[0].legend()

    axes[1].axhline(100.0, linestyle=":", color="#333333", linewidth=1.5, label="Eficiência Ideal (100%)")
    for m in PARALLEL_MODES:
        xs = [p for p in all_ps if p in scaling_eff[m]]
        ys = [scaling_eff[m][p] for p in xs]
        axes[1].plot(xs, ys, marker=MODE_MARKERS[m], markersize=7, linewidth=2.0,
                     color=MODE_COLORS[m], label=MODE_LABELS[m])
        for x_pt, y_pt in zip(xs, ys):
            if x_pt > 1:
                axes[1].annotate(f"{y_pt:.1f}%", (x_pt, y_pt), textcoords="offset points",
                                 xytext=(0, 8), ha="center", fontsize=8.5, color=MODE_COLORS[m], fontweight="bold")
    axes[1].set_xticks(all_ps)
    axes[1].set_ylim(0, 118)
    axes[1].set_xlabel("Número de Threads / Processos (P)")
    axes[1].set_ylabel("Eficiência Paralela (%)")
    axes[1].set_title("Escalabilidade Forte — Eficiência Paralela")
    axes[1].legend()

    fig.suptitle(f"Escalabilidade Forte: {p_title}", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(comp_plots / f"02_escalabilidade_speedup_eficiencia_{p_tag}.png")
    plt.close(fig)

    # Gráfico 3: MFLOPS comparativo (P=1, P=2, P=4)
    fig, ax = plt.subplots(figsize=(10.5, 5))
    x = np.arange(len(PARALLEL_MODES))
    width = 0.75 / len(all_ps)
    for idx, p in enumerate(all_ps):
        vals = [scaling_mflops[m].get(p, 0.0) for m in PARALLEL_MODES]
        offset = (idx - (len(all_ps) - 1) / 2.0) * width
        color = MODE_COLORS["seq"] if p == 1 else ("#5E81AC" if idx == 1 else "#BF616A")
        bars = ax.bar(x + offset, vals, width, label=f"P = {p}" + (" (Seq)" if p == 1 else ""),
                      color=color, edgecolor="black", linewidth=0.5)
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, val + max(vals) * 0.015,
                    f"{val:.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([MODE_LABELS[m] for m in PARALLEL_MODES])
    ax.set_ylabel("Throughput Médio (MFLOPS)")
    ax.set_title(f"Comparação de Throughput (MFLOPS) — {p_title}")
    ax.legend()
    plt.tight_layout()
    fig.savefig(comp_plots / f"03_comparativo_mflops_{p_tag}.png")
    plt.close(fig)

    # Gráfico 4: Speedup por faixa de resolução comparando P=2 vs P=4
    if present_buckets:
        fig, axes = plt.subplots(1, len(p_values), figsize=(6.5 * len(p_values), 5), sharey=True)
        if len(p_values) == 1:
            axes = [axes]
        xb = np.arange(len(present_buckets))
        wb = 0.78 / len(PARALLEL_MODES)

        for ax, p in zip(axes, p_values):
            df = datasets[p]
            for idx, m in enumerate(PARALLEL_MODES):
                vals = []
                for b in present_buckets:
                    seq_b = df[(df["mode"] == "seq") & (df["size_bucket"] == b)]["time_s"].mean()
                    m_b = df[(df["mode"] == m) & (df["size_bucket"] == b)]["time_s"].mean()
                    vals.append((seq_b / m_b) if (pd.notna(seq_b) and pd.notna(m_b) and m_b > 0) else 0.0)
                offset = (idx - (len(PARALLEL_MODES) - 1) / 2.0) * wb
                bars = ax.bar(xb + offset, vals, wb, label=MODE_LABELS[m],
                              color=MODE_COLORS[m], edgecolor="black", linewidth=0.5)
                for b_bar, val in zip(bars, vals):
                    ax.text(b_bar.get_x() + b_bar.get_width() / 2, val + 0.04, f"{val:.2f}x",
                            ha="center", va="bottom", fontsize=7.5)
            ax.axhline(p, linestyle=":", color="#333333", linewidth=1.2, label=f"Ideal ({p}x)")
            ax.set_xticks(xb)
            ax.set_xticklabels(present_buckets, rotation=15, ha="right")
            ax.set_title(f"Speedup por Porte da Imagem — P = {p}")
            ax.set_ylabel("Speedup Global (T_seq / T_p)")
            ax.legend(fontsize=8)

        fig.suptitle(f"Speedup por Porte da Imagem: {p_title}", fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()
        fig.savefig(comp_plots / f"04_speedup_por_tamanho_imagem_{p_tag}.png")
        plt.close(fig)


def resolve_default_csvs() -> list[Path]:
    candidates = [
        Path("results/csv/benchmark_90_cycles_p2.csv"),
        Path("results/csv/benchmark_90_cycles_p4.csv"),
    ]
    existing = [p for p in candidates if p.exists()]
    if existing:
        return existing
    return [Path("results/csv/benchmark_90_cycles.csv")]


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera tabelas e gráficos comparativos do benchmark PCD.")
    parser.add_argument("--csv", nargs="+", default=None,
                        help="Um ou mais caminhos de CSV (ex.: p2.csv p4.csv)")
    parser.add_argument("--plots-dir", default="results/plots",
                        help="Diretório de saída dos gráficos PNG")
    parser.add_argument("--reports-dir", default="results/reports",
                        help="Diretório de saída das tabelas CSV/MD/LaTeX")
    args = parser.parse_args()

    csv_paths = [Path(p) for p in args.csv] if args.csv else resolve_default_csvs()
    plots_dir = Path(args.plots_dir)
    reports_dir = Path(args.reports_dir)

    setup_style()

    if len(csv_paths) == 1:
        df = load_data(csv_paths[0])
        p_val = infer_config_p(df)
        process_single_dataset(df, plots_dir, reports_dir, title_suffix=f"(P={p_val})")
    else:
        datasets: dict[int, pd.DataFrame] = {}
        for cp in csv_paths:
            df = load_data(cp)
            p_val = infer_config_p(df)
            datasets[p_val] = df
            process_single_dataset(
                df,
                plots_dir / f"p{p_val}",
                reports_dir / f"p{p_val}",
                title_suffix=f"(P={p_val})",
            )
        generate_multi_p_comparison(datasets, plots_dir, reports_dir)

    print(f"\nTabelas salvas em : {reports_dir}")
    print(f"Gráficos salvos em: {plots_dir}")


if __name__ == "__main__":
    main()
