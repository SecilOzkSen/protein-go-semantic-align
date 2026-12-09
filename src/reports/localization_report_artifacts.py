"""Render figures and manuscript text from General localization tables."""

import numpy as np

from src.reports.localization_metrics import THRESHOLDS
from src.reports.prepare_general_reference_regions import GROUPS
from src.reports.summarize_general_test_cohorts import BRANCHES


LABELS = {GROUPS[0]: "Experimental evidence", GROUPS[1]: "InterPro-derived evidence", "union": "Union"}
COLORS = {"MF": "#276078", "BP": "#78527f", "CC": "#b05d30"}
MODEL, RANDOM = "#276078", "#9a5934"
MODEL_METRIC, RANDOM_METRIC, DIFFERENCE = "model_majority", "random_majority_probability", "majority_difference"


def interval(row, metric):
    value = row[f"{metric}_pct"]
    if value is None:
        return "NA"
    return f"{value:.2f} [{row[f'{metric}_low_pct']:.2f}, {row[f'{metric}_high_pct']:.2f}]"


def errors(row, metric):
    value = row[f"{metric}_pct"]
    return [[max(0.0, value - row[f"{metric}_low_pct"])],
            [max(0.0, row[f"{metric}_high_pct"] - value)]]


def save(fig, base):
    for extension in ("pdf", "svg", "png"):
        fig.savefig(base.with_suffix(f".{extension}"), dpi=300, bbox_inches="tight")


def plot_majority(ax, rows):
    first = next((i for i, row in enumerate(rows) if row["n_proteins"]), None)
    for x, row in enumerate(rows):
        if not row["n_proteins"]:
            ax.text(x, 50, "NA", ha="center")
            continue
        for metric, shift, color, label in ((MODEL_METRIC, -0.13, MODEL, "Model"),
                                            (RANDOM_METRIC, 0.13, RANDOM, "Length-matched random")):
            ax.errorbar(x + shift, row[f"{metric}_pct"], yerr=errors(row, metric), fmt="o",
                        color=color, capsize=3, label=label if x == first else None)
        ax.text(x, 103, f"Δ {interval(row, DIFFERENCE)} pp", ha="center", fontsize=8)
    labels = [f"{row['branch']}\n{row['n_proteins']:,}/{row['n_general_proteins']:,} proteins\n"
              f"{row['n_pairs']:,}/{row['n_general_positive_pairs']:,} pairs" for row in rows]
    ax.set(xticks=range(len(rows)), xticklabels=labels, ylim=(-4, 116), ylabel="Successful proteins (%)",
           title="A  Protein majority success")
    ax.set_yticks([0, 25, 50, 75, 100])
    if first is not None:
        ax.legend(frameon=False, loc="lower left", fontsize=8)


def plot_proteins(ax, rows, group, seed):
    rng = np.random.default_rng(seed)
    for x, branch in enumerate(BRANCHES):
        values = [100 * row["overlap_difference"] for row in rows
                  if (row["branch"], row["evidence_group"], row["threshold"]) == (branch, group, 50)]
        if not values:
            ax.text(x, 0.05, "NA", ha="center", transform=ax.get_xaxis_transform())
            continue
        ax.boxplot(values, positions=[x], widths=0.43, showfliers=False, manage_ticks=False,
                   medianprops={"color": COLORS[branch], "linewidth": 1.8})
        ax.scatter(x + rng.uniform(-0.18, 0.18, size=len(values)), values, s=9, alpha=0.3,
                   color=COLORS[branch], edgecolors="none", rasterized=True)
    ax.axhline(0, color="#555555", linewidth=0.8, linestyle="--", zorder=0)
    ax.set(xticks=range(len(BRANCHES)), xticklabels=BRANCHES,
           ylabel="Mean overlap difference (percentage points)", title="B  Per-protein improvement")


def pick_example(examples, group):
    choices = [examples.get(branch, {}).get(group) for branch in BRANCHES]
    return next((entry for entry in choices if entry and len(entry["rows"]) >= 2),
                next((entry for entry in choices if entry), None))


def plot_heatmap(fig, grid, example, rectangle):
    heat = fig.add_subplot(grid[0])
    if example is None:
        heat.text(0.5, 0.5, "C  No eligible reference example", ha="center", transform=heat.transAxes)
        heat.set_axis_off()
        return
    rows = sorted(example["rows"], key=lambda row: row["go_id"])
    windows = rows[0]["windows"]
    if any(row["windows"] != windows for row in rows):
        raise ValueError("Heatmap GO rows must share the original window grid")
    weights = np.asarray([row["weights"] for row in rows])
    image = heat.imshow(weights, aspect="auto", cmap="viridis", vmin=0, vmax=weights.max(), interpolation="nearest")
    fig.colorbar(image, ax=heat, pad=0.01, label="Combined SmoothMIL responsibility")
    for y, row in enumerate(rows):
        x = windows.index(row["selected"])
        heat.add_patch(rectangle((x - 0.5, y - 0.5), 1, 1, edgecolor="#e27035", linewidth=2, fill=False))
    heat.set(xticks=range(len(windows)), yticks=range(len(rows)), yticklabels=[r["go_id"] for r in rows],
             title=f"C  {example['branch']} · {example['protein_id']} · GO-specific window weights")
    heat.set_xticklabels([f"{a}–{b}" for a, b in windows], rotation=55, ha="right",
                         fontsize=7 if len(windows) < 50 else 5)
    track = fig.add_subplot(grid[1])
    for i, row in enumerate(rows):
        a, b = row["selected"]
        track.plot([a, b], [i - 0.14] * 2, color="#e27035", solid_capstyle="butt", linewidth=4)
        for kind, segments in row["references"]:
            for a, b in segments:
                if kind == "residues" or a == b:
                    track.scatter([a], [i + 0.14], color=MODEL, s=14)
                else:
                    track.plot([a, b], [i + 0.14] * 2, color=MODEL, solid_capstyle="butt", linewidth=4)
    track.set(xlim=(0, rows[0]["protein_length"] + 1), xlabel="Benchmark protein residue (1-based)",
              yticks=range(len(rows)), yticklabels=[r["go_id"] for r in rows], ylim=(-0.5, len(rows) - 0.5))
    track.invert_yaxis()
    track.plot([], [], color=MODEL, linewidth=3, label="Reference residues / region")
    track.plot([], [], color="#e27035", linewidth=3, label="Selected window")
    track.legend(loc="upper right", frameon=False, fontsize=8)


def plot_figures(out, summary, proteins, examples, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
    selected = {}
    for group in GROUPS:
        example = pick_example(examples, group)
        selected[group] = example
        width = max(12, min(32, 0.22 * len(example["rows"][0]["windows"]))) if example else 12
        fig = plt.figure(figsize=(width, 9), layout="constrained")
        grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.1))
        rows = [row for row in summary if row["evidence_group"] == group and row["threshold"] == 50]
        plot_majority(fig.add_subplot(grid[0, 0]), rows)
        plot_proteins(fig.add_subplot(grid[0, 1]), proteins, group, seed)
        plot_heatmap(fig, grid[1, :].subgridspec(2, 1, height_ratios=(1.4, 1)), example, Rectangle)
        fig.suptitle(LABELS[group], fontsize=14)
        save(fig, out / f"main_{group}")
        plt.close(fig)
    fig, axes = plt.subplots(1, len(GROUPS), figsize=(10, 3.7), sharey=True, layout="constrained")
    for ax, group in zip(axes, GROUPS):
        for branch in BRANCHES:
            rows = [row for row in summary if (row["branch"], row["evidence_group"]) == (branch, group) and row["n_proteins"]]
            if rows:
                uncertainty = np.asarray([errors(row, DIFFERENCE) for row in rows]).squeeze(2).T
                ax.errorbar([row["threshold"] for row in rows], [row["majority_difference_pct"] for row in rows],
                            yerr=uncertainty, marker="o", capsize=3, color=COLORS[branch], label=branch)
            else:
                ax.plot([], [], color=COLORS[branch], label=f"{branch} (NA)")
        ax.axhline(0, color="#555555", linewidth=0.8, linestyle="--")
        ax.set(xticks=THRESHOLDS, xlabel="Window–reference overlap threshold (%)", title=LABELS[group])
        ax.legend(frameon=False)
    axes[0].set_ylabel("Model − random successful proteins (pp)")
    save(fig, out / "threshold_sensitivity")
    plt.close(fig)
    return selected


def write_latex(out, rows):
    slash = chr(92)
    body = [slash + "begin{tabular}{llrrlll}", slash + "toprule",
            "Branch & Evidence & Proteins & Pairs & Model (" + slash + "%) & Random (" + slash +
            "%) & Difference (pp) " + slash * 2, slash + "midrule"]
    for row in rows:
        fields = (row["branch"], LABELS[row["evidence_group"]], str(row["n_proteins"]), str(row["n_pairs"]),
                  interval(row, MODEL_METRIC), interval(row, RANDOM_METRIC), interval(row, DIFFERENCE))
        body.append(" & ".join(fields) + " " + slash * 2)
    body.extend([slash + "bottomrule", slash + "end{tabular}"])
    (out / "main_table.tex").write_text("\n".join(body) + "\n", encoding="utf-8")


def make_artifacts(out, summary, proteins, examples, audits, config):
    chosen = plot_figures(out, summary, proteins, examples, config["seed"])
    main = [row for row in summary if row["threshold"] == 50]
    write_latex(out, main)
    tr = ["# MZSGO General lokalizasyon analizi", "", "## Soru", "",
          "B3-FA’nın en yüksek ağırlığı verdiği pencere, pozitif GO işleviyle ilişkili referansı kapsıyor mu?",
          "", "## Çalıştırma", "",
          f"Protein düzeyinde eşlenmiş bootstrap {config['bootstrap_repeats']} tekrar ve {config['seed']} seed ile yapıldı.",
          "", "| Branch | Split ayrıklığı | Ön kontroldeki çift | Tam replay en büyük RAW farkı |", "|---|---|---:|---:|"]
    issues = []
    for branch in BRANCHES:
        audit = audits[branch]
        pre, full = (audit["window_capture"][key] for key in ("preflight", "full_replay"))
        split = "doğrulandı" if audit["split_verified_disjoint"] else "çözümlenmedi"
        delta = format(full["max_absolute_raw_score_difference"], ".3g") if full else "NA"
        tr.append(f"| {branch} | {split} | {pre['n_checked_pairs'] if pre else 'NA'} | {delta} |")
        if not audit["split_verified_disjoint"]:
            details = ", ".join(audit["split_issues"]) or str(audit["split_intersections"])
            issues.append(f"- {branch} split ayrıklığı: {details}")
    tr.extend(["", *issues, "", "## Sonuç", "",
               "| Branch | Kanıt | Protein | Çift | Model % [%95 GA] | Rastgele % [%95 GA] | Fark yp [%95 GA] |",
               "|---|---|---:|---:|---:|---:|---:|"])
    for row in main:
        tr.append(f"| {row['branch']} | {LABELS[row['evidence_group']]} | {row['n_proteins']} | {row['n_pairs']} | "
                  f"{interval(row, MODEL_METRIC)} | {interval(row, RANDOM_METRIC)} | {interval(row, DIFFERENCE)} |")
    tr.extend(["", "## Yorum", ""])
    interpretations = {"supported_superiority": "rastgeleye göre üstünlük destekleniyor",
                       "worse_than_random": "rastgele seçimden daha kötü", "uncertain": "üstünlük belirsiz",
                       "NA": "değerlendirilebilir protein yok"}
    caveats = {"single_protein": " Tek protein nedeniyle güven aralığının yorumu sınırlı.",
               "constant_paired_success_difference": " Eşlenmiş başarı farkı sabit."}
    for row in main:
        if row["evidence_group"] == "union":
            continue
        majority = (" Örneklemde proteinlerin çoğunda başarı gözlendi."
                    if (row["model_majority_pct"] or 0) > 50 else "")
        tr.append(f"- {row['branch']} / {LABELS[row['evidence_group']]} — {interpretations[row['interpretation']]}. "
                  f"{majority}{caveats.get(row['ci_limitation'], '')} Tek seçenekli çift sayısı "
                  f"{row['n_single_random_option_pairs']}, ortak eşleme işaretli çift sayısı {row['n_shared_mapping_pairs']}.")
    tr.extend(["", "## Sonraki adım", "",
               "Kaynak erişim hatalarını, belirsiz eşleşmeleri ve taraması doğrulanamayan çiftleri "
               "missing_reference_pairs.tsv üzerinden incele. Sonuçlar değerlendirilebilir referans alt kümesindeki "
               "pencere örtüşmesini ölçer. Deneysel sonuçlar konuma özgü kanıtla örtüşmeyi, InterPro sonuçları "
               "domain/site anotasyonlarıyla tutarlılığı gösterir."])
    (out / "report_tr.md").write_text("\n".join(tr) + "\n", encoding="utf-8")

    en = ["# Methods", "",
          "We evaluated archived positive protein–GO pairs with eligible references in each MZSGO General branch. "
          "Experimental and InterPro-derived evidence were analyzed separately. Pairs can occur in both groups.",
          "", "We replayed the original validation-selected B3-FA checkpoint in its original batches and verified "
          "all candidate scores for each replayed row against the stored RAW scores. Per-segment window softmax weights "
          "used the original SmoothMIL temperature and the original GO-conditioned gate mixed the name and available "
          "definition channels. We selected the highest-responsibility valid window, breaking exact ties by earliest start. "
          "Responsibility measures window-level score sensitivity.",
          "", "Fragments from one source record formed one alternative. For model and random windows we took the maximum "
          "overlap over eligible alternatives. Interval coverage used the shorter of the valid window and reference lengths. "
          "Site coverage used the number of unique reference residues. Pair hits used inclusive 25%, 50% and 75% overlap "
          "thresholds. Protein success required hits for strictly more than half its evaluable GO terms.",
          "", "Random windows were uniform among valid windows matching the selected window's effective length. We "
          "enumerated pair expectations and computed protein-majority probabilities with an exact Poisson-binomial tail "
          f"under independent GO draws. Equal-weight proteins were resampled in {config['bootstrap_repeats']} paired "
          f"bootstrap replicates (seed {config['seed']}) for 95% percentile confidence intervals.",
          "", "# Results", ""]
    for row in main:
        en.append(f"- {row['branch']} / {LABELS[row['evidence_group']]}: {row['n_proteins']} proteins and "
                  f"{row['n_pairs']} positive pairs. Model success {interval(row, MODEL_METRIC)}%; expected random "
                  f"success {interval(row, RANDOM_METRIC)}%; paired difference {interval(row, DIFFERENCE)} pp. "
                  f"Mean overlap difference {interval(row, 'overlap_difference')} pp.")
    en.extend(["", "# Figure captions", ""])
    for group in GROUPS:
        example = chosen[group]
        description = (f"Example: {example['branch']} protein {example['protein_id']}; "
                       f"{', '.join(sorted(row['go_id'] for row in example['rows']))}. "
                       f"Selection: {example['selection_rule'].replace('_', ' ')}."
                       if example else "Panel C indicates that no eligible example was available.")
        en.extend([f"**{LABELS[group]}.** (A) Protein majority success with 95% confidence intervals, "
                   "paired differences and evaluable/General denominators. (B) Per-protein model minus random overlap "
                   "differences, with one point per protein. (C) GO-specific window responsibilities on a shared scale, "
                   "selected windows outlined, and reference coordinates below. " + description, ""])
    en.append("**Threshold sensitivity.** Paired model minus random success at 25%, 50% and 75% pair-overlap "
              "thresholds with 95% confidence intervals. The protein-level threshold remains strictly above 50%.")
    (out / "manuscript_en.md").write_text("\n".join(en) + "\n", encoding="utf-8")
