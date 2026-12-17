import csv
import hashlib
import sys
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

CSV_PATH = "akashic_semantic_wave_dataset.csv"
OUT_PNG = "akashic_semantic_wave_metrics_en.png"
GENESIS_HASH = "0" * 64

CLUSTER_NAMES = {
    0: "Quantum (Target)",
    1: "Compute",
    2: "Biology",
}
CLUSTER_COLORS = {
    0: "#2ca02c",  # Green (target cluster)
    1: "#1f77b4",  # Blue
    2: "#d62728",  # Red
}


def verify_sha256_chain(csv_path: str) -> tuple[bool, int, str]:
    """Audits the SHA-256 chain using the exact textual fields from the CSV."""
    prev_expected = GENESIS_HASH
    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        count = 0
        for i, r in enumerate(reader):
            if r["prev_sha256"] != prev_expected:
                print(
                    f"[ERROR] Chain break at token '{r['word']}' (row {i + 1}): "
                    f"prev_sha256 mismatch."
                )
                return False, i, ""

            payload = (
                f"{r['token_id']},{r['word']},{r['cluster']},{r['in_context']},"
                f"{r['e_lock']},{r['vr_gain']},{r['latency_us']}"
            )
            chain_input = f"{r['prev_sha256']}|{payload}".encode("utf-8")
            computed_hash = hashlib.sha256(chain_input).hexdigest()

            if computed_hash != r["sha256_hash"]:
                print(
                    f"[ERROR] Invalid SHA-256 signature at token '{r['word']}':\n"
                    f"  Expected: {r['sha256_hash']}\n"
                    f"  Computed: {computed_hash}"
                )
                return False, i, ""

            prev_expected = computed_hash
            count += 1

    return True, count, prev_expected


def print_metrics(df: pd.DataFrame) -> None:
    df_cand = df[df["in_context"] == 0].copy()
    df_cand = df_cand.sort_values("e_lock", ascending=False)
    winner = df_cand.iloc[0]

    ctx_words = df[df["in_context"] == 1]["word"].tolist()
    lat_us = df["latency_us"].iloc[0]

    print("\n=========================================================================")
    print(" SEMANTIC METRICS | AKASHIC-TPU MULTICHANNEL CUDA (sm_75)")
    print("=========================================================================")
    print(f" Context          : {ctx_words}")
    print(f" Kernel Latency   : {lat_us:.2f} us")
    print(
        f" Winning Attractor: '{winner['word']}' "
        f"(Cluster {winner['cluster']} - {CLUSTER_NAMES[winner['cluster']]})"
    )
    print(f" Winner E_lock    : {winner['e_lock']:+.6f} | VR_Gain: {winner['vr_gain']:.6f}")
    print("-------------------------------------------------------------------------")
    print(" Candidate Ranking (out-of-context):")
    for _, r in df_cand.iterrows():
        print(
            f"   [C{int(r['cluster'])}] {r['word']:<10} | "
            f"E_lock = {r['e_lock']:+9.6f} | VR_Gain = {r['vr_gain']:.6f}"
        )
    print("-------------------------------------------------------------------------")
    print(" Cluster Means (candidates):")
    grp = df_cand.groupby("cluster")[["e_lock", "vr_gain"]].mean()
    print(grp.to_string(float_format=lambda x: f"{x:+10.6f}"))
    print("=========================================================================\n")


def generate_plot(df: pd.DataFrame, out_png: str, final_hash: str) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    df_cand = df[df["in_context"] == 0].sort_values("e_lock", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), dpi=300)

    # 1. Horizontal bars of E_lock per Token
    ax1 = axes[0]
    colors = [CLUSTER_COLORS[c] for c in df_cand["cluster"]]
    bars = ax1.barh(df_cand["word"], df_cand["e_lock"], color=colors, edgecolor="none", alpha=0.9)
    ax1.axvline(0, color="#333333", lw=1.0, ls="--")
    ax1.set_title(r"Locking Energy ($E_{\mathrm{lock}}$) per Attractor", fontsize=11, fontweight="bold")
    ax1.set_xlabel(r"$E_{\mathrm{lock}}$ (Multichannel Resonance)")
    ax1.set_ylabel("Candidate Token")

    for bar, val in zip(bars, df_cand["e_lock"]):
        ha = "left" if val >= 0 else "right"
        offset = 0.015 if val >= 0 else -0.015
        ax1.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}",
            va="center",
            ha=ha,
            fontsize=8,
        )

    xlim_min = min(-0.15, df_cand["e_lock"].min() - 0.12)
    xlim_max = max(1.05, df_cand["e_lock"].max() + 0.18)
    ax1.set_xlim(xlim_min, xlim_max)

    legend_patches = [mpatches.Patch(color=CLUSTER_COLORS[k], label=v) for k, v in CLUSTER_NAMES.items()]
    ax1.legend(handles=legend_patches, loc="lower right", fontsize=8)

    # 2. Scatter plot of VR_Gain vs E_lock (geometric cluster separation)
    ax2 = axes[1]
    for c_id, grp in df_cand.groupby("cluster"):
        ax2.scatter(
            grp["vr_gain"],
            grp["e_lock"],
            color=CLUSTER_COLORS[c_id],
            s=95,
            alpha=0.9,
            edgecolors="white",
            linewidth=0.8,
            label=CLUSTER_NAMES[c_id],
        )
        for _, row in grp.iterrows():
            ax2.annotate(
                row["word"],
                (row["vr_gain"], row["e_lock"]),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=8,
            )

    ax2.axhline(0, color="#333333", lw=1.0, ls="--", alpha=0.6)
    ax2.set_title(r"Cluster Separation: VR Gain vs $E_{\mathrm{lock}}$", fontsize=11, fontweight="bold")
    ax2.set_xlabel("VR Gain 2.0")
    ax2.set_ylabel(r"$E_{\mathrm{lock}}$")
    ax2.legend(loc="upper left", fontsize=8.5)

    lat_us = df["latency_us"].iloc[0]
    ctx_str = ", ".join(df[df["in_context"] == 1]["word"].tolist())
    fig.suptitle(
        f"Akashic-TPU Multichannel CUDA (sm_75) — Context: [{ctx_str}] | Latency: {lat_us:.2f} µs\n"
        f"SHA-256 AUDIT OK | Final Hash: {final_hash[:24]}...{final_hash[-12:]}",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"[OK] Plot saved to: {out_png}")


def main() -> None:
    ok, count, final_hash = verify_sha256_chain(CSV_PATH)
    if not ok:
        sys.exit(1)

    print("=========================================================================")
    print(f" SHA-256 AUDIT OK: {count}/{count} tokens intact and chained!")
    print(f" Final SHA-256   : {final_hash}")
    print("=========================================================================")

    df = pd.read_csv(CSV_PATH)
    print_metrics(df)
    generate_plot(df, OUT_PNG, final_hash)


if __name__ == "__main__":
    main()

