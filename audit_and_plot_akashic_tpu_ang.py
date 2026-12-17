import csv
import hashlib
import sys
import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = "akashic_tpu_sphy_dataset.csv"
OUT_PNG = "akashic_tpu_sphy_metrics_en.png"
GENESIS_HASH = "0" * 64


def verify_sha256_chain(csv_path: str) -> tuple[bool, int, str, list[dict]]:
    """Audits the SHA-256 chain using the exact string payloads recorded in the CSV."""
    rows = []
    prev_expected = GENESIS_HASH

    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for i, r in enumerate(reader):
            if r["prev_sha256"] != prev_expected:
                print(
                    f"[ERROR] Chain break at frame {r['frame']} (row {i + 1}): "
                    f"mismatched prev_sha256."
                )
                return False, i, "", rows

            payload = (
                f"{r['frame']},{r['token_id']},{r['latency_ms']},{r['gpac_s']},"
                f"{r['r_ghz']},{r['vr_gain']},{r['psi_rad']},{r['e_lock']}"
            )
            chain_input = f"{r['prev_sha256']}|{payload}".encode("utf-8")
            computed_hash = hashlib.sha256(chain_input).hexdigest()

            if computed_hash != r["sha256_hash"]:
                print(
                    f"[ERROR] Invalid SHA-256 signature at frame {r['frame']}:\n"
                    f"  Expected: {r['sha256_hash']}\n"
                    f"  Computed: {computed_hash}"
                )
                return False, i, "", rows

            prev_expected = computed_hash
            rows.append(r)

    return True, len(rows), prev_expected, rows


def print_metrics(df: pd.DataFrame) -> None:
    cols = ["latency_ms", "gpac_s", "r_ghz", "vr_gain", "psi_rad", "e_lock"]
    stats = pd.DataFrame({
        "mean": df[cols].mean(),
        "median": df[cols].median(),
        "std": df[cols].std(),
        "min": df[cols].min(),
        "max": df[cols].max(),
    })

    print("\n=========================================================================")
    print(" STATISTICAL METRICS | AKASHIC-TPU CUDA (sm_75)")
    print("=========================================================================")
    print(f" Total Frames  : {len(df)}")
    print(f" Unique Tokens : {df['token_id'].nunique()} / {len(df)}")
    print("-------------------------------------------------------------------------")
    print(stats.to_string(float_format=lambda x: f"{x:10.6f}"))
    print("=========================================================================\n")


def generate_plot(df: pd.DataFrame, out_png: str, final_hash: str) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=300)
    frames = df["frame"]

    # 1. Latency and Throughput (GPAC/s)
    ax1 = axes[0, 0]
    ax1.plot(frames, df["latency_ms"], color="#1f77b4", lw=1.6, label="Latency (ms)")
    ax1.axhline(
        df["latency_ms"].mean(),
        color="#1f77b4",
        ls="--",
        lw=1.0,
        alpha=0.7,
        label=f"Mean: {df['latency_ms'].mean():.4f} ms",
    )
    ax1.set_title("Per-Frame Latency & Systolic Throughput", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Frame")
    ax1.set_ylabel("Latency (ms)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1_r = ax1.twinx()
    ax1_r.plot(frames, df["gpac_s"], color="#ff7f0e", lw=1.2, alpha=0.75, label="GPAC/s")
    ax1_r.set_ylabel("Throughput (GPAC/s)", color="#ff7f0e")
    ax1_r.tick_params(axis="y", labelcolor="#ff7f0e")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)

    # 2. Coherence R_GHZ and Locking Energy E_lock
    ax2 = axes[0, 1]
    ax2.plot(frames, df["r_ghz"], color="#2ca02c", lw=1.6, label=r"$R_{\mathrm{GHZ}}$")
    ax2.plot(frames, df["e_lock"], color="#d62728", lw=1.4, ls="--", label=r"$E_{\mathrm{lock}}$")
    ax2.set_title(r"Phase Coherence ($R_{\mathrm{GHZ}}$) & Locking Energy ($E_{\mathrm{lock}}$)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Frame")
    ax2.set_ylabel("Normalized Magnitude")
    ax2.legend(loc="lower right", fontsize=9)

    # 3. VR 2.0 Gain and Residual Phase Psi
    ax3 = axes[1, 0]
    ax3.plot(frames, df["vr_gain"], color="#9467bd", lw=1.6, label="VR Gain 2.0")
    ax3.set_title(r"VR 2.0 Sovereignty & Residual Phase ($\Psi$)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Frame")
    ax3.set_ylabel("VR Gain", color="#9467bd")
    ax3.tick_params(axis="y", labelcolor="#9467bd")
    ax3_r = ax3.twinx()
    ax3_r.plot(frames, df["psi_rad"], color="#8c564b", lw=1.1, alpha=0.8, label=r"$\Psi$ (rad)")
    ax3_r.set_ylabel(r"$\Psi$ (rad)", color="#8c564b")
    ax3_r.tick_params(axis="y", labelcolor="#8c564b")
    h3, l3 = ax3.get_legend_handles_labels()
    h4, l4 = ax3_r.get_legend_handles_labels()
    ax3.legend(h3 + h4, l3 + l4, loc="upper right", fontsize=8)

    # 4. Collapsed Geodesic Attractors
    ax4 = axes[1, 1]
    sc = ax4.scatter(
        frames,
        df["token_id"],
        c=df["e_lock"],
        cmap="viridis",
        s=28,
        edgecolors="none",
        alpha=0.9,
    )
    cbar = fig.colorbar(sc, ax=ax4)
    cbar.set_label(r"$E_{\mathrm{lock}}$")
    ax4.set_title("Collapsed Geodesic Attractors (Token ID)", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Frame")
    ax4.set_ylabel("Token ID")

    fig.suptitle(
        f"Akashic-TPU CUDA (sm_75) — SHA-256 Forensic Audit PASSED\n"
        f"Root/Final SHA-256: {final_hash[:24]}...{final_hash[-12:]}",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"[OK] Plot saved to: {out_png}")


def main() -> None:
    ok, count, final_hash, _ = verify_sha256_chain(CSV_PATH)
    if not ok:
        sys.exit(1)

    print("=========================================================================")
    print(f" SHA-256 AUDIT PASSED: {count}/{count} frames intact and chained!")
    print(f" Final SHA-256       : {final_hash}")
    print("=========================================================================")

    df = pd.read_csv(CSV_PATH)
    print_metrics(df)
    generate_plot(df, OUT_PNG, final_hash)


if __name__ == "__main__":
    main()
