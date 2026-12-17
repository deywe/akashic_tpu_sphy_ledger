import csv
import hashlib
import sys
import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = "akashic_semantic_wave_folded_1200_dataset.csv"
OUT_PNG = "akashic_semantic_wave_folded_1200_metrics_en.png"
GENESIS_HASH = "0" * 64

# Folded architecture configuration (matches akashic_tpu_semantic_wave_cuda_folded.cu)
EMB_DIM = 128
N_PHASE_MODES = 64  # Doubled phase modes / qubit-equivalent channels


def verify_sha256_chain(csv_path: str) -> tuple[bool, int, str]:
    """Audits the SHA-256 chain including atomic_ts_ns and noise parameters."""
    prev_expected = GENESIS_HASH
    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        count = 0
        for i, r in enumerate(reader):
            if r["prev_sha256"] != prev_expected:
                print(
                    f"[ERROR] Chain break at frame {r['frame']} (row {i + 1}): "
                    f"prev_sha256 mismatch."
                )
                return False, i, ""

            payload = (
                f"{r['frame']},{r['atomic_ts_ns']},{r['bit_flip_p']},{r['thermal_noise_p']},"
                f"{r['winner_id']},{r['winner_word']},{r['winner_e_lock']},{r['winner_vr_gain']},"
                f"{r['best_out_cluster_e_lock']},{r['snr_ratio']},{r['latency_us']}"
            )
            chain_input = f"{r['prev_sha256']}|{payload}".encode("utf-8")
            computed_hash = hashlib.sha256(chain_input).hexdigest()

            if computed_hash != r["sha256_hash"]:
                print(
                    f"[ERROR] Invalid SHA-256 signature at frame {r['frame']}:\n"
                    f"  Expected: {r['sha256_hash']}\n"
                    f"  Computed: {computed_hash}"
                )
                return False, i, ""

            prev_expected = computed_hash
            count += 1

    return True, count, prev_expected


def print_metrics(df: pd.DataFrame) -> None:
    n_frames = len(df)
    target_words = {"qubit", "photon", "phase", "coherence"}
    hits = df["winner_word"].isin(target_words).sum()

    ts_start = int(df["atomic_ts_ns"].iloc[0])
    ts_end = int(df["atomic_ts_ns"].iloc[-1])
    elapsed_ms = (ts_end - ts_start) / 1e6

    bit_flip_val = df["bit_flip_p"].iloc[0]
    thermal_val = df["thermal_noise_p"].iloc[0]

    print("\n=========================================================================")
    print(" METRICS | AKASHIC-TPU FOLDED SYMBIOTIC AI (CUDA sm_75 | 1200 FRAMES)")
    print("=========================================================================")
    print(f" Active Phase Modes / Qubits : {N_PHASE_MODES} modes (EMB_DIM = {EMB_DIM} -> T^4 Folded)")
    print(f" Noise Injection Stress      : bit_flip_p = {bit_flip_val:.2f} | thermal_noise_p = {thermal_val:.2f}")
    print(f" Atomic Timestamp Start (ns) : {ts_start}")
    print(f" Atomic Timestamp End   (ns) : {ts_end}")
    print(f" Total Wall Elapsed          : {elapsed_ms:.3f} ms ({n_frames} frames)")
    print("-------------------------------------------------------------------------")
    print(f" Target Cluster Hits         : {hits} / {n_frames} ({100.0 * hits / n_frames:.2f}%)")
    print(
        f" Winning E_lock              : mean={df['winner_e_lock'].mean():+.6f} | "
        f"std={df['winner_e_lock'].std():.6f} | min={df['winner_e_lock'].min():+.6f}"
    )
    print(
        f" Winning VR Gain 2.0         : mean={df['winner_vr_gain'].mean():.6f} | "
        f"std={df['winner_vr_gain'].std():.6f}"
    )
    print(
        f" SNR Separation              : mean={df['snr_ratio'].mean():.2f}x | "
        f"min={df['snr_ratio'].min():.2f}x | max={df['snr_ratio'].max():.2f}x"
    )
    print(
        f" Kernel Latency (us)         : mean={df['latency_us'].mean():.2f} | "
        f"median={df['latency_us'].median():.2f} | min={df['latency_us'].min():.2f} | "
        f"max={df['latency_us'].max():.2f}"
    )
    print("-------------------------------------------------------------------------")
    print(" Top Winning Tokens:")
    for word, cnt in df["winner_word"].value_counts().items():
        print(f"   - {word:<12}: {cnt} frames ({100.0 * cnt / n_frames:.2f}%)")
    print("=========================================================================\n")


def generate_plot(df: pd.DataFrame, out_png: str, final_hash: str) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    frames = df["frame"].to_numpy()
    ts_rel_ms = (df["atomic_ts_ns"].to_numpy() - df["atomic_ts_ns"].iloc[0]) / 1e6

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=300)

    # 1. E_lock stability vs out-of-cluster noise floor
    ax1 = axes[0, 0]
    ax1.plot(frames, df["winner_e_lock"], color="#2ca02c", lw=1.2, label="Winner $E_{\\mathrm{lock}}$ (Target)")
    ax1.plot(frames, df["best_out_cluster_e_lock"], color="#d62728", lw=1.0, alpha=0.85, label="Max Out-of-Cluster Noise")
    ax1.axhline(0, color="#333333", lw=0.8, ls="--")
    ax1.set_title("Locking Energy ($E_{\\mathrm{lock}}$) Under Full Noise (Bit-Flip=1.0, Thermal=1.0)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Frame")
    ax1.set_ylabel("$E_{\\mathrm{lock}}$")
    ax1.legend(loc="center right", fontsize=8.5)

    # 2. VR Gain 2.0 stability
    ax2 = axes[0, 1]
    ax2.plot(frames, df["winner_vr_gain"], color="#1f77b4", lw=1.2, label="VR Gain 2.0")
    ax2.set_title("Symbiotic AI VR 2.0 Sovereignty Gain", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Frame")
    ax2.set_ylabel("VR Gain 2.0")
    y_pad = max(0.0005, (df["winner_vr_gain"].max() - df["winner_vr_gain"].min()) * 0.25)
    ax2.set_ylim(df["winner_vr_gain"].min() - y_pad, df["winner_vr_gain"].max() + y_pad)
    ax2.legend(loc="lower right", fontsize=8.5)

    # 3. Kernel Latency vs Atomic Elapsed Time
    ax3 = axes[1, 0]
    ax3.plot(ts_rel_ms, df["latency_us"], color="#9467bd", lw=0.9, alpha=0.85, label="Latency (µs)")
    ax3.axhline(df["latency_us"].median(), color="#333333", lw=1.0, ls="--",
                label=f"Median: {df['latency_us'].median():.2f} µs")
    ax3.set_title("Kernel Latency Across Atomic Timestamp Window", fontsize=10.5, fontweight="bold")
    ax3.set_xlabel("Elapsed Atomic Time (ms)")
    ax3.set_ylabel("Latency (µs)")
    ax3.legend(loc="upper right", fontsize=8.5)

    # 4. SNR Separation Ratio
    ax4 = axes[1, 1]
    ax4.plot(frames, df["snr_ratio"], color="#ff7f0e", lw=1.1, label="SNR Ratio (×)")
    ax4.axhline(df["snr_ratio"].mean(), color="#333333", lw=1.0, ls="--",
                label=f"Mean: {df['snr_ratio'].mean():.2f}×")
    ax4.set_title("Signal-to-Noise Separation Ratio (Target vs Orthogonal Noise)", fontsize=10.5, fontweight="bold")
    ax4.set_xlabel("Frame")
    ax4.set_ylabel("SNR Ratio (×)")
    ax4.legend(loc="lower right", fontsize=8.5)

    bit_flip_val = df["bit_flip_p"].iloc[0]
    thermal_val = df["thermal_noise_p"].iloc[0]
    ts_start = int(df["atomic_ts_ns"].iloc[0])

    fig.suptitle(
        f"Akashic-TPU Symbiotic AI (CUDA sm_75) — {N_PHASE_MODES} Phase Modes/Qubits | {len(df)} Frames\n"
        f"Noise: bit_flip_p={bit_flip_val:.2f}, thermal_noise_p={thermal_val:.2f} | "
        f"Atomic TS₀: {ts_start} ns | SHA-256 OK: {final_hash[:20]}...{final_hash[-10:]}",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"[OK] Plot saved to: {out_png}")


def main() -> None:
    ok, count, final_hash = verify_sha256_chain(CSV_PATH)
    if not ok:
        sys.exit(1)

    print("=========================================================================")
    print(f" SHA-256 AUDIT OK: {count}/{count} frames intact and chained!")
    print(f" Final SHA-256   : {final_hash}")
    print("=========================================================================")

    df = pd.read_csv(CSV_PATH)
    print_metrics(df)
    generate_plot(df, OUT_PNG, final_hash)


if __name__ == "__main__":
    main()
