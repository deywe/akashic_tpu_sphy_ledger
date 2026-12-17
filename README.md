
# Akashic-TPU: Deterministic Systolic Phase Array with VR 2.0 Hilbert Condensation

Official forensic proof and benchmark repository for **Akashic-TPU** — a deterministic, weight-stationary systolic phase array designed to eliminate numerical and temporal phase drift in edge inference using the **SPHY** (Symbiotic Phase Harmonics) resonant coupling operator **$S(\phi)$**.

---

## 📌 Overview & Mathematical Formalism (Black-Box Interface)

Conventional Tensor Processing Units (TPUs) rely on dense GEMM pipelines and stochastic `softmax` normalization, creating high memory footprints (~262 MB for a $4096 \times 32,000$ `BF16` output head) and exposing sequential inference to floating-point activation drift.

**Akashic-TPU** replaces linear scalar MAC cells with resonant Phase-Accumulate (**PAC**) cells mapped onto a compact toroidal manifold ($T^4$, **512 KB** in `FP32`). To preserve industrial IP while enabling full black-box verification, the engine is formalized through its observable boundary operators:

1. **Resonant Drift-Suppression Operator $S(\phi)$:**

```math
\Theta^{*} = \mathcal{C}_{\mathrm{VR}}\!\left(\Theta_{\mathrm{in}};\, S(\phi),\, \mathcal{K}_{\mathrm{priv}}\right), \qquad S(\phi) : \mathbb{S}^1 \times \mathcal{M}_{\mathrm{VR}} \longrightarrow [0, 1]
```

Contracts phase deviations toward the Hilbert condensation axis $\Psi$, bounding the global order parameter $R_{\mathrm{GHZ}}(\Theta^{*}) \ge 0.9985$.

2. **Systolic Phase-Accumulate (PAC) Projection:**

```math
\mathcal{P}_{r,v}(\theta_r^{*}, \mathbf{\Phi}_v) = \Gamma_{\mathrm{VR}}\!\left(\theta_r^{*}, \mathbf{\Phi}_v;\, S(\phi)\right) \cdot \cos\!\left(\theta_r^{*} - \phi_v\right)
```

3. **Deterministic Geodesic Collapse (Zero Softmax):**

```math
v^{*} = \underset{v \in \{0,\dots,V-1\}}{\arg\max}\; E_{\mathrm{lock}}(v)
```

4. **Chained SHA-256 Forensic Ledger:**

```math
H_n = \mathrm{SHA\text{-}256}\!\left(H_{n-1} \;\|\; \mathrm{payload}_n\right), \quad H_{-1} = 0^{64}
```

## ⚡ Experimental Benchmarks ($64 \times 32,000$ Grid | $2.05\text{ M PACs}$)

Tested locally on an 8-thread x86_64 CPU and an entry-level **NVIDIA GeForce GTX 1650 (`sm_75`)**:

| Backend | Latency (ms) | Throughput (GPAC/s) | $R_{\mathrm{GHZ}}$ | $\mathrm{VR\_Gain}$ | $\Psi$ (rad) | $E_{\mathrm{lock}}$ | Speedup vs. 1T |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C99 Single-Thread** | `66.843` | `0.031` | `0.021609`* | `0.981918` | `-0.0378` | `0.028601`* | `1.0×` |
| **C99 OpenMP (8T)** | `9.148` | `0.224` | `0.999055` | `0.999682` | `-0.0003` | `0.998738` | `7.3×` |
| **CUDA (`sm_75`)** | **`0.0511`** | **`40.079`** | **`0.999055`** | **`0.999682`** | **`-0.0002`** | **`0.998737`** | **`1,308×`** |

*\*Baseline run prior to enabling the VR 2.0 Hilbert condensation stage.*

> **Note on Determinism & Cross-Backend Parity:** Both OpenMP (`-ffast-math`) and CUDA (`-use_fast_math`) exhibit 100% intra-backend determinism and match to within $10^{-6}$ in $E_{\mathrm{lock}}$. Disabling fast-math approximations or extending the tie-breaker across the full $T^4$ coordinates $(\phi_1, \phi_2, \phi_3)$ yields strict bit-exact cross-backend token parity.

---

## 📂 Repository Structure

```text
akashic_tpu_sphy_ledger/
├── docs/                                # Paper assets, LaTeX source & telemetry figures
├── akashic_tpu_sphy_dataset.csv         # Chained SHA-256 forensic inference dataset (100 frames)
├── audit_and_plot_akashic_tpu.py        # Forensic SHA-256 auditor & plotter (Portuguese)
├── audit_and_plot_akashic_tpu_ang.py    # Forensic SHA-256 auditor & plotter (English)
└── README.md                            # Project documentation & benchmarks


## 📂 Repository Structure

```text
akashic_tpu_sphy_ledger/
├── docs/                                # Paper assets, LaTeX source & telemetry figures
├── akashic_tpu_sphy_dataset.csv         # Chained SHA-256 forensic inference dataset (100 frames)
├── audit_and_plot_akashic_tpu.py        # Forensic SHA-256 auditor & plotter (Portuguese)
├── audit_and_plot_akashic_tpu_ang.py    # Forensic SHA-256 auditor & plotter (English)
└── README.md                            # Project documentation & benchmarks
```

---

## 🛠️ Requirements & How to Run the Audit

### Prerequisites
* **Python 3.9+**
* `pandas`
* `matplotlib`

Install dependencies:
```bash
pip install pandas matplotlib
```

### Verify the SHA-256 Chain & Generate Telemetry Plots

**Clone the repository:**
```bash
git clone [https://github.com/deywe/akashic_tpu_sphy_ledger.git](https://github.com/deywe/akashic_tpu_sphy_ledger.git)
cd akashic_tpu_sphy_ledger
```

**Run the English auditor & plot generator:**
```bash
python3 audit_and_plot_akashic_tpu_ang.py
```

**Or run the Portuguese version:**
```bash
python3 audit_and_plot_akashic_tpu.py
```

Both scripts will:
1. Validate every frame's `prev_sha256` and `sha256_hash` from the genesis hash (`0` × 64) to the final root hash.
2. Print summary statistics (`mean`, `median`, `std`, `min`, `max`) for latency, throughput (`GPAC/s`), $R_{\mathrm{GHZ}}$, $\mathrm{VR\_Gain}$, $\Psi$, and $E_{\mathrm{lock}}$.
3. Export a 300 DPI 2×2 telemetry dashboard figure for publication.

---

## ✍️ Author & Affiliation

**Deywe Okabe**  
Founder & Researcher — **Harpia Quantum** / **Black Swan Research**  
Belém, Pará, Brazil  
Repository: [https://github.com/deywe/akashic_tpu_sphy_ledger](https://github.com/deywe/akashic_tpu_sphy_ledger)

