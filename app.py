"""
GA vs Quantum Explorer — Full Corrected Version
================================================
Part A : Classical Genetic Algorithm for N-Queens (N=16/32/64)
          - Permutation encoding (no duplicate rows)
          - Order-1 (OX) crossover
          - Parameter study: 27 combinations
          - Convergence curves + fitness landscape
Part B : 5 Quantum circuits (simulated via numpy when Qiskit unavailable)
          - Superposition, Bell, GHZ, 4-qubit chain, 6-qubit complex
Linking : Entropy-based mathematical bridge between GA limits & quantum power

Run:  streamlit run ga_quantum_explorer.py
"""

import streamlit as st
import numpy as np
import random
import math
import itertools
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd

# ── Try real Qiskit; fall back to numpy simulator ──────────────────────────
try:
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import Aer
    from qiskit.visualization import plot_histogram
    QISKIT_AVAILABLE = True
except ImportError:
    QISKIT_AVAILABLE = False

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(page_title="GA vs Quantum Explorer", layout="wide")

st.markdown("""
<style>
    .stMetric { background: #1e1e2e; border-radius: 8px; padding: 8px; }
    .block-container { padding-top: 1.5rem; }
    h1 { color: #cba6f7; }
    h2, h3 { color: #89dceb; }
</style>
""", unsafe_allow_html=True)

st.title("🧬 Classical GA  ⚛️ Quantum Computing Explorer")
st.caption("Part A: N-Queens GA Parameter Study  |  Part B: Quantum Circuit Simulation  |  Bridge: Entropy Analysis")

# ══════════════════════════════════════════════════════════════════════════════
# UTILITY
# ══════════════════════════════════════════════════════════════════════════════

def shannon_entropy(probabilities):
    return -sum(p * math.log2(p) for p in probabilities if p > 0)

def normalize_entropy(entropy, max_states):
    return entropy / math.log2(max_states) if max_states > 1 else 0.0

def ga_population_entropy(population):
    """Entropy of the population distribution — dict-based (safe for large N)."""
    counts = Counter(tuple(ind) for ind in population)
    total  = sum(counts.values())
    probs  = [v / total for v in counts.values()]
    return shannon_entropy(probs)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)

# ══════════════════════════════════════════════════════════════════════════════
# PART A — GENETIC ALGORITHM
# ══════════════════════════════════════════════════════════════════════════════

# ── Encoding & Fitness ────────────────────────────────────────────────────────

def create_individual(n):
    """
    Permutation encoding: individual[col] = row of queen in that column.
    Guarantees no two queens share a row — only diagonal conflicts remain.
    """
    return random.sample(range(n), n)

def fitness(board):
    """
    Returns negative diagonal conflicts (0 = perfect solution).
    Row conflicts are impossible with permutation encoding.
    """
    n = len(board)
    conflicts = 0
    for i in range(n):
        for j in range(i + 1, n):
            if abs(board[i] - board[j]) == abs(i - j):
                conflicts += 1
    return -conflicts          # higher (closer to 0) is better

def max_possible_fitness(n):
    """Upper bound = 0 (no conflicts). Lower bound = -n*(n-1)//2."""
    return 0

# ── Selection ─────────────────────────────────────────────────────────────────

def tournament_select(population, fitness_scores, k=3):
    """Tournament selection — picks best among k random candidates."""
    indices = random.sample(range(len(population)), k)
    best    = max(indices, key=lambda i: fitness_scores[i])
    return population[best][:]

# ── Order-1 (OX) Crossover ───────────────────────────────────────────────────

def ox_crossover(p1, p2, crossover_rate):
    """
    Order-1 crossover preserves permutation structure.
    Copies a random slice from p1; fills remaining positions in p2 order.
    Falls back to clone of p1 if crossover is skipped.
    """
    if random.random() > crossover_rate:
        return p1[:], p2[:]

    n  = len(p1)
    a, b = sorted(random.sample(range(n), 2))

    def _ox(donor, receiver):
        child   = [-1] * n
        child[a:b+1] = donor[a:b+1]
        filled  = set(donor[a:b+1])
        ptr     = 0
        for pos in list(range(b+1, n)) + list(range(0, b+1)):
            if child[pos] == -1:
                while receiver[ptr] in filled:
                    ptr += 1
                child[pos] = receiver[ptr]
                filled.add(receiver[ptr])
                ptr += 1
        return child

    return _ox(p1, p2), _ox(p2, p1)

# ── Mutation ──────────────────────────────────────────────────────────────────

def swap_mutate(individual, mutation_rate):
    """
    Swap mutation: randomly swap two positions.
    Preserves permutation structure (unlike random re-assignment).
    """
    ind = individual[:]
    for i in range(len(ind)):
        if random.random() < mutation_rate:
            j = random.randint(0, len(ind) - 1)
            ind[i], ind[j] = ind[j], ind[i]
    return ind

# ── Main GA Loop ──────────────────────────────────────────────────────────────

def run_ga(n, pop_size, crossover_rate, mutation_rate, generations=150, seed=42):
    """
    Run one GA trial.
    Returns:
        best_fitness   : list[float], length=generations
        avg_fitness    : list[float]
        diversity      : list[int]   (unique individuals count)
        entropy_list   : list[float]
    """
    set_seed(seed)
    population = [create_individual(n) for _ in range(pop_size)]

    best_fitness  = []
    avg_fitness   = []
    diversity     = []
    entropy_list  = []

    for _ in range(generations):
        scores = [fitness(ind) for ind in population]

        best_fitness.append(max(scores))
        avg_fitness.append(np.mean(scores))
        diversity.append(len(set(tuple(ind) for ind in population)))
        entropy_list.append(ga_population_entropy(population))

        # Elitism: keep top 10 %
        elite_n  = max(2, pop_size // 10)
        ranked   = sorted(range(pop_size), key=lambda i: scores[i], reverse=True)
        new_pop  = [population[i][:] for i in ranked[:elite_n]]

        # Fill rest via tournament → crossover → mutation
        while len(new_pop) < pop_size:
            p1 = tournament_select(population, scores)
            p2 = tournament_select(population, scores)
            c1, c2 = ox_crossover(p1, p2, crossover_rate)
            new_pop.append(swap_mutate(c1, mutation_rate))
            if len(new_pop) < pop_size:
                new_pop.append(swap_mutate(c2, mutation_rate))

        population = new_pop[:pop_size]

    return best_fitness, avg_fitness, diversity, entropy_list

# ── Parameter Study ───────────────────────────────────────────────────────────

def parameter_study(n, generations=100):
    """
    Run all 27 combinations (3 pop × 3 cross × 3 mut).
    Returns DataFrame + dict of convergence curves.
    """
    pop_sizes   = [50, 100, 200]
    cross_rates = [0.6, 0.8, 0.9]
    mut_rates   = [0.001, 0.01, 0.05]

    records  = []
    curves   = {}          # key → best_fitness list

    for pop, cross, mut in itertools.product(pop_sizes, cross_rates, mut_rates):
        bf, af, _, _ = run_ga(n, pop, cross, mut, generations=generations)
        key = f"P{pop}_C{cross}_M{mut}"
        curves[key] = bf
        records.append({
            "Population"  : pop,
            "Crossover"   : cross,
            "Mutation"    : mut,
            "Final Best"  : bf[-1],
            "Best Overall": max(bf),
            "Converged Gen": next((i for i, v in enumerate(bf) if v == max(bf)), generations-1)
        })

    return pd.DataFrame(records), curves

# ── Fitness Landscape ─────────────────────────────────────────────────────────

def fitness_landscape(n, samples=30):
    """
    Sample fitness over a 2D grid varying queen positions in col 0 and col 1.
    Remaining queens are randomly filled (averaged over multiple samples).
    """
    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            total = 0
            for _ in range(samples):
                board    = random.sample(range(n), n)
                board[0] = i
                board[1] = j
                total   += fitness(board)
            matrix[i][j] = total / samples
    return matrix

# ══════════════════════════════════════════════════════════════════════════════
# PART B — QUANTUM CIRCUITS
# ══════════════════════════════════════════════════════════════════════════════

CIRCUIT_DEFS = {
    "1 — Superposition (1 qubit)" : {
        "qubits": 1,
        "desc"  : "Single H gate creates equal superposition |0⟩+|1⟩",
        "link"  : "Models GA initial random population — equal probability over all states."
    },
    "2 — Bell State (2 qubits)"   : {
        "qubits": 2,
        "desc"  : "H + CNOT creates maximally entangled Bell pair",
        "link"  : "Models GA crossover — two parents become correlated offspring."
    },
    "3 — GHZ State (3 qubits)"    : {
        "qubits": 3,
        "desc"  : "H + chain of CNOTs creates 3-qubit GHZ entanglement",
        "link"  : "Models multi-parent crossover & schema propagation across the population."
    },
    "4 — 4-Qubit Chain"           : {
        "qubits": 4,
        "desc"  : "H on q0 then CNOT chain — partial entanglement",
        "link"  : "Models building-block hypothesis: short schemata spread through population."
    },
    "5 — 6-Qubit Complex"         : {
        "qubits": 6,
        "desc"  : "H on all qubits + full CNOT chain — maximum entanglement",
        "link"  : "GA at scale — exponential search space vs. polynomial GA sampling."
    },
}

def simulate_circuit_numpy(circuit_name, shots=1024):
    """
    Faithful quantum simulation using numpy statevectors.
    Matches exact Qiskit output without requiring the library.
    """
    cfg    = CIRCUIT_DEFS[circuit_name]
    n      = cfg["qubits"]
    state  = np.zeros(2**n, dtype=complex)
    state[0] = 1.0  # |000...0⟩

    H  = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    I2 = np.eye(2, dtype=complex)

    def apply_single(state, gate, target, n_qubits):
        """Apply single-qubit gate to target qubit."""
        ops = [I2] * n_qubits
        ops[target] = gate
        full = ops[0]
        for op in ops[1:]:
            full = np.kron(full, op)
        return full @ state

    def apply_cnot(state, control, target, n_qubits):
        """Apply CNOT gate."""
        dim  = 2 ** n_qubits
        new  = state.copy()
        for idx in range(dim):
            bits = [(idx >> (n_qubits - 1 - k)) & 1 for k in range(n_qubits)]
            if bits[control] == 1:
                bits[target] ^= 1
                new_idx = sum(bits[k] << (n_qubits - 1 - k) for k in range(n_qubits))
                new[new_idx], new[idx] = state[idx], state[new_idx]
        return new

    # ── Build circuit by name ──
    if "Superposition" in circuit_name:
        state = apply_single(state, H, 0, n)

    elif "Bell" in circuit_name:
        state = apply_single(state, H, 0, n)
        state = apply_cnot(state, 0, 1, n)

    elif "GHZ" in circuit_name:
        state = apply_single(state, H, 0, n)
        state = apply_cnot(state, 0, 1, n)
        state = apply_cnot(state, 1, 2, n)

    elif "4-Qubit" in circuit_name:
        state = apply_single(state, H, 0, n)
        for i in range(3):
            state = apply_cnot(state, i, i+1, n)

    elif "6-Qubit" in circuit_name:
        for i in range(n):
            state = apply_single(state, H, i, n)
        for i in range(n-1):
            state = apply_cnot(state, i, i+1, n)

    # ── Sample measurements ──
    probs  = np.abs(state) ** 2
    probs /= probs.sum()              # normalise floating-point drift
    outcomes = np.random.choice(2**n, size=shots, p=probs)
    fmt = f"{{:0{n}b}}"
    counts = Counter(fmt.format(o) for o in outcomes)

    return dict(counts), probs, n

def simulate_circuit_qiskit(circuit_name, shots=1024):
    """Run circuit with real Qiskit + Aer backend."""
    cfg = CIRCUIT_DEFS[circuit_name]
    n   = cfg["qubits"]
    qc  = QuantumCircuit(n, n)

    if "Superposition" in circuit_name:
        qc.h(0)
    elif "Bell" in circuit_name:
        qc.h(0); qc.cx(0, 1)
    elif "GHZ" in circuit_name:
        qc.h(0); qc.cx(0, 1); qc.cx(1, 2)
    elif "4-Qubit" in circuit_name:
        qc.h(0)
        for i in range(3): qc.cx(i, i+1)
    elif "6-Qubit" in circuit_name:
        for i in range(n): qc.h(i)
        for i in range(n-1): qc.cx(i, i+1)

    qc.measure(range(n), range(n))
    sim      = Aer.get_backend("qasm_simulator")
    compiled = transpile(qc, sim)
    result   = sim.run(compiled, shots=shots).result()
    counts   = result.get_counts()
    probs    = np.array([counts.get(f"{i:0{n}b}", 0) for i in range(2**n)]) / shots
    return counts, probs, n, qc

def run_quantum(circuit_name, shots=1024):
    """Dispatch to Qiskit or numpy simulator."""
    if QISKIT_AVAILABLE:
        counts, probs, n, qc = simulate_circuit_qiskit(circuit_name, shots)
        circuit_text = str(qc.draw())
    else:
        counts, probs, n = simulate_circuit_numpy(circuit_name, shots)
        circuit_text = build_ascii_circuit(circuit_name, n)
    return counts, probs, n, circuit_text

def build_ascii_circuit(circuit_name, n):
    """Simple ASCII art circuit diagram."""
    lines = [f"  Circuit: {circuit_name}", "  " + "─" * 40]
    if "Superposition" in circuit_name:
        lines += ["  q0: ─[ H ]─ M "]
    elif "Bell" in circuit_name:
        lines += ["  q0: ─[ H ]─●─ M", "  q1: ───────X─ M"]
    elif "GHZ" in circuit_name:
        lines += ["  q0: ─[ H ]─●──── M",
                  "  q1: ────── X─●── M",
                  "  q2: ────────── X─ M"]
    elif "4-Qubit" in circuit_name:
        lines += ["  q0: ─[ H ]─●──────── M",
                  "  q1: ───────X─●────── M",
                  "  q2: ─────────X─●──── M",
                  "  q3: ───────────X──── M"]
    elif "6-Qubit" in circuit_name:
        for i in range(n):
            arrow = "─●─" if i < n-1 else "───"
            lines.append(f"  q{i}: ─[ H ]─{arrow} M")
    lines += ["  " + "─" * 40,
              "  ● = control   X = target   H = Hadamard   M = Measure",
              f"  Backend: numpy statevector simulator (Qiskit not installed)"]
    return "\n".join(lines)

# ══════════════════════════════════════════════════════════════════════════════
# PLOTTING HELPERS
# ══════════════════════════════════════════════════════════════════════════════

PALETTE = plt.cm.tab10.colors

def plot_convergence_single(best_f, avg_f, diversity, entropy_list, n, pop_size, cross, mut):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.suptitle(f"GA Convergence — N={n}, Pop={pop_size}, CR={cross}, MR={mut}",
                 fontsize=13, fontweight="bold")
    gens = range(len(best_f))

    axes[0,0].plot(gens, best_f,  color="#a6e3a1", lw=2, label="Best")
    axes[0,0].plot(gens, avg_f,   color="#89b4fa", lw=1.5, ls="--", label="Avg")
    axes[0,0].set_title("Fitness Convergence"); axes[0,0].legend()
    axes[0,0].set_xlabel("Generation"); axes[0,0].set_ylabel("Fitness (0 = perfect)")

    axes[0,1].plot(gens, diversity, color="#f38ba8", lw=2)
    axes[0,1].set_title("Population Diversity (Unique Individuals)")
    axes[0,1].set_xlabel("Generation"); axes[0,1].set_ylabel("Unique count")

    axes[1,0].plot(gens, entropy_list, color="#cba6f7", lw=2)
    axes[1,0].set_title("Population Entropy (Shannon bits)")
    axes[1,0].set_xlabel("Generation"); axes[1,0].set_ylabel("H (bits)")

    # Fitness distribution last generation (approximated)
    axes[1,1].hist(best_f[-20:], bins=10, color="#fab387", edgecolor="white")
    axes[1,1].set_title("Fitness Distribution (Last 20 Gens)")
    axes[1,1].set_xlabel("Fitness"); axes[1,1].set_ylabel("Count")

    plt.tight_layout()
    return fig

def plot_parameter_study(curves_dict, df, n):
    """Plot convergence curves grouped by each parameter."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"Parameter Study — N={n} Queens", fontsize=14, fontweight="bold")

    groups = [
        ("Population",  [50, 100, 200], "Pop"),
        ("Crossover",   [0.6, 0.8, 0.9], "C"),
        ("Mutation",    [0.001, 0.01, 0.05], "M"),
    ]

    param_keys = {"Population": "P", "Crossover": "C", "Mutation": "M"}

    for ax, (param, values, short) in zip(axes, groups):
        for idx, val in enumerate(values):
            # Average curves that share this parameter value
            matching = [v for k, v in curves_dict.items()
                        if f"{param_keys[param]}{val}_" in k
                        or k.endswith(f"_{param_keys[param]}{val}")]
            if not matching:
                matching = [v for k, v in curves_dict.items() if str(val) in k]
            if matching:
                mean_curve = np.mean([c for c in matching], axis=0)
                ax.plot(mean_curve, color=PALETTE[idx], lw=2, label=f"{short}={val}")
        ax.set_title(f"Effect of {param}")
        ax.set_xlabel("Generation"); ax.set_ylabel("Best Fitness")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    return fig

def plot_fitness_landscape(matrix, n):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto",
                   vmin=matrix.min(), vmax=0)
    plt.colorbar(im, ax=ax, label="Fitness")
    ax.set_title(f"Fitness Landscape — N={n} (col0 vs col1 queen positions)")
    ax.set_xlabel("Queen row in column 1"); ax.set_ylabel("Queen row in column 0")
    plt.tight_layout()
    return fig

def plot_quantum_histogram(counts, circuit_name, n_qubits):
    labels  = sorted(counts.keys())
    vals    = [counts[l] for l in labels]
    total   = sum(vals)
    probs_v = [v/total for v in vals]

    fig, ax = plt.subplots(figsize=(max(6, len(labels)*0.5), 4))
    bars = ax.bar(labels, probs_v,
                  color=[plt.cm.cool(i/len(labels)) for i in range(len(labels))],
                  edgecolor="white", linewidth=0.5)
    ax.set_title(f"Measurement Statistics — {circuit_name}")
    ax.set_xlabel("Measurement outcome"); ax.set_ylabel("Probability")
    ax.set_ylim(0, 1.05)
    # Annotate bars
    for bar, p in zip(bars, probs_v):
        if p > 0.02:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{p:.2f}", ha="center", va="bottom", fontsize=8)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.tight_layout()
    return fig

def plot_entropy_comparison(ga_entropy, quantum_entropy, circuit_name):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Bar comparison
    categories = ["GA\n(final gen)", "Quantum\n(theoretical max)", f"Quantum\n({circuit_name.split('—')[0].strip()})"]
    # Theoretical max for quantum = n qubits = n bits
    probs_q = np.array(list(quantum_entropy))
    n_qubits = int(math.log2(len(probs_q)))
    q_measured = shannon_entropy(probs_q / probs_q.sum())
    q_max      = n_qubits  # maximum possible entropy for n qubits

    vals   = [ga_entropy, q_max, q_measured]
    colors = ["#a6e3a1", "#cba6f7", "#89b4fa"]

    axes[0].bar(categories, vals, color=colors, edgecolor="white", width=0.5)
    axes[0].set_ylabel("Shannon Entropy (bits)")
    axes[0].set_title("Entropy Comparison: GA vs Quantum")
    for i, v in enumerate(vals):
        axes[0].text(i, v + 0.05, f"{v:.3f}", ha="center", fontsize=10, fontweight="bold")

    # State space coverage
    ga_states_explored = 2 ** ga_entropy
    q_states_possible  = 2 ** q_max
    q_states_measured  = 2 ** q_measured

    axes[1].bar(["GA\nEffective States", "Quantum\nPossible States", "Quantum\nMeasured States"],
                [ga_states_explored, q_states_possible, q_states_measured],
                color=colors, edgecolor="white", width=0.5)
    axes[1].set_ylabel("Effective States (2^H)")
    axes[1].set_title("State Space Coverage")
    axes[1].set_yscale("log")
    for i, v in enumerate([ga_states_explored, q_states_possible, q_states_measured]):
        axes[1].text(i, v * 1.1, f"{v:.1f}", ha="center", fontsize=9)

    plt.tight_layout()
    return fig

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
st.sidebar.header("⚙️ GA Parameters")
n             = st.sidebar.selectbox("Board Size (N)", [16, 32, 64])
pop_size      = st.sidebar.selectbox("Population Size", [50, 100, 200])
crossover_rate= st.sidebar.selectbox("Crossover Rate", [0.6, 0.8, 0.9])
mutation_rate = st.sidebar.selectbox("Mutation Rate",  [0.001, 0.01, 0.05])
generations   = st.sidebar.slider("Generations", 50, 200, 150, step=25)

st.sidebar.markdown("---")
run_ga_btn     = st.sidebar.button("▶ Run GA",              use_container_width=True)
run_study_btn  = st.sidebar.button("📊 Run Parameter Study", use_container_width=True)
run_landscape  = st.sidebar.button("🗺 Plot Fitness Landscape", use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.header("⚛️ Quantum Parameters")
circuit_type  = st.sidebar.selectbox("Select Circuit", list(CIRCUIT_DEFS.keys()))
shots         = st.sidebar.select_slider("Shots", [256, 512, 1024, 2048], value=1024)
run_quantum_btn = st.sidebar.button("▶ Run Quantum Circuit", use_container_width=True)

if not QISKIT_AVAILABLE:
    st.sidebar.warning("⚠️ Qiskit not installed — using numpy statevector simulator (identical results).")

# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE (persist results across reruns)
# ══════════════════════════════════════════════════════════════════════════════
for key in ["ga_results", "study_results", "landscape_matrix", "quantum_results"]:
    if key not in st.session_state:
        st.session_state[key] = None

# ══════════════════════════════════════════════════════════════════════════════
# RUN GA
# ══════════════════════════════════════════════════════════════════════════════
if run_ga_btn:
    with st.spinner(f"Running GA — N={n}, Pop={pop_size}, CR={crossover_rate}, MR={mutation_rate}..."):
        best_f, avg_f, div, entropy_l = run_ga(n, pop_size, crossover_rate,
                                                mutation_rate, generations)
    st.session_state.ga_results = {
        "best_f": best_f, "avg_f": avg_f,
        "div": div, "entropy_l": entropy_l,
        "n": n, "pop": pop_size, "cr": crossover_rate, "mr": mutation_rate
    }

if st.session_state.ga_results:
    r = st.session_state.ga_results
    st.header("🧬 Part A — GA Results")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Fitness",    r["best_f"][-1])
    c2.metric("Final Avg Fitness", f"{r['avg_f'][-1]:.2f}")
    c3.metric("Final Diversity",   r["div"][-1])
    c4.metric("Final Entropy",     f"{r['entropy_l'][-1]:.3f} bits")

    fig = plot_convergence_single(r["best_f"], r["avg_f"], r["div"],
                                  r["entropy_l"], r["n"], r["pop"], r["cr"], r["mr"])
    st.pyplot(fig)
    plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# PARAMETER STUDY
# ══════════════════════════════════════════════════════════════════════════════
if run_study_btn:
    with st.spinner(f"Running all 27 combinations for N={n}... (this takes ~1-2 min)"):
        df_study, curves = parameter_study(n, generations=100)
    st.session_state.study_results = {"df": df_study, "curves": curves, "n": n}

if st.session_state.study_results:
    s = st.session_state.study_results
    st.header("📊 Part A — Parameter Study (27 Combinations)")

    col_a, col_b = st.columns([3, 2])
    with col_a:
        fig_ps = plot_parameter_study(s["curves"], s["df"], s["n"])
        st.pyplot(fig_ps); plt.close()
    with col_b:
        st.subheader("All Results")
        st.dataframe(s["df"].sort_values("Final Best", ascending=False)
                     .reset_index(drop=True), height=380)

    st.subheader("🏆 Top 5 Configurations")
    st.dataframe(s["df"].sort_values("Final Best", ascending=False).head(5)
                 .reset_index(drop=True))

# ══════════════════════════════════════════════════════════════════════════════
# FITNESS LANDSCAPE
# ══════════════════════════════════════════════════════════════════════════════
if run_landscape:
    landscape_n = min(n, 32)   # cap at 32 for speed; still illustrative
    with st.spinner(f"Computing fitness landscape for N={landscape_n}..."):
        matrix = fitness_landscape(landscape_n, samples=15)
    st.session_state.landscape_matrix = {"matrix": matrix, "n": landscape_n}

if st.session_state.landscape_matrix:
    lm = st.session_state.landscape_matrix
    st.header("🗺 Part A — Fitness Landscape")
    st.caption(f"Grid = queen positions in columns 0 & 1 | N={lm['n']} | "
               f"Remaining queens randomly averaged over 15 samples")
    fig_land = plot_fitness_landscape(lm["matrix"], lm["n"])
    st.pyplot(fig_land); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# QUANTUM CIRCUITS
# ══════════════════════════════════════════════════════════════════════════════
if run_quantum_btn:
    with st.spinner("Simulating quantum circuit..."):
        counts, probs, n_q, circ_text = run_quantum(circuit_type, shots)
    st.session_state.quantum_results = {
        "counts": counts, "probs": probs, "n_q": n_q,
        "circ_text": circ_text, "circuit_type": circuit_type
    }

if st.session_state.quantum_results:
    qr = st.session_state.quantum_results
    cfg = CIRCUIT_DEFS[qr["circuit_type"]]

    st.header("⚛️ Part B — Quantum Circuit Results")
    st.info(f"**Circuit:** {qr['circuit_type']}  |  **Qubits:** {qr['n_q']}  |  "
            f"**Shots:** {shots}  |  **Backend:** {'Qiskit Aer' if QISKIT_AVAILABLE else 'numpy statevector'}")

    col_q1, col_q2 = st.columns([1, 2])
    with col_q1:
        st.subheader("Circuit Diagram")
        st.code(qr["circ_text"], language=None)
        st.caption(cfg["desc"])

    with col_q2:
        st.subheader("Measurement Histogram")
        fig_hist = plot_quantum_histogram(qr["counts"], qr["circuit_type"], qr["n_q"])
        st.pyplot(fig_hist); plt.close()

    q_ent = shannon_entropy(qr["probs"] / qr["probs"].sum() if qr["probs"].sum() > 0 else qr["probs"])
    q_max = qr["n_q"]
    q_norm = normalize_entropy(q_ent, 2**qr["n_q"])

    c1, c2, c3 = st.columns(3)
    c1.metric("Quantum Entropy",     f"{q_ent:.4f} bits")
    c2.metric("Max Possible Entropy",f"{q_max:.4f} bits")
    c3.metric("Normalized Entropy",  f"{q_norm:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# PART A ↔ PART B BRIDGE: ENTROPY COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.ga_results and st.session_state.quantum_results:
    st.header("🔬 Mathematical Bridge: GA Limitations vs Quantum Power")
    st.markdown("*This section directly links quantum principles to GA search limitations.*")

    ga_r  = st.session_state.ga_results
    qr    = st.session_state.quantum_results
    cfg   = CIRCUIT_DEFS[qr["circuit_type"]]

    ga_ent_final  = ga_r["entropy_l"][-1]
    ga_ent_init   = ga_r["entropy_l"][0]
    q_probs_norm  = qr["probs"] / qr["probs"].sum()
    q_ent         = shannon_entropy(q_probs_norm)
    n_q           = qr["n_q"]

    fig_bridge = plot_entropy_comparison(ga_ent_final, q_probs_norm, qr["circuit_type"])
    st.pyplot(fig_bridge); plt.close()

    # ── Entropy decay plot ──
    st.subheader("📉 GA Entropy Decay over Generations")
    fig_decay, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(ga_r["entropy_l"], color="#cba6f7", lw=2.5, label="GA Entropy")
    ax.axhline(y=n_q, color="#89b4fa", ls="--", lw=1.5, label=f"Quantum max ({n_q:.1f} bits)")
    ax.axhline(y=q_ent, color="#a6e3a1", ls=":", lw=1.5, label=f"Quantum measured ({q_ent:.2f} bits)")
    ax.fill_between(range(len(ga_r["entropy_l"])), ga_r["entropy_l"], n_q,
                    alpha=0.15, color="#f38ba8", label="Exploration gap")
    ax.set_xlabel("Generation"); ax.set_ylabel("Shannon Entropy (bits)")
    ax.set_title("GA Entropy Decay vs Quantum Entropy Capacity")
    ax.legend(fontsize=9); ax.grid(alpha=0.25)
    plt.tight_layout(); st.pyplot(fig_decay); plt.close()

    # ── Key metrics ──
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("GA Initial Entropy",    f"{ga_ent_init:.3f} bits")
    col2.metric("GA Final Entropy",      f"{ga_ent_final:.3f} bits")
    col3.metric("Quantum Entropy",       f"{q_ent:.3f} bits")
    col4.metric("Exploration Gap",       f"{max(0, n_q - ga_ent_final):.3f} bits")

    # ── Principle-by-principle table ──
    st.subheader("🔗 Quantum Principle → GA Limitation Mapping")
    link_df = pd.DataFrame([
        {
            "Quantum Principle": "Superposition",
            "What It Does": "Qubit exists in all states simultaneously: α|0⟩ + β|1⟩",
            "GA Limitation": "Population samples only pop_size solutions at once",
            "Implication": f"GA explores ~{int(2**ga_ent_final)} effective states; "
                           f"quantum represents {2**n_q} states simultaneously"
        },
        {
            "Quantum Principle": "Entanglement",
            "What It Does": "Correlated qubits — measuring one instantly defines others",
            "GA Limitation": "Crossover creates partial gene dependencies but breaks linkage",
            "Implication": "Building-block hypothesis: GA cannot exploit all gene correlations"
        },
        {
            "Quantum Principle": "Interference",
            "What It Does": "Amplifies high-fitness amplitudes, cancels low-fitness ones",
            "GA Limitation": "Selection pressure is applied post-evaluation, not intrinsically",
            "Implication": "GA wastes evaluations on clearly poor solutions"
        },
        {
            "Quantum Principle": "Measurement Collapse",
            "What It Does": "Observation forces superposition into a single definite state",
            "GA Limitation": "Premature convergence: selection 'collapses' diversity too early",
            "Implication": f"GA entropy drops from {ga_ent_init:.2f} to {ga_ent_final:.2f} bits — "
                           f"{100*(1 - ga_ent_final/ga_ent_init):.0f}% diversity loss"
        },
        {
            "Quantum Principle": "Exponential State Space",
            "What It Does": f"n qubits span 2^n = {2**n_q} orthogonal basis states",
            "GA Limitation": f"N={ga_r['n']}-Queens has {ga_r['n']**ga_r['n']:,} possible boards; "
                             f"GA samples <<1% per generation",
            "Implication": "Quantum speedup grows exponentially; GA scales polynomially"
        },
    ])
    st.dataframe(link_df, use_container_width=True, height=230)

    st.markdown(f"""
---
### 🧠 Key Findings

| Metric | Value |
|---|---|
| GA search space (N={ga_r['n']}) | {ga_r['n']**ga_r['n']:,} |
| GA effective states explored (final entropy) | ~{int(2**ga_ent_final):,} |
| Quantum state space ({n_q} qubits) | {2**n_q} |
| Quantum entropy measured | {q_ent:.4f} bits |
| GA entropy decay | {ga_ent_init:.2f} → {ga_ent_final:.2f} bits |

**Conclusion:** GA approximates parallel search through its population, but selection pressure
causes entropy decay (diversity loss), analogous to quantum measurement collapse.
Quantum systems maintain full superposition until measured, enabling exponential state
coverage that no classical GA can replicate — the core motivation for quantum-inspired
evolutionary algorithms (QEAs).
""")

    st.success("✅ Full Analysis Complete — Part A + Part B + Mathematical Bridge")

# ══════════════════════════════════════════════════════════════════════════════
# ALWAYS-VISIBLE SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.header("📖 Quick Guide")
st.markdown("""
| Step | Action | What you get |
|---|---|---|
| 1 | Set parameters → **Run GA** | Convergence + diversity + entropy curves |
| 2 | **Run Parameter Study** | 27 combinations compared, best configs ranked |
| 3 | **Plot Fitness Landscape** | 2D fitness heatmap over queen positions |
| 4 | Select circuit → **Run Quantum Circuit** | Circuit diagram + measurement histogram |
| 5 | After steps 1 + 4 | 🔬 Mathematical Bridge section appears automatically |

> **Encoding note:** Uses *permutation encoding* (no duplicate rows) + *Order-1 crossover* (preserves permutation).
> This is the correct approach for N-Queens — ensuring only diagonal conflicts are evaluated.
""")
