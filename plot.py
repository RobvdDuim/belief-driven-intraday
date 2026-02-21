import numpy as np
import matplotlib.pyplot as plt


class Plotter:

    def plot_global(W, Omega, F, P, system, window=77):
        M = len(P)
        t = np.linspace(0, 24, M)

        fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
        fig.suptitle("Single market realisation: global diagnostics", fontsize=14)

        # (1) Weather
        ax = axes[0]
        ax.plot(t, W, label="Weather")
        ax.set_ylabel("Weather")
        ax.set_title("Weather process")
        ax.grid(alpha=0.3)
        ax.legend()

        # (2) Prices
        ax = axes[1]
        ax.plot(t, P, label="Market price $P$", linewidth=2)
        ax.plot(t, F, label="Fundamental price $F$", linestyle="--")
        ax.plot(t, Omega, label="Imbalance price $\\Omega$", linestyle=":")
        ax.set_ylabel("Price")
        ax.set_title("Prices over the trading window")
        ax.grid(alpha=0.3)
        ax.legend(ncol=3)

        # (3) Excess volatility
        ax = axes[2]
        ax.plot(t, (P - F) ** 2)
        ax.set_ylabel(r"$(P-F)^2$")
        ax.set_title("Excess price volatility relative to fundamentals")
        ax.grid(alpha=0.3)

        # (4) Rolling correlations in levels

        corr_PW = np.full(M, np.nan)

        for i in range(window, M):
            corr_PW[i] = np.corrcoef(P[i-window:i], W[i-window:i])[0, 1]

        ax = axes[3]
        ax.plot(t, corr_PW, label=r"$\mathrm{Corr}(P, W)$", linestyle="-.")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_ylabel("Correlation")
        ax.set_title(f"Rolling correlation price and weather (window = {window})")
        ax.grid(alpha=0.3)
        ax.legend()

        axes[-1].set_xlabel("Time to delivery (hours)")
        axes[-1].set_xlim(0, 24)
        plt.tight_layout(rect=[0, 0, 1, 0.96])

    def plot_subgroup(sg, system, D, W, Omega, F, P, window=77):
        k = sg.k
        M = len(sg.q_bar)
        t = np.linspace(0, 24, M)

        fig, axes = plt.subplots(5, 1, figsize=(10, 12), sharex=True)
        fig.suptitle(f"Single market realisation: subgroup {k} diagnostics", fontsize=14)

        # (1) Inventory
        ax = axes[0]
        for j in range(sg.q_j.shape[0]):
            ax.plot(t, sg.q_j[j], alpha=0.25)
        ax.plot(t, sg.q_bar, linewidth=2.5, label="Average inventory")
        ax.set_ylabel("Inventory")
        ax.set_title("Inventory dynamics")
        ax.grid(alpha=0.3)
        ax.legend()

        # (2) Trading rates
        ax = axes[1]
        ax.plot(t, sg.nu_bar * D, linewidth=2, label="Total trading rate")
        ax.plot(t, sg.alpha_trade * D, linestyle="--", label="Belief-driven trading")
        ax.plot(t, sg.imbalance_trade * D, linestyle=":", label="Imbalance mitigation")
        ax.set_ylabel("Trading rate")
        ax.set_title("Trading activity decomposition")
        ax.grid(alpha=0.3)
        ax.legend()

        # (3) Beliefs + confidence
        ax = axes[2]
        for i, omega in enumerate(system.Omega_states):
            ax.plot(t, sg.pi_t[:, i], label=f"$\\Omega={omega}$")
        ax.plot(
            t,
            np.sum(sg.pi_t**2, axis=1),
            color="black",
            linestyle="--",
            linewidth=2,
            label=r"Confidence $||\pi_t||_2^2$"
        )
        ax.set_ylabel("Probability")
        ax.set_title("Belief dynamics")
        ax.grid(alpha=0.3)
        ax.legend(ncol=2, fontsize=9)

        # (4) Believed vs realised Ω
        ax = axes[3]
        expected_omega = sg.pi_t @ system.Omega_states
        ax.plot(t, expected_omega, label=r"$\mathbb{E}[\Omega_t]$")
        ax.plot(t, Omega, linestyle="--", label=r"True $\Omega_t$")
        ax.set_ylabel("Imbalance price")
        ax.set_title("Believed vs realised imbalance price")
        ax.grid(alpha=0.3)
        ax.legend()

        # (5) Rolling correlation in levels: Corr(P, (E[Ω]-F))
        ax = axes[4]
        belief_drift = (sg.pi_t @ system.Omega_states) - F   # = A_k / kappa_k

        corr = np.full(M, np.nan)
        for i in range(window, M):
            corr[i] = np.corrcoef(P[i-window:i], belief_drift[i-window:i])[0, 1]

        ax.plot(t, corr, label=r"$\mathrm{Corr}(P, D_k)$")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_ylabel("Correlation")
        ax.set_title(r"Rolling correlation in between price $P$ and drift $D_k$")
        ax.grid(alpha=0.3)
        ax.legend()

        axes[-1].set_xlabel("Time to delivery (hours)")
        axes[-1].set_xlim(0, 24)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
