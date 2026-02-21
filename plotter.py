# plotter.py
import argparse
import numpy as np
import matplotlib.pyplot as plt

from data import Data



# Base


class PlotBase:
    name = "base"

    def __init__(self):
        self.data = Data("runs.sqlite")

    def entries(self, tag):
        return self.data.get_entries(tag)

    def make(self, tag, args):
        raise NotImplementedError




class PlotNuVolatility(PlotBase):
    name = "nu_vol"

    def make(self, tag, args):
        entries = self.entries(tag)

        # collect nu_bar for all runs
        nu_all = []
        for e in entries:
            res = e["system"]["results"]
            nu_bar = np.asarray(res["nu_bar"], dtype=float)  # shape K x M\
            nu_all.append(nu_bar)

        # shape: N_sim x K x M
        nu_all = np.asarray(nu_all, dtype=float)

        # E[nu^2] over simulations
        nu2_mean = np.mean(nu_all ** 2, axis=0)  # shape K x M

        K, M = nu2_mean.shape
        time_hours = np.linspace(0, 24, M)

        plt.figure()
        for k in range(K):
            plt.plot(time_hours, nu2_mean[k], label=f"subgroup {k}")

        plt.xlabel("time (hours)")
        plt.ylabel(r"$\mathbb{E}[\nu_{t}^2]$")
        plt.title(f"Trading rate volatility")
        plt.show()


class PlotPriceRealisations(PlotBase):
    name = "price_realisations"

    def make(self, tag, args):
        from scipy import stats

        entries = self.entries(tag)

        finals = []
        avgs = []
        mins = []
        maxs = []

        for e in entries:
            price = np.asarray(e["system"]["results"]["price"], dtype=float)
            finals.append(price[-1])
            avgs.append(price.mean())
            mins.append(price.min())
            maxs.append(price.max())

        finals = np.asarray(finals, dtype=float)
        avgs   = np.asarray(avgs, dtype=float)
        mins   = np.asarray(mins, dtype=float)
        maxs   = np.asarray(maxs, dtype=float)

        
        # Ordered realisation plot high -> low
        idx = np.argsort(finals)[::-1]
        finals_s = finals[idx]
        avgs_s   = avgs[idx]
        mins_s   = mins[idx]
        maxs_s   = maxs[idx]

        x = np.arange(len(finals_s))

        plt.figure()
        plt.vlines(x, mins_s, maxs_s, alpha=0.25, label="min–max range")
        plt.plot(x, finals_s, label="final price")
        plt.plot(x, avgs_s, label="average price")
        plt.title(f"Ordered realised prices")
        plt.xlabel("simulation index (sorted by final price)")
        plt.ylabel("price")
        plt.legend()
        plt.show()

       
        # 2) QQ plots versus a Normal reference
        plt.figure()
        stats.probplot(finals, dist="norm", plot=plt)
        plt.title(f"QQ plot: final price vs Normal ()")
        plt.show()

        plt.figure()
        stats.probplot(avgs, dist="norm", plot=plt)
        plt.title(f"QQ plot: average price vs Normal ()")
        plt.show()



class PlotBeliefPriceCorrelation(PlotBase):
    name = "belief_price_corr"

    def make(self, tag, args):
        entries = self.entries(tag)
        k = int(args.k)
        n_bins = 12

        # store: per-bin lists across simulations
        corrs = [[] for _ in range(n_bins)]
        belief_conf_all = [[] for _ in range(n_bins)]
        belief_drift_all = [[] for _ in range(n_bins)]

        for e in entries:
            res = e["system"]["results"]
            sys_params = e["system"]["params"]["system"]
            kappa = float(sys_params["kappa_global"])

            
            price = np.asarray(res["price"], dtype=float)
            F = np.asarray(res["fundamental"], dtype=float)
            pi_t = np.asarray(res["subgroups"][str(k)]["pi_t"], dtype=float)
            Omega = np.asarray(sys_params["Omega_states"], dtype=float)
            
            N = len(price)

            edges = np.linspace(0, N, n_bins + 1).astype(int)

            
            # confidence per time step L2-norm
            conf_ts = np.sum(pi_t**2, axis=1)

            # drift per time step (length ~ M)
            expected_omega = pi_t @ Omega
            drift_ts = kappa * (expected_omega - F)


            # align belief series
            if len(conf_ts) == N + 1:
                conf_ts = conf_ts[1:]
            else:
                conf_ts = conf_ts[:N]

            if len(drift_ts) == N + 1:
                drift_ts = drift_ts[1:]
            else:
                drift_ts = drift_ts[:N]

            # --- per-bin summaries ---
            for b in range(n_bins):
                a = edges[b]
                c = edges[b + 1]

                x = drift_ts[a:c]
                y = price[a:c]

                corr = np.corrcoef(x, y)[0, 1]
                corrs[b].append(corr)

                belief_conf_all[b].append(np.mean(conf_ts[a:c]))
                belief_drift_all[b].append(np.mean(drift_ts[a:c]))

        belief_metrics = {
            "Belief confidence": belief_conf_all,   # list-of-lists by bin
            # "Believed drift": belief_drift_all,     # list-of-lists by bin
        }

        # time labels
        bin_hours = []
        for b in range(n_bins):
            h0 = 24 * (b / n_bins)
            h1 = 24 * ((b + 1) / n_bins)
            bin_hours.append((h0, h1))

        # Plot: one figure per metric-
        for metric_name, metric_bins in belief_metrics.items():
            plt.figure()

            for b in range(n_bins):
                y = np.asarray(corrs[b], dtype=float)                 # per sim
                metric = np.asarray(metric_bins[b], dtype=float)           # per sim (same indexing)


                q_low, q_high = np.quantile(metric, [0.33, 0.66])
                q_high = .6
                q_low = .4
                
                low = metric <= q_low
                mid = (metric > q_low) & (metric <= q_high)
                high = metric > q_high

                x = np.full(y.shape, b, dtype=float)
                
                plt.scatter(x[low],  y[low],  s=15, alpha=0.6, label=f"low confidence < {q_low:.2f}"  if b == 0 else None, color="red")
                plt.scatter(x[mid],  y[mid],  s=15, alpha=0.6, label=f"mid confidence ({q_low:.2f}, {q_high:.2f}]"  if b == 0 else None, color="orange")
                plt.scatter(x[high], y[high], s=15, alpha=0.6, label=f"high confidence > {q_high:.2f}" if b == 0 else None, color="green")

                plt.scatter(b, np.mean(y[low]), s=120, color="red", marker="o", alpha=1.0)
                plt.scatter(b, np.mean(y[mid]), s=120, color="orange", marker="o", alpha=1.0)
                plt.scatter(b, np.mean(y[high]), s=120, color="green", marker="o", alpha=1.0)
                plt.scatter(b, np.mean(y), s=120, color="black", marker="o", alpha=1.0)
                
            
            plt.xticks(range(n_bins), [f"{int(h0)}–{int(h1)}h" for (h0, h1) in bin_hours])
            plt.xlabel("time bin")
            plt.ylabel("corr(believed drift, price) within bin")
            plt.title(f"{metric_name}: binned correlation across realisations (, bins={n_bins})")
            plt.legend()
            plt.show()

class PlotDWDP_Feron(PlotBase):
    name = "feron"

    def make(self, tag, args):
        entries = self.entries(tag)

        # ---- parameters you care about ----
        t_sample = int(args.t_sample)   # window length 
        
        
        lag = int(args.lag)             # shift between windows

        dW_list = []
        dP_list = []

        for e in entries:
            res = e["system"]["results"]
            sys_params = e["system"]["params"]["system"]
            M = int(sys_params["M"])

            W = np.asarray(res["weather"], dtype=float)
            P = np.asarray(res["price"], dtype=float)

            # Check bound lengths
            max_t = min(len(W) - t_sample, len(P) - (lag + t_sample))
            if max_t <= 0:
                continue # final time too short for increments

            # increments for all valid t 
            dWk = W[t_sample:t_sample + max_t] - W[:max_t]  
            dPk = P[lag + t_sample:lag + t_sample + max_t] - P[lag:lag + max_t]  

            dW_list.append(dWk)
            dP_list.append(dPk)

            

            # stack
            dW_mat = np.vstack(dW_list)
            dP_mat = np.vstack(dP_list)

            Nsim, T = dW_mat.shape

            # Féron estimator (cross-sectional) at each t
            rho = np.full(T, np.nan)
            for t in range(T):
                x = dW_mat[:, t]
                y = dP_mat[:, t]

                sx = np.std(x) # sample std
                sy = np.std(y) 
                if sx == 0 or sy == 0:
                    continue # leave rho[t] as nan

                rho[t] = np.corrcoef(x, y)[0, 1] # correlation

            # ---- reverse for time-to-delivery ----
            rho_plot = rho[::-1]

            # time-to-delivery axis
            tau = 24 * np.arange(T) / T

            plt.figure()
            plt.plot(tau, rho_plot,
                     label=rf"corr($dW_t$, $dP_t+1$)")

            plt.axhline(0, color="black", linewidth=0.5)

            plt.xlabel("Time to delivery (hours)")
            plt.ylabel("Cross-sectional correlation")
            plt.title(f"dW–dP cross-sectional sliding window correlation")

            plt.xlim(0, 24)
            plt.gca().invert_yaxis()

            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.show()
class PlotDWDP_GermanComparison(PlotBase):
    name = "german_comparison"

    def make(self, tag, args):
        entries = self.entries(tag)

        t_sample = int(args.t_sample)  # window length
        lag = int(args.lag)            # shift between W-window start and P-window start

        dW_list = []
        dP_list = []

        for e in entries:
            res = e["system"]["results"]

            W = np.asarray(res["weather"], dtype=float)
            P = np.asarray(res["price"], dtype=float)

            # last start index t must satisfy:
            # W[t + t_sample] exists and P[t + lag + t_sample] exists
            max_t = min(len(W) - t_sample, len(P) - (lag + t_sample))
            if max_t <= 0:
                continue

            # NON-overlapping window starts: 0, t_sample, 2*t_sample, ...
            starts = np.arange(0, max_t, t_sample)
            
            # increments only at those starts
            dWk = W[starts + t_sample] - W[starts]
            dPk = P[starts + lag + t_sample] - P[starts + lag]

            dW_list.append(dWk)
            dP_list.append(dPk)

        
        # stack 
        dW_mat = np.vstack(dW_list)
        dP_mat = np.vstack(dP_list)

        Nsim, Nwin = dW_mat.shape

        # cross-sectional correlation per window index
        rho = np.full(Nwin, np.nan)
        for j in range(Nwin):
            x = dW_mat[:, j]
            y = dP_mat[:, j]

            sx = np.std(x)
            sy = np.std(y)
            if sx == 0 or sy == 0:
                continue

            rho[j] = np.corrcoef(x, y)[0, 1]

        tau = 24 * np.arange(Nwin) / Nwin

        rho_plot = rho[::-1]
        tau = 24 * np.arange(Nwin) / Nwin

        plt.figure()
        plt.plot(tau, rho_plot,
                    label=rf"corr($dW_t$, $dP_t+1$)")

        plt.axhline(0, color="black", linewidth=0.5)

        plt.xlabel("Time to delivery (hours)")
        plt.ylabel("Cross-sectional correlation")
        plt.title(f"Non-overlapping dW–dP cross-sectional correlation")
        plt.xlim(0, 24)
        plt.gca().invert_yaxis()

        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.show()



class PlotBeliefFeronAlphaRatio(PlotBase):
    name = "belief_alpha_ratio"

    def make(self, tag, args):
        entries = self.entries(tag)

        t_sample = int(args.t_sample)
        lag = int(args.lag)

        dW_list = []
        dP_list = []
        belief_vals = []

        for e in entries:
            res = e["system"]["results"]
            sub = res["subgroups"]["0"]  # subgroup index as before

            W = np.asarray(res["weather"], dtype=float)
            P = np.asarray(res["price"], dtype=float)

            

            alpha = np.asarray(sub["alpha_trade"], dtype=float)
            imb   = np.asarray(sub["imbalance_trade"], dtype=float)

            # --- run-level belief intensity ---
            denom = alpha + imb
            mask = denom > 0
            ratio_sq = np.zeros_like(denom)
            ratio_sq[mask] = (alpha[mask] / denom[mask])**2
            belief_val = np.sum(ratio_sq)

            max_t = min(len(W) - t_sample,
                        len(P) - (lag + t_sample))
            if max_t <= 0:
                continue

            # # GERMAN comparison: NON-overlapping window starts
            # starts = np.arange(0, max_t, t_sample)
            # if starts.size == 0:
            #     continue

            # sliding-window increments
            dWk = W[t_sample:t_sample + max_t] - W[:max_t]
            dPk = P[lag + t_sample:lag + t_sample + max_t] - P[lag:lag + max_t]

            # dWk = W[starts + t_sample] - W[starts]
            # dPk = P[starts + lag + t_sample] - P[starts + lag]

            dW_list.append(dWk)
            dP_list.append(dPk)
            belief_vals.append(belief_val)

        dW_mat = np.vstack(dW_list)
        dP_mat = np.vstack(dP_list)
        belief_vals = np.asarray(belief_vals)

        Nsim, Nwin = dW_mat.shape

        q1, q2 = np.quantile(belief_vals, [0.33, 0.66])
        low  = belief_vals <= q1
        mid  = (belief_vals > q1) & (belief_vals <= q2)
        high = belief_vals > q2

        rho_low  = np.full(Nwin, np.nan)
        rho_mid  = np.full(Nwin, np.nan)
        rho_high = np.full(Nwin, np.nan)

        def corr(mask, t):
            if mask.sum() < 2:
                return np.nan
            x = dW_mat[mask, t]
            y = dP_mat[mask, t]
            if np.std(x) == 0 or np.std(y) == 0:
                return np.nan
            return np.corrcoef(x, y)[0, 1]

        for t in range(Nwin):
            rho_low[t]  = corr(low, t)
            rho_mid[t]  = corr(mid, t)
            rho_high[t] = corr(high, t)

        rho_low  = rho_low[::-1]
        rho_mid  = rho_mid[::-1]
        rho_high = rho_high[::-1]

        tau = 24 * np.arange(Nwin) / Nwin

        plt.figure()
        plt.plot(tau, rho_low,  label="low belief",  color="red")
        plt.plot(tau, rho_mid,  label="mid belief",  color="orange")
        plt.plot(tau, rho_high, label="high belief", color="green")

        plt.axhline(0, color="black", linewidth=0.5)

        plt.xlabel("Time to delivery (hours)")
        plt.ylabel("Cross-sectional correlation")
        plt.title(f"Price-forecast correlation by belief intensity")

        plt.xlim(0, 24)
        plt.gca().invert_yaxis()

        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.show()

# Registry + CLI



PLOTS = {
    # "regime_scatter": PlotRegimeScatter,
    "nu_vol": PlotNuVolatility,
    "price_realisations": PlotPriceRealisations,
    "belief_price_corr": PlotBeliefPriceCorrelation,
    "feron": PlotDWDP_Feron,
    "german_comparison": PlotDWDP_GermanComparison,
    "belief_alpha_ratio": PlotBeliefFeronAlphaRatio,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("plotmethod", choices=PLOTS.keys())
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--k", default="0")
    ap.add_argument("--t_sample", default="50")
    ap.add_argument("--lag", default="1")

    args = ap.parse_args()

    plotter = PLOTS[args.plotmethod]()
    plotter.make(args.tag, args)


if __name__ == "__main__":
    main()
