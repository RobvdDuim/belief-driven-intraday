# engine.py
import numpy as np

from data import Data
from simulation import SimulationProcesses


class SimulationInstance:
    """
    You create an instance with:
      - tag
      - N_sim
      - store_individual
      - build(): returns a fresh (system, subgroups) each run
    """

    def __init__(self, tag, N_sim, store_individual=False, base_seed=0):
        self.tag = tag
        self.N_sim = int(N_sim)
        self.store_individual = bool(store_individual)
        self.base_seed = int(base_seed)

    def build(self):
        """
          - system
          - subgroups is added to system,
        """
        raise NotImplementedError

    def run_one(self, seed, sigma_W):
        np.random.seed(int(seed))

        system, subgroups = self.build(sigma_W)

        # Pull parameters from the system instance (already exists in your code)
        M = system.M
        T = system.T
        D = T / M

        # Exogenous processes
        weather = SimulationProcesses.simulate_weather(M=M, D=D, sigma_W=sigma_W)

        omega, _ = SimulationProcesses.simulate_imbalance_price(
            W=weather,
            M=M,
            D=D,
            pi0_Omega=system.pi0_Omega,
            Omega_states=system.Omega_states,
            system=system,
            transition_rate=system.rate,
            PD_cache={},
        )

        f = SimulationProcesses.simulate_F(
            M=M,
            D=D,
            Omega=omega,
            F_0=system.F_0,
            kappa=system.kappa,
            sigma=system.sigma_price,
        )
        N_per_k = np.array([sg.N_k for sg in subgroups], dtype=int)

        # Core market simulation (assume plotting is removed internally)
        f_out, nu_bar, q_bar, P = system.run_simulation(
            weather=weather,
            imbalance_price=omega,
            f=f,
            lam=system.lam,
            N_per_k=N_per_k,
        )

        # Store everything in ONE dict (goes into DB 'system' column)
        out = {
            "seed": int(seed),
            "store_individual": bool(self.store_individual),
            "params": {
                # you said "important variables already in system"
                # so store minimal param snapshot from system + subgroups
                "system": {
                    "T": float(system.T),
                    "M": int(system.M),
                    "K": int(system.K),
                    "lam": float(system.lam),
                    "transition_rate": float(system.rate),
                    "sigma_W": float(sigma_W),
                    "sigma_price": float(system.sigma_price),
                    "kappa_global": float(system.kappa),
                    "F_0": float(system.F_0),
                    "n_paths": int(system.n_paths),
                    "Omega_states": np.asarray(system.Omega_states).tolist(),
                    "pi0_Omega": np.asarray(system.pi0_Omega).tolist(),
                    "pi0_Omega_Q": np.asarray(system.pi0_Omega_Q).tolist(),
                },
                "subgroups": [
                    {
                        "k": int(sg.k),
                        "N_k": int(sg.N_k),
                        "a_k": float(sg.a_k),
                        "phi_k": float(sg.phi_k),
                        "Psi_k": float(sg.Psi_k),
                        "kappa": float(sg.kappa),
                        "sigma_j": float(sg.sigma_j),
                        "mean_init": float(sg.mean_init),
                        "std_init": float(sg.std_init),
                        "Omega_states": np.asarray(sg.Omega_states).tolist(),
                        "pi0_Omega": np.asarray(sg.pi0_Omega).tolist(),
                    }
                    for sg in subgroups
                ],
            },
            "results": {
                "weather": np.asarray(weather).tolist(),
                "omega": np.asarray(omega).tolist(),
                "fundamental": np.asarray(f_out).tolist(),
                "price": np.asarray(P).tolist(),
                "nu_bar": np.asarray(nu_bar).tolist(),
                "q_bar": np.asarray(q_bar).tolist(),
                "subgroups": {
                    str(sg.k): {
                        "pi_t": np.asarray(sg.pi_t).tolist(),
                        "nu_bar": np.asarray(sg.nu_bar).tolist(),
                        "q_bar": np.asarray(sg.q_bar).tolist(),
                        "alpha_trade": np.asarray(sg.alpha_trade).tolist(),
                        "imbalance_trade": np.asarray(sg.imbalance_trade).tolist(),
                        **(
                            {
                                "nu_j": np.asarray(sg.nu_j).tolist(),
                                "q_j": np.asarray(sg.q_j).tolist(),
                            }
                            if self.store_individual
                            else {}
                        ),
                    }
                    for sg in subgroups
                },
            },
        }
        return out

    def run_experiment(self, sigma_W, db_path="runs.sqlite", ):
        data = Data(db_path)
        run_ids = []
        for i in range(self.N_sim):
            print(F"Simulation: {i}")
            seed = self.base_seed + i
            blob = self.run_one(seed, sigma_W)
            run_id = data.add_entry(tag=self.tag, seed=seed, system=blob)
            run_ids.append(run_id)
        return run_ids
