import numpy as np
from scipy.linalg import expm

class SimulationProcesses:

    @staticmethod
    def simulate_markov_chain(C, pi_0, M, D, theta):
        PD = expm(C * D)  # transition matrix
        picks = np.zeros(M, dtype=int)

        # initial state
        picks[0] = np.random.choice(C.shape[0], p=pi_0)
        path = np.zeros(M)
        path[0] = theta[picks[0]]

        # forward simulation
        for m in range(M-1):
            i = picks[m]
            picks[m+1] = int(np.random.choice(C.shape[0], p=PD[i]))
            path[m+1] = theta[picks[m+1]]

        return path

    @staticmethod
    def simulate_weather(M, D, sigma_W):
        W = np.zeros(M)
        W[0] = 0

        for t in range(M-1):
            
            noise = np.sqrt(D) * sigma_W * np.random.normal() 
            # noise = np.sqrt(D) * 5 + 1 * np.random.normal()
            W[t+1] = W[t] + noise

        return W
    def simulate_imbalance_price(
        W,
        M,
        D,
        pi0_Omega, #unused,always start in the middle
        Omega_states,
        system,
        transition_rate,
        PD_cache
    ):
        """
        Discrete-time simulation of Omega using a weather-dependent transition matrix B(w)
        """

        # Get an initial transition matrix just to infer dimension
        initial_PD = system.determine_probability_matrix(
            w=W[0],
            sigma_W=system.sigma_W       # make sure system.T exists; otherwise pass T in
            # D=D, transition_rate=transition_rate  # include if your B(.) uses them
        )
        nr_omega_states = initial_PD.shape[0]

        omega_idx = np.zeros(M, dtype=int)
        omega_path = np.zeros(M)

        # initial Omega (keep your original choice)
        omega_idx[0] = 2
        # omega_idx[0] = np.random.choice(nr_omega_states, p=pi0_Omega)
        omega_path[0] = Omega_states[omega_idx[0]]

        for m in range(M - 1):
            w = round(W[m], 1)

            if w not in PD_cache:
                PD_cache[w] = system.determine_probability_matrix(
                    w=w,
                    sigma_W=system.sigma_W
                    # D=D, transition_rate=transition_rate
                )

            PD = PD_cache[w]

            i = omega_idx[m]

            omega_idx[m + 1] = np.random.choice(nr_omega_states, p=PD[i])
            omega_path[m + 1] = Omega_states[omega_idx[m + 1]]
            # print(f"omega_path[{m} + 1]: {omega_path[m + 1]}")

        return omega_path, PD_cache
    


    @staticmethod
    def simulate_F(M, D, Omega, F_0, kappa, sigma):
        F = np.zeros(M)
        F[0] = F_0

        for t in range(M-1):
            dF = kappa * (Omega[t] - F[t]) * D
            noise = np.sqrt(D) * sigma * np.random.normal()
            F[t+1] = F[t] + dF + noise

        return F


    @staticmethod
    def filter_latent(F, subgroup, M, D, sigma, kappa, theta):
        """
        Wrapper around the SubGroup.filter_latent().
        """
        return subgroup.filter_latent(F, sigma, kappa, theta, M, D)

    @staticmethod
    def build_price(F, nu_bar, lam, N_per_k, N, D):
        M = F.shape[0]
        K = nu_bar.shape[0]
        pk = N_per_k / N

        S = np.zeros(M)
        S[0] = F[0]

        for m in range(M-1):
            dF = F[m+1] - F[m]
            impact = D * lam * np.sum(pk * nu_bar[:, m])
            S[m+1] = S[m] + dF + impact

        return S
    
