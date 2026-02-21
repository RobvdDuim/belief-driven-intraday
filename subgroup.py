import numpy as np
from scipy.linalg import expm

class SubGroup:
    """
    Subgroup with its own risk parameters,  belief mechanism and intitial inventory statistics.
    Using this information it can:
    - intiliaze own inventory
    - compute h2
    - filter its distribution on the latent price process
    - turn a fundamental price process 'F' and belief derivates 'Z' into basis vectors for LSMC
    # - use stored h2 and inventories together with g1 and g2 to update the stored inventory information
    """
    def __init__(self, 
                    k,
                    K,
                    M,
                    Omega_states,
                    pi0_Omega,
                    F0,
                    a_k,
                    phi_k,
                    Psi_k,
                    kappa,
                    sigma_j,
                    mean_init,
                    std_init,
                    N_k):

        self.k = k
        self.M = M

        # Omega dynamics (shared structure, subgroup-specific prior)
        self.Omega_states = Omega_states
        self.pi0_Omega = pi0_Omega
        self.F0 = F0

        # preferences / inventory
        self.a_k = a_k
        self.phi_k = phi_k
        self.Psi_k = Psi_k
        self.kappa = kappa

        self.sigma_j = sigma_j
        self.mean_init = mean_init
        self.std_init = std_init
        self.N_k = N_k

        # storage
        self.pi_t = None
        self.Z_t = np.zeros((M, K, K))
        self.h2_t = None

        self.alpha_trade = np.zeros(M)
        self.imbalance_trade = np.zeros(M)
        self.nu_bar = None
        self.q_bar = None
        self.nu_j = None
        self.q_j = None

    def init_inventories(self):
        return np.random.normal(
            loc=self.mean_init,
            scale=self.std_init,
            size=self.N_k
        )


    def compute_h2(self, T, M):
        phi = self.phi_k
        a   = self.a_k
        Psi = self.Psi_k

        D = T / M
        h2_vec = np.zeros(M)

        # Insert your h2 definition from your code:
        for m in range(M):
            t = m * D
            gamma = np.sqrt(phi / a)
            ksi = np.sqrt(a * phi)
            cosh_term = np.cosh(- gamma * (T - t))
            sinh_term = np.sinh(- gamma * (T - t))
            h2_vec[m] = -2 * ksi * (Psi * cosh_term - ksi * sinh_term) / \
                        (ksi * cosh_term - Psi * sinh_term)

        self.h2_t = h2_vec
        return h2_vec


    def filter_omega_from_weather(self, weather, D, system, rate, PD_cache, store=True):
        """
        Update belief on Omega using observed weather regimes.
        """

        nr_omega = self.Omega_states.shape[0]
        
        pi_t = np.zeros((self.M, nr_omega))
        pi_t[0] = self.pi0_Omega

        for m in range(self.M - 1):

            w = round(weather[m], 1) 
            if w not in PD_cache:
                P = system.determine_probability_matrix(
                w=w,
                sigma_W=system.sigma_W,
                A_right=1.8,
                A_wrong=0.35,
                A_stay_right=1.5,
                A_stay_wrong=0.6
                )             
                PD_cache[w] = P
            P = PD_cache[w]

            pi_t[m + 1] = pi_t[m] @ P
            # pi_t[t + 1] /= pi_t[t + 1].sum() # Possible normalization

        if store:
            self.pi_t = pi_t

        return pi_t, PD_cache
    

    def make_features_k(self, m, W, Omega, F):
        """
        Returns one instance of path basis at time m. So it is of shape: size_basis 
        """
        # Get instances at time m
        Zm_diag = np.diag(self.Z_t[m])             
        basis_vector = np.concatenate((
        np.array([F[m]-self.F0, W[m], Omega[m]-self.F0]),
        Zm_diag
        ))
        return basis_vector

    def update_forward(
        self,
        m,
        D,
        nu_bar_k,
        q_bar_prev,
        q_j_prev,
        weather
    ):
        """
        One forward Euler step for this subgroup at time index m.
        """
        # mean-field rate
        h2_val = self.h2_t[m]

        # individual deviations from mean
        deviations = q_j_prev - q_bar_prev

        # individual trading rates
        nu_j = nu_bar_k + (h2_val * deviations) / (2 * self.a_k)

        # inventory update
        dW = weather[m+1] - weather[m]
        q_j_next = q_j_prev +  (nu_j )* D + dW + self.sigma_j * np.sqrt(D) * np.random.normal(size=self.N_k)
        
        q_bar_next = q_j_next.mean()

        return nu_j, q_j_next, q_bar_next
