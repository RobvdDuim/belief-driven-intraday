import numpy as np
from scipy.linalg import expm, inv

from simulation import SimulationProcesses
from determine import determine_probability_matrix_B, apply_rate_and_timestep
from plot import Plotter
import matplotlib.pyplot as plt


import time

class System:
    """
    Store system information to calculate system wide parameters 
    - store subgroups
    - compute g2, Z using subgroup information
    """


    
    def __init__(
            self,
            T, M, K, lam, 
            pi0_Omega_Q, pi0_Omega, Omega_states, 
            sigma_W, sigma_price,
            transition_rate,
            kappa_global,
            F_0,
            n_paths,
            ):
        self.T = T
        self.M = M
        self.K = K
        self.D = T / M
        self.lam = lam
        self.basis_size = self.K + 3 # K diagonal entries of Z, W, Omega, F

        
        self.pi0_Omega_Q = pi0_Omega_Q

        
        

        
        self.pi0_Omega = pi0_Omega

        self.Omega_states = Omega_states
        self.kappa = kappa_global
        self.F_0 = F_0

        self.sigma_W = sigma_W
        self.sigma_price = sigma_price
        self.rate = transition_rate

        self.lambda_matrix = lam * np.ones((K, K))

        self.n_paths = n_paths

        self.subgroups = []

        self.paths = None
        self.beta = None
        self.g2 = None

    def add_subgroup(self, subgroup):
        self.subgroups.append(subgroup)

    def determine_probability_matrix(self, w, sigma_W, A_right=.5, A_wrong=0.35, A_stay_right=1.5, A_stay_wrong=0.4):
        """
        Given weather state W, return generator matrix for Omega process.
        """
        B= determine_probability_matrix_B(w, sigma_W, self.T,
                                           A_right, A_wrong=A_wrong, A_stay_right=A_stay_right, A_stay_wrong=A_stay_wrong)
        B_time_aware= apply_rate_and_timestep(B, self.D, self.rate)
      
        return B_time_aware



    def compute_g2(self):
        """
        Return M x K x K  matrix.
        This matrix is the same for each subgroup since it is used to combine the effects of all q_bar_k.
        """
        M = self.M        
        K = self.K
        D = self.D
        T = self.T

        a_vec = np.array([sg.a_k for sg in self.subgroups])
        phi_vec = np.array([sg.phi_k for sg in self.subgroups])
        Psi_vec = np.array([sg.Psi_k for sg in self.subgroups])

        a_mat = np.diag(a_vec)
        phi_mat = np.diag(phi_vec)
        Psi_mat = np.diag(Psi_vec)

        N_total = sum([sg.N_k for sg in self.subgroups])
        p = np.array([sg.N_k / N_total for sg in self.subgroups])

        Lambda = self.lambda_matrix * p # broadcast to K×K
        inv2a = np.linalg.inv(2 * a_mat)

        # Build block matrix B

        top_left = np.zeros((K, K))
        top_right = -inv2a
        bottom_left = -2 * phi_mat
        bottom_right = Lambda @ inv2a

        B = np.block([
            [top_left,     top_right],
            [bottom_left,  bottom_right]
        ])  # shape (2K, 2K)

        # Solve for g2_t over all time steps
        g2 = np.zeros((M, K, K))

        for m in range(M):
            t = m * D

            Y_t = expm((T - t) * B) @ np.vstack([np.eye(K), -2 * Psi_mat])
            Y1 = Y_t[:K, :]
            Y2 = Y_t[K:, :]
            g2[m] = Y2 @ np.linalg.inv(Y1)

        self.g2 = g2
        return g2

    
    

    def compute_Z(self):
        """
        For each subgroup k there exists a K x K matrix. At each time
        Therefore Z shape: M x K x K x K
        """
        M = self.M
        K = self.K
        nr_belief_states = self.subgroups[0].pi0_Omega.shape[0]
        Z = np.zeros((M, K, K, K))
        M_k = np.zeros((K, nr_belief_states, K, K))


        for sg in self.subgroups:
            for j in range(nr_belief_states):
                M_k_vec = np.array([sg_iter.pi0_Omega[j]/sg.pi0_Omega[j] for sg_iter in self.subgroups])
                M_k[sg.k,j,:,:] = np.diag(M_k_vec)
        for t in range(M):
            for sg in self.subgroups:
                Z[t,sg.k,:,:] =np.sum(
                    [M_k[sg.k,j,:,:]* sg.pi_t[t,j] for j in range(nr_belief_states)]
                    ,axis=0) # important for matrix multiplication
                sg.Z_t[t] = Z[t,sg.k,:,:]

    def compute_Z_Q(self, pi_t):
        """
        In our paths is Z^Q. For this we construct a Z as well.
        K x K matrix for each possible belief state j. At each time
        Therefore Z shape: M x K x K
        """
        M = self.M
        K = self.K
        nr_belief_states = self.subgroups[0].pi0_Omega.shape[0]
        Z = np.zeros((M, K, K))
        M_k = np.zeros((nr_belief_states, K, K))


        
        for j in range(nr_belief_states):
            M_k_vec = np.array([sg_iter.pi0_Omega[j]/self.pi0_Omega_Q[j] for sg_iter in self.subgroups])
            M_k[j,:,:] = np.diag(M_k_vec)
        for t in range(M):
            Z[t,:,:] =np.sum(
                [M_k[j,:,:]* pi_t[t,j] for j in range(nr_belief_states)]
                ,axis=0) # important for matrix multiplication
        return Z
            
    def compute_filtered_drift(self, f):
        A = np.zeros((self.M,self.K))
        for sg in self.subgroups:
            A[:,sg.k] = sg.kappa *( sg.pi_t @ self.Omega_states - f)
        return A

    def sim_paths(self, n_paths):
        # Simulate feature paths
        paths = np.zeros((n_paths, self.basis_size, self.M)) # shape: n_paths x size_basis x m
        PD_cache_old = {}
        for n in range(n_paths):
            paths[n, :,:], PD_cache = self.make_features(PD_cache_old)
            PD_cache_old = PD_cache
        return paths


    def make_features(self, PD_cache_old):
        """
        Returns one instance of path basis. So it is of shape: size_basis x M
        """
        weather  = SimulationProcesses.simulate_weather(
            M=self.M,
            D=self.D,
            sigma_W=self.sigma_W
        )

        imbalance_price, PD_cache = SimulationProcesses.simulate_imbalance_price(
            W=weather,
            M=self.M,
            D=self.D,
            pi0_Omega=self.pi0_Omega,
            Omega_states=self.Omega_states,
            system=self,
            transition_rate=self.rate,
            PD_cache= PD_cache_old
        )
        f=  SimulationProcesses.simulate_F(
            M=self.M,
            D=self.D, 
            Omega=imbalance_price, 
            F_0= self.F_0,
            kappa=self.kappa, 
            sigma=self.sigma_price)
        
        pi_t, PD_cache = self.subgroups[0].filter_omega_from_weather(
                weather=weather,
                D=self.D,
                system=self,
                rate = self.rate,
                PD_cache=PD_cache,
                store=False)
        
        Z = self.compute_Z_Q(pi_t)   # shape: (M, K, K)
        Z_diag = np.diagonal(Z, axis1=1, axis2=2)  # shape: (M, K)
        basis_vector = np.vstack((
            f-self.F_0,
            weather,
            imbalance_price-self.F_0,
            Z_diag.T
        ))
        return basis_vector, PD_cache

    def algorithm_1(self, n_paths):
        """
        Least-Squares Monte Carlo algorithm (Casgrain, Algorithm 1)
        """
        M = self.M
        K = self.K
        
        D = self.D
        Omega_states = self.Omega_states
    
        
        
        paths = self.sim_paths(n_paths) # paths.shape == (n_paths, 2 + K, M)
        L = paths.shape[1] 
        self.paths = paths
        # Storage for coefficients
        beta = np.zeros((M, L, K)) 
        beta[-1, :, :] = np.zeros((L,K))

        
        # Price filtering
        f = paths[:,0,:]    # shape:  n_paths x M
        A = np.zeros((n_paths, M, K))
        for p in range(n_paths):
            A[p, :, :] = self.compute_filtered_drift(f[p, :])
        # Extract Z diagonal matrices
        Z_diag = paths[:, 3:3+K, :]          # (n_paths, K, M)
        Z_diag = np.transpose(Z_diag, (0, 2, 1))  # (n_paths, M, K)
        
        # Precompute deterministic matrices
        a_vec = np.array([sg.a_k for sg in self.subgroups])
        A_mat = np.diag(a_vec)
        inv2A = np.linalg.inv(2 * A_mat)
        
        # Precompute G matrices
        G_all = [(self.lambda_matrix + self.g2[j]) @ inv2A for j in range(M-1)]
        expGD_all = [expm(G_all[m] * D) for m in range(M-1)]

        # Precompute cumlative products of terminal price term
        # cumprod[p, m] = Π_{j=m}^{M-2} exp((Z[p,j] G_j Z[p,j]^{-1}) D)
        cumprod = np.zeros((n_paths, M, K, K))
        I = np.eye(K)
        cumprod[:, M-1, :, :] = I

        # Build backward: cumprod[:, m] = E_m @ cumprod[:, m+1]
        for p in range(n_paths):
            # if p % 25 == 0:
            #     pass
            #     print("Precomputing cumprod: path step ",p)
            for m in range(M-2, -1, -1):
                # Use diagoanal Z matrices for efficiency (no inverse needed)
                z = Z_diag[p, m]  # (K,)
                # ratio[a,b] = z_a / z_b
                ratio = z[:, None] / z[None, :]
                H = G_all[m] * ratio
                E_m = expm(H * D)
                cumprod[p, m] = E_m @ cumprod[p, m + 1]

        # Backward regression
        for m in range(M-2, -1, -1):
            # if m % 50 == 0:
            #     pass
            #     print("Algorithm 1: time step ",m)
            # Regressors at time m
            X = paths[:, :, m]     # (n_paths, L)
            Y = np.zeros((n_paths, K))  # regression RHS
            
            expGD = expGD_all[m]

            for p in range(n_paths):
                prod = cumprod[p, m]
                # tail = inv(Z_m) @ Z_{M-2}  (both diagonal)
                # tail_diag = z_{M-2} / z_m
                tail_diag = Z_diag[p, M - 2] / Z_diag[p, m]  # (K,)
                P_T = f[p, M-1] * np.ones(K)

                # prod @ tail @ P_T
                P_T_term = prod @ (tail_diag * P_T)
                    
                # g1_{t_{m+1}}(Y_{t_{m+1}})
                if m == M-2:
                    g1_val = np.array([f[p,-1]+self.F_0,f[p,-1]+self.F_0])  # terminal condition g1,T = P_T
                else:
                    g1_val = paths[p, :, m + 1] @ beta[m + 1]   # (K,). Take the the old basis times the found beta.
                # inv(Z_m) @ Z_{m+1} is diagonal with entries z_{m+1}/z_m
                ratio_diag = Z_diag[p, m + 1] / Z_diag[p, m]  # (K,)
                term3 = expGD @ (ratio_diag * g1_val)                  # (K,)

                Y[p] = P_T_term + (A[p, m] * D) + term3

             # Least squares for each component
            for k in range(K):
                b, *_ = np.linalg.lstsq(X, Y[:, k], rcond=None)
                beta[m, :, k] = b

        self.beta = beta
        return beta




    def compute_g1(self, m, features, k):
        return features @ self.beta[m, :, k]




    def run_simulation(self,
                            weather,
                            imbalance_price,
                            f,
                            lam,
                            N_per_k):
        
        
        
        # Filter beliefs for each subgroup (conditioning on observed weather)
        for sg in self.subgroups:
            sg.filter_omega_from_weather(
                weather=weather,
                D=self.D,
                system=self,
                rate=self.rate,
                PD_cache={}
            )
            
        # Compute belief derivative matrices Z for each subgroup
        self.compute_Z()

        # Compute g2 and h2 for all groups
        g2 = self.compute_g2() # shape (M, K, K), stores automatically
        
        for sg in self.subgroups:
            sg.compute_h2(self.T, self.M)

        
        # Compute beta 
        beta = self.algorithm_1(self.n_paths)  # stores in self.beta
        paths = self.paths 

        # Forward simulate (nu_j, nu_bar, q_j, q_bar)
        K = self.K
        M = self.M
        D = self.D
        nu_bar = np.zeros((K, M))
        q_bar  = np.zeros((K, M))

        
        # initialise inventories
        for sg in self.subgroups:
            q0 = sg.init_inventories()
            sg.q_j = np.zeros((sg.N_k, M))
            sg.q_j[:, 0] = q0
            sg.q_bar = np.zeros(M)
            sg.q_bar[0] = q0.mean()

            sg.nu_j   = np.zeros((sg.N_k, M))
            sg.nu_bar = np.zeros(M)

        

        # precompute a_vec for mean-field division
        a_vec = np.array([sg.a_k for sg in self.subgroups])

        # forward loop over time
        for m in range(M - 1):
            # if m % 20 == 0:
            #     pass
            #     print("Forward simulation: time step ",m)
            # compute g1_k(m) for each subgroup using *actual* F and Z
            g1_vec = np.zeros(K)
            for sg in self.subgroups:
                # subgroup-specific features at time m
                feat_k = sg.make_features_k(m=m, W= weather, Omega= imbalance_price, F=f)
                g1_vec[sg.k] = self.compute_g1(m, feat_k, sg.k)
            # current mean inventories across subgroups
            # q_bar_vec = np.array([sg.q_bar[m] for sg in self.subgroups])  # shape (K,)
            q_bar_vec = np.array([sg.q_bar[m]  for sg in self.subgroups])
            # mean-field trading rates nu_bar at time m
            #     ν_bar= (g1 + g2[m] @ q_bar / (2 a)
            nu_bar_vec = (g1_vec + g2[m] @ q_bar_vec) / (2.0 * a_vec)
            alpha_trade =g1_vec / (2.0 * a_vec)
            imbalance_trade = (g2[m] @ q_bar_vec) / (2.0 * a_vec)
            nu_bar[:, m] = nu_bar_vec
            # forward inventory update subgroup-by-subgroup
            for sg in self.subgroups:
                nu_bar_k   = nu_bar_vec[sg.k]
                q_bar_prev = sg.q_bar[m]
                q_j_prev   = sg.q_j[:, m]
                alpha_trade_k =alpha_trade[sg.k]
                imbalance_trade_k = imbalance_trade[sg.k]
                

                
                
                nu_j_k, qj_next, qbar_next = sg.update_forward(
                    m,
                    D,
                    nu_bar_k,
                    q_bar_prev,
                    q_j_prev,
                    weather
                )

                # store subgroup results
                sg.alpha_trade[m] = alpha_trade_k
                sg.imbalance_trade[m] = imbalance_trade_k
                
                sg.nu_j[:, m] = nu_j_k
                sg.nu_bar[m]  = nu_bar_k
                sg.q_j[:, m+1] = qj_next
                sg.q_bar[m+1]  = qbar_next
        # Finalise q_bar array from subgroups
        for sg in self.subgroups:
            q_bar[sg.k, :] = sg.q_bar
            nu_bar[sg.k, :] = sg.nu_bar
        N = sum(N_per_k)
        P = SimulationProcesses.build_price(f, nu_bar, lam, N_per_k, N, D)
        for sg in self.subgroups:
            Plotter.plot_subgroup(sg, self, D, weather, imbalance_price, f, P)

        


        # Build traded price S using permanent impact
        Plotter.plot_global(weather, imbalance_price, f, P, self)
        plt.show()
        return f, nu_bar, q_bar, P