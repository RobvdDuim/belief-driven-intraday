# run.py
import numpy as np
from system import System
from subgroup import SubGroup
from simulation import SimulationProcesses


def run():
    # ===== GLOBAL PARAMETERS =====
    K = 2
    M = 770
    T = 1
    D = T / M

    kappa = 2
    sigma_price = 30
    sigma_W = 50
    lam = 600e-3
    F0 = 100
    rate = 25
    A_right_system = 1
    A_right_learners = 2.5




    

    

    
    Omega_states = np.array([10,45,F0,130,200])[::-1]
    

    pi0_Omega = np.array([0.2, 0.2, 0.2, 0.2, 0.2], dtype=float)  
    pi0_Omega_Q = np.array([0.1, 0.3, 0.3, 0.1, 0.2], dtype=float)  

    pi0_Omega_1 = np.array([0.1, 0.15, 0.3, 0.2, 0.25], dtype=float)  
    pi0_Omega_2 = np.array([0.1, 0.25, 0.3, 0.25, 0.1], dtype=float)  
   

    # --- system ---
    system_equal = System(
        T=T, M=M, K=K, lam=lam,
        pi0_Omega_Q=pi0_Omega_Q, pi0_Omega = pi0_Omega, Omega_states = Omega_states,
        transition_rate=rate,
        sigma_W=sigma_W, sigma_price=sigma_price,
        kappa_global=kappa, 
        F_0=F0,
        n_paths=100
    )

    # system_different = System(
    #     T=T, M=M, K=K, lam=lam,
    #     B_w_Q=B_w_Q, pi0_Omega_Q=pi0_Omega_Q,
    #     R=R, pi0_W=pi0_W,
    #     B_w = B_w_1, pi0_Omega = pi0_Omega,
    #     W_states=W_states, Omega_states = Omega_states, 
    #     sigma_global=sigma_prs_0=F0,
    #     n_paths=30
    # )

    # --- subgroups ---
    subgroups_equal = [
        SubGroup(
            k=0,
            K=K,
            M=M,
            Omega_states=Omega_states,
            pi0_Omega= pi0_Omega_1,
            F0=F0,
            a_k=10e-1,
            phi_k=10,
            Psi_k=50,
            kappa=kappa,
            sigma_j=20,
            mean_init=30,
            std_init=10,
            N_k=100
        ),
        SubGroup(
            k=1,
            K=K,
            M=M,
            Omega_states=Omega_states,
            pi0_Omega= pi0_Omega_2,
            F0=F0,
            a_k=10e-1,
            phi_k=10,
            Psi_k=50,
            kappa=kappa,
            sigma_j=10,
            mean_init=0,
            std_init=10,
            N_k=100
        )
    ]

    for sg in subgroups_equal:
        system_equal.add_subgroup(sg)

        # --- subgroups ---
    # subgroups_different = [
    #     SubGroup(
    #         k=0,
    #         K=K,
    #         M=M,
    #         Omega_states=Omega_states,
    #         B_w=B_w_2,
    #         pi0_Omega= np.array([  
    #             0.6,   
    #             0.4   
    #         ]),
    #         a_k=1e-2,
    #         phi_k=5e-2,
    #         Psi_k=20,
    #         kappa=10,
    #         mean_init=100,
    #         std_init=10,
    #         N_k=10
    #     ),
    #     SubGroup(
    #         k=1,
    #         K=K,
    #         M=M,
    #         Omega_states=Omega_states,
    #         B_w=B_w_2,
    #         pi0_Omega= np.array([  
    #             0.6,   
    #             0.4,   
    #         ]),
    #         a_k=1e-2,
    #         phi_k=5e-2,
    #         Psi_k=20,
    #         kappa=10,
    #         mean_init=100,
    #         std_init=10,
    #         N_k=10
    #     )
    # ]

    # for sg in subgroups_different:
    #     system_different.add_subgroup(sg)

    # Deterine actual price process
    weather = SimulationProcesses.simulate_weather(M=M, D=D, sigma_W=sigma_W)
    imbalance_price, _ = SimulationProcesses.simulate_imbalance_price(W=weather,M=M,D=D,pi0_Omega=pi0_Omega,Omega_states=Omega_states, system=system_equal, transition_rate=rate, PD_cache={})
    f = SimulationProcesses.simulate_F(M= M, D= D, Omega= imbalance_price,  F_0= F0,kappa=kappa, sigma= sigma_price)

    system_equal.run_simulation(
        weather=weather,
        imbalance_price=imbalance_price,
        f=f,
        lam=lam,
        N_per_k=np.array([100, 100])
    )
    

if __name__ == "__main__":
    run()
