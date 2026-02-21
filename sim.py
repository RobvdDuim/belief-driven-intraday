# my_sim.py (or inside your engine script)

import numpy as np
from system import System
from subgroup import SubGroup
from engine import SimulationInstance  # the minimal engine.py we defined earlier


class EqualSim(SimulationInstance):
    def build(self, sigma_W):
        # --- constants / parameters ---
        K = 2
        M = 770
        T = 1

        kappa = 2
        sigma_price = 60
        sigma_W = sigma_W
        lam = 600e-3
        F0 = 100
        rate = 25

        Omega_states = np.array([10,45,F0,130,200])[::-1]
    

        pi0_Omega = np.array([0.2, 0.2, 0.2, 0.2, 0.2], dtype=float)  
        pi0_Omega_Q = np.array([0.1, 0.3, 0.3, 0.1, 0.2], dtype=float)  

        
        pi0_Omega_1 = np.array([0.1, 0.25, 0.3, 0.25, 0.1], dtype=float)  


        # --- system ---
        system = System(
            T=T, M=M, K=K, lam=lam,
            pi0_Omega_Q=pi0_Omega_Q,
            pi0_Omega=pi0_Omega,
            Omega_states=Omega_states,
            transition_rate=rate,
            sigma_W=sigma_W,
            sigma_price=sigma_price,
            kappa_global=kappa,
            F_0=F0,
            n_paths=50
        )

        # --- subgroups ---
        
        sg0= SubGroup(
            k=0,
            K=K,
            M=M,
            Omega_states=Omega_states,
            pi0_Omega= pi0_Omega_1,
            F0=F0,
            a_k=10e-1,
            phi_k=10,
            Psi_k=50,
            kappa=2,
            sigma_j=20,
            mean_init=0,
            std_init=30,
            N_k=20
        )

        sg1= SubGroup(
            k=1,
            K=K,
            M=M,
            Omega_states=Omega_states,
            pi0_Omega= pi0_Omega_1,
            F0=F0,
            a_k=10e-1,
            phi_k=10,
            Psi_k=50,
            kappa=2,
            sigma_j=10,
            mean_init=0,
            std_init=30,
            N_k=20
        )
        system.add_subgroup(sg0)
        system.add_subgroup(sg1)

        return system, system.subgroups

class Sim2(SimulationInstance):
    def build(self, sigma_W):
        # --- constants / parameters ---
        K = 2
        M = 770
        T = 1

        kappa = 2
        sigma_price = 30
        sigma_W = sigma_W
        lam = 600e-3
        F0 = 100
        rate = 25

        Omega_states = np.array([10,45,F0,130,200])[::-1]
    

        pi0_Omega = np.array([0.2, 0.2, 0.2, 0.2, 0.2], dtype=float)  
        pi0_Omega_Q = np.array([0.1, 0.3, 0.3, 0.1, 0.2], dtype=float)  

        
        pi0_Omega_1 = np.array([0.15, 0.25, 0.2, 0.25, 0.15], dtype=float)  


        # --- system ---
        system = System(
            T=T, M=M, K=K, lam=lam,
            pi0_Omega_Q=pi0_Omega_Q,
            pi0_Omega=pi0_Omega,
            Omega_states=Omega_states,
            transition_rate=rate,
            sigma_W=sigma_W,
            sigma_price=sigma_price,
            kappa_global=kappa,
            F_0=F0,
            n_paths=50
        )

        # --- subgroups ---
        
        sg0= SubGroup(
            k=0,
            K=K,
            M=M,
            Omega_states=Omega_states,
            pi0_Omega= pi0_Omega_1,
            F0=F0,
            a_k=10e-1,
            phi_k=10,
            Psi_k=50,
            kappa=2,
            sigma_j=20,
            mean_init=0,
            std_init=30,
            N_k=20
        )

        sg1= SubGroup(
            k=1,
            K=K,
            M=M,
            Omega_states=Omega_states,
            pi0_Omega= pi0_Omega_1,
            F0=F0,
            a_k=10e-1,
            phi_k=10,
            Psi_k=50,
            kappa=2,
            sigma_j=10,
            mean_init=0,
            std_init=30,
            N_k=20
        )
        system.add_subgroup(sg0)
        system.add_subgroup(sg1)

        return system, system.subgroups



if __name__ == "__main__":

    # sim = EqualSim(tag="realisations_big", N_sim=2000, store_individual=False, base_seed=123)
    # run_ids = sim.run_experiment(db_path="runs.sqlite", sigma_W=50)
    # print("stored:", len(run_ids))
    
    sim = Sim2(tag="callib", N_sim=6436, store_individual=False, base_seed=8687)
    run_ids = sim.run_experiment(db_path="runs.sqlite", sigma_W=50)

