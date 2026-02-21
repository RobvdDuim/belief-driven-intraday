import numpy as np

@staticmethod
def determine_probability_matrix_B(
    w,
    sigma_W,
    T,
    A_right,
    A_wrong,
    A_stay_right,
    A_stay_wrong
):
    # Weather scale + bin centres and cutoffs
    
    scale = sigma_W * np.sqrt(T)          # natural scale over horizon
    h = np.array([-2, -1, 0, 1, 2], dtype=float) * scale

    # bin boundaries halfway between centres: -1.5, -0.5, 0.5, 1.5 times scale
    b1, b2, b3, b4 = (-1*scale, -0.3*scale, 0.3*scale, 1*scale)
    # print("The bin boundaries are: ", b1, b2, b3, b4)

    # put w into a bin
    if w <= b1:
        j_star = 0
    elif w <= b2:
        j_star = 1
    elif w <= b3:
        j_star = 2
    elif w <= b4:
        j_star = 3
    else:
        j_star = 4

    # Parameters 
    # We work with a normalised distance so parameters don't explode with sigma_W, T
    # d = |w - h_i| / scale is dimensionless.
    eps = 1e-6  # prevents division by zero in 1/d terms

    # Base weight levels (these are the only knobs)
    # Interpretation:
    #   - A_right: pull towards correct bin when wrong
    #   - A_wrong: wrong-way move when wrong
    #   - A_stay_right: stickiness when in correct bin 
    #   - A_stay_wrong: inertia when wrong 
    A_right = A_right
    A_wrong = A_wrong
    A_stay_right = A_stay_right
    A_stay_wrong = A_stay_wrong

    optimisim = 0.5 
    pessimism = 1-optimisim

    # Edge modifiers: edges behave a bit more "sticky" and a bit less "mobile"
    EDGE_stay_multiplier = 1
    EDGE_move_multiplier = 1

    # Build B(w)
    nr_states = 5
    B = np.zeros((nr_states, nr_states), dtype=float)

    for i in range(nr_states):
        # normalised distance between weather and in centre
        d = abs(1 + w - h[i]) / (scale + eps)  # dimensionless

        # locations checks
        # edge check
        is_edge = (i == 0) or (i == nr_states - 1)
        stay_multiplier = EDGE_stay_multiplier if is_edge else 1.0
        move_multiplier = EDGE_move_multiplier if is_edge else 1.0

        # available actions
        can_left = (i > 0)
        can_right = (i < nr_states - 1)

        # weights (unnormalised masses)
        w_stay = 0.0
        w_left = 0.0
        w_right = 0.0

        if i == j_star:     # in the right bin
            # staying when right 
            w_stay = stay_multiplier * A_stay_right * (1.0 / (d + eps))

            # moving away is "wrong direction" (split across available neighbours)
            w_move_wrong = move_multiplier * A_wrong * (1.0 / (d + eps))

            if can_left and can_right:
                w_left = pessimism * w_move_wrong
                w_right = optimisim * w_move_wrong
            elif can_left:
                w_left = w_move_wrong
            elif can_right:
                w_right = w_move_wrong

        else: # in the wrong bin
            # staying when wrong
            w_stay = stay_multiplier * A_stay_wrong * np.log(1.0 + d)

            # decide correct direction
            if j_star > i:
                # correct direction is RIGHT
                w_right = move_multiplier * A_right * d                  
                if can_left:
                    w_left = move_multiplier * A_wrong * (1.0 / (d + eps)) # wrong direction 
            else:
                # correct direction is LEFT
                w_left = move_multiplier * A_right * d
                if can_right:
                    w_right = move_multiplier * A_wrong * (1.0 / (d + eps)) # wrong direction

        # normalise row
        total = w_stay + w_left + w_right

        # safety: if total is numerically zero (shouldn't happen), default to stay
        if total <= 0.0:
            B[i, i] = 1.0
            print("This shouldnt happen")
        else:
            B[i, i] = w_stay / total
            if can_left:
                B[i, i - 1] = w_left / total
            if can_right:
                B[i, i + 1] = w_right / total

    return B

def apply_rate_and_timestep(P_base, D, rate):
    """
    Time-step scaling for a discrete Markov chain.
    """
    rho = min(rate * D, 1.0)  # safety
    nr_states = P_base.shape[0]
    I = np.eye(nr_states)
    return (1 - rho) * I + rho * P_base