import numpy as np
import matplotlib.pyplot as plt
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize


rho = 1.225          
V = 230.0            
e = 0.8             
W = 7.0e5            
k_f = 0.45           
k_c = 0.60          

def evaluate_aircraft(x):
    """
    Evaluates a simplified aircraft design configuration.
    Input vector: x = [wing span (b), wing area (Sw), sweep angle, thickness-to-chord (tc), fuselage length (Lf), fuselage diameter (Df)]
    """
    b, S_w, sweep, t_c, L_f, D_f = x
    
    AR = b**2 / S_w                                     # Aspect Ratio
    C_L = (2 * W) / (rho * V**2 * S_w)                 # Lift Coefficient
    
    # Aerodynamic Drag
    C_D0 = 0.018 + 0.002 * (D_f / L_f) + 0.0001 * abs(sweep)
    C_Di = C_L**2 / (np.pi * e * AR)
    C_D = C_D0 + C_Di
    
    # Internal Volumes (Fuel in wings and Cargo in fuselage)
    V_fuel = k_f * S_w * (S_w / b) * t_c
    V_cargo = k_c * L_f * D_f**2
    
    return C_D, V_fuel, V_cargo, AR


class AircraftOptimizationProblem(ElementwiseProblem):
    def __init__(self):
        super().__init__(n_var=6, 
                         n_obj=3, 
                         n_constr=6, 
                         xl=np.array([20.0, 80.0, 0.0, 0.08, 20.0, 3.0]), # Lower bounds
                         xu=np.array([60.0, 300.0, 45.0, 0.18, 60.0, 6.0])) # Upper bounds

    def _evaluate(self, x, out, *args, **kwargs):
        C_D, V_f, V_c, AR = evaluate_aircraft(x)
        
        
        out["F"] = [C_D, -V_f, -V_c]
        
        out["G"] = [
            80.0 - V_f,    # Minimum Fuel Volume: 80 m^3
            120.0 - V_c,   # Minimum Cargo Volume: 120 m^3
            6.0 - AR,      # Minimum Aspect Ratio: 6
            AR - 14.0,     # Maximum Aspect Ratio: 14
            80.0 - x[1],   # Minimum Wing Area: 80 m^2
            x[1] - 300.0   # Maximum Wing Area: 300 m^2
        ]

if __name__ == "__main__":
    problem = AircraftOptimizationProblem()
    algorithm = NSGA2(pop_size=100) 
    
    res = minimize(problem, algorithm, ('n_gen', 200), verbose=True, seed=1)
    
    F = res.F
    plt.figure(figsize=(10, 6))
    
    plt.scatter(-F[:, 2], F[:, 0], c=-F[:, 1], cmap='viridis')
    plt.colorbar(label='Fuel Volume (m^3)')
    plt.xlabel('Cargo Volume (m^3)')
    plt.ylabel('Drag Coefficient (CD)')
    plt.title('Pareto Front: Trade-off between Drag, Cargo, and Fuel')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()