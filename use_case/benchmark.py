import numpy as np
import matplotlib.pyplot as plt
import time
import gurobipy as gp
from gurobipy import GRB
import random

class QuboBenchmark:
    def __init__(self):
        self.results = {
            "num_constraints": [],
            "std_vars": [], "std_obj_val": [], "std_time": [],
            "new_vars": [], "new_obj_val": [], "new_time": [],
            "violations": []
        }

    def run_benchmark(self, fixed_n=20, max_constraints=10):
        print(f"{'M':<3} | {'Std Vars':<8} | {'New Vars':<8} | {'Std Obj':<8} | {'New Obj':<8} | {'Violations'}")
        print("-" * 75)

        all_constraints = self._generate_constraints(fixed_n, max_constraints)

        for m in range(1, max_constraints + 1):
            current_constraints = all_constraints[:m]
            
            # --- Method 1: Standard Slack (Exact) ---
            Q_std, num_vars_std, _ = self.build_standard_slack(fixed_n, current_constraints)
            sol_std, _ = self.solve_gurobi(Q_std, num_vars_std)
            real_obj_std = -np.sum(sol_std[:fixed_n])

            # --- Method 2: MOQA (Approximate) ---
            # Note: We pass 'm' to help scale gamma
            Q_new, num_vars_new, _ = self.build_new_approach(fixed_n, current_constraints)
            sol_new, _ = self.solve_gurobi(Q_new, num_vars_new)
            real_obj_new = -np.sum(sol_new[:fixed_n])
            
            # Validation
            violations, debug_info = self._check_violations(sol_new[:fixed_n], current_constraints)

            self.results["num_constraints"].append(m)
            self.results["std_vars"].append(num_vars_std)
            self.results["std_obj_val"].append(real_obj_std)
            self.results["std_time"].append(0) # Removed timing for brevity
            
            self.results["new_vars"].append(num_vars_new)
            self.results["new_obj_val"].append(real_obj_new)
            self.results["new_time"].append(0) 
            self.results["violations"].append(violations)

            print(f"{m:<3} | {num_vars_std:<8} | {num_vars_new:<8} | {real_obj_std:<8.1f} | {real_obj_new:<8.1f} | {violations}")
            
            if violations > 0:
                print(f"   [DEBUG] Violation Detected! {debug_info}")
                print(f"   [DEBUG] Exact Opt Sum: {-real_obj_std}, MOQA Sum: {-real_obj_new}")

        self.plot_results()

    def _generate_constraints(self, n, count):
        constraints = []
        for _ in range(count):
            subset_size = random.randint(3, max(4, n // 2))
            indices = random.sample(range(n), subset_size)
            limit = max(1, subset_size // 2)
            constraints.append((indices, limit))
        return constraints

    def _check_violations(self, solution, constraints):
        count = 0
        first_debug = ""
        for idx, (indices, limit) in enumerate(constraints):
            subset_sum = sum(solution[i] for i in indices)
            if subset_sum > limit:
                count += 1
                if not first_debug:
                    first_debug = f"Constraint {idx}: sum({subset_sum}) > limit({limit})"
        return count, first_debug

    def build_standard_slack(self, n, constraints):
        Q = {}
        penalty_weight = 50.0 # Strong penalty
        for i in range(n): Q[(i, i)] = -1.0

        current_var_idx = n
        for (indices, k) in constraints:
            num_slack = k.bit_length()
            slack_indices = [current_var_idx + i for i in range(num_slack)]
            current_var_idx += num_slack
            slack_coeffs = [2**i for i in range(num_slack)]

            # (Sum(x) + Sum(s) - K)^2
            for idx_i in indices:
                Q[(idx_i, idx_i)] = Q.get((idx_i, idx_i), 0) + penalty_weight * (1 - 2*k)
                for idx_j in indices:
                    if idx_i < idx_j:
                        Q[(idx_i, idx_j)] = Q.get((idx_i, idx_j), 0) + 2 * penalty_weight
                for s_i, s_val in zip(slack_indices, slack_coeffs):
                    Q[(idx_i, s_i)] = 2 * penalty_weight * 1 * s_val

            for i, s_idx in enumerate(slack_indices):
                val = slack_coeffs[i]
                Q[(s_idx, s_idx)] = penalty_weight * (val**2 - 2*k*val)
                for j in range(i + 1, num_slack):
                    s2_idx = slack_indices[j]
                    val2 = slack_coeffs[j]
                    Q[(s_idx, s2_idx)] = 2 * penalty_weight * val * val2

        return Q, current_var_idx, 0

    def build_new_approach(self, n, constraints):
        """
        MOQA Approach with Adaptive Gamma.
        Approximation: H = h_0^2 + Sum(h_j^2)
        We need Gamma to scale with M (number of constraints) to prevent 
        the sum of many 'satisfied' objectives from drowning out the one 'violated' penalty.
        """
        Q = {}
        M = len(constraints)
        
        # SCALING FIX: 
        # If we have M objectives pushing for Max Sum, the penalty must exceed M.
        # We set gamma proportional to M * N to ensure dominance.
        gamma = float(n * (M + 1)) 
        C = n + 1 
        
        # --- 1. Term (h_0)^2 = (C - Sum(all_x))^2 ---
        for i in range(n):
            Q[(i, i)] = -2*C + 1
            for j in range(i+1, n):
                Q[(i, j)] = 2.0

        # --- 2. Terms for each constraint (h_j)^2 ---
        for (indices, k) in constraints:
            const_j = C - gamma * k
            
            coeffs = {}
            for i in range(n):
                c = -1.0
                if i in indices:
                    c += gamma
                coeffs[i] = c
            
            for i in range(n):
                c_i = coeffs[i]
                Q[(i, i)] += 2 * const_j * c_i + (c_i**2)
                for j in range(i+1, n):
                    c_j = coeffs[j]
                    Q[(i, j)] += 2 * c_i * c_j

        return Q, n, 0

    def solve_gurobi(self, Q, num_vars):
        with gp.Env(empty=True) as env:
            env.setParam('OutputFlag', 0)
            env.start()
            with gp.Model(env=env) as model:
                x = model.addVars(num_vars, vtype=GRB.BINARY, name="x")
                obj = gp.QuadExpr()
                for (i, j), coeff in Q.items():
                    if i == j:
                        obj += coeff * x[i]
                    else:
                        obj += coeff * x[i] * x[j]
                model.setObjective(obj, GRB.MINIMIZE)
                model.optimize()
                if model.Status == GRB.OPTIMAL:
                    return np.array([x[i].X for i in range(num_vars)]), model.objVal
                else:
                    return np.zeros(num_vars), 0

    def plot_results(self):
        cons = self.results["num_constraints"]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot 1: Variables
        ax1.plot(cons, self.results["std_vars"], 'o-', label='Standard (Slack)', color='red')
        ax1.plot(cons, self.results["new_vars"], 's-', label='MOQA (Constant)', color='blue')
        ax1.set_xlabel('Number of Constraints')
        ax1.set_ylabel('Total Variables')
        ax1.set_title('Scalability: Variable Count')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot 2: Objectives
        ax2.plot(cons, self.results["std_obj_val"], 'o--', label='Standard (Exact)', color='red')
        ax2.plot(cons, self.results["new_obj_val"], 's--', label='MOQA', color='blue')
        
        for i, v in enumerate(self.results["violations"]):
            if v > 0:
                ax2.annotate(f"{v} viol", (cons[i], self.results["new_obj_val"][i]), 
                             textcoords="offset points", xytext=(0,10), ha='center', color='red', fontsize=8, fontweight='bold')

        ax2.set_xlabel('Number of Constraints')
        ax2.set_ylabel('Objective Value (-Sum X)')
        ax2.set_title('Solution Validity (Should Match Red)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    bm = QuboBenchmark()
    bm.run_benchmark(fixed_n=20, max_constraints=10)