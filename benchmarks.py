import time
import sys
import numpy as np
import scipy.sparse as sp
from PyMatCOW import Matrix

def benchmark_cow_vs_standard():
    N_dense = 5000  # Matrice 5000x5000 (~200 Mo en float64)
    N_sparse = 10000

    print("====================================================")
    print(f"1. BENCHMARK DU COPY-ON-WRITE (COW) - Dense {N_dense}x{N_dense}")
    print("====================================================")

    # A. Création et duplication pure (instantanée avec COW)
    t0 = time.perf_counter()
    A_pymat = Matrix.rand(N_dense, N_dense, random_state=42)
    t_gen = time.perf_counter() - t0

    t0 = time.perf_counter()
    B_pymat = Matrix(A_pymat)  # Utilise le mécanisme COW
    t_cow_copy = time.perf_counter() - t0

    # Copie explicite NumPy (mémoire allouée immédiatement)
    A_np = A_pymat.data
    t0 = time.perf_counter()
    B_np = A_np.copy()
    t_np_copy = time.perf_counter() - t0

    print(f"Génération matrice : {t_gen:.4f} s")
    print(f"Duplication PyMatCOW (COW active) : {t_cow_copy:.8f} s")
    print(f"Copie NumPy brute (.copy())       : {t_np_copy:.8f} s")
    print(f"--> Gain de temps à la copie COW : x{t_np_copy / t_cow_copy:.1f}")

    # B. Première écriture (déclenchement de la copie différée)
    t0 = time.perf_counter()
    B_pymat[0, 0] = 999.0  # Déclenche _ensure_writable()
    t_cow_trigger = time.perf_counter() - t0

    print(f"Première modification (Déclenchement COW) : {t_cow_trigger:.8f} s")

    print("\n=========================================================")
    print(f"2. BENCHMARK DU PRODUIT MATRICIEL (Dense {N_dense}x{N_dense})")
    print("=========================================================")

    # NumPy brut
    t0 = time.perf_counter()
    C_np = A_np @ A_np
    t_matmul_np = time.perf_counter() - t0

    # PyMatCOW (surcharge du wrapper)
    t0 = time.perf_counter()
    C_pymat = A_pymat @ A_pymat
    t_matmul_pymat = time.perf_counter() - t0

    print(f"NumPy Direct  : {t_matmul_np:.4f} s")
    print(f"PyMatCOW (@)  : {t_matmul_pymat:.4f} s")
    print(f"--> Overhead de la classe Matrix : {((t_matmul_pymat - t_matmul_np) / t_matmul_np) * 100:.2f}%")

    print("\n=========================================================")
    print(f"3. BENCHMARK MATRICE CREUSE & SOLVER (Sparse {N_sparse}x{N_sparse})")
    print("=========================================================")

    # Matrice creuse via SciPy vs PyMatCOW
    A_sp = sp.rand(N_sparse, N_sparse, density=0.01, format='csr', random_state=42)
    b_np = np.random.rand(N_sparse, 1)

    A_sp_pymat = Matrix(A_sp)
    b_pymat = Matrix(b_np)

    # Résolution Ax = b
    t0 = time.perf_counter()
    x_scipy = sp.linalg.spsolve(A_sp, b_np)
    t_solve_scipy = time.perf_counter() - t0

    t0 = time.perf_counter()
    x_pymat = A_sp_pymat.backslash(b_pymat)
    t_solve_pymat = time.perf_counter() - t0

    print(f"SciPy spsolve direct : {t_solve_scipy:.4f} s")
    print(f"PyMatCOW backslash   : {t_solve_pymat:.4f} s")

if __name__ == "__main__":
    benchmark_cow_vs_standard()