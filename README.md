# PyMatCOW — The memory-smart MATLAB-like Matrix library for Python

A Python library offering a MATLAB-like interface for matrix operations with native support for dense and sparse matrices, optimized with a Copy-on-Write (COW) system for efficient memory management.

## Author

**Jean-Christophe Toussaint**  
Grenoble-INP Phelma

## Description

PyMatCOW provides a `Matrix` class encapsulating NumPy arrays and SciPy.sparse matrices, offering a syntax familiar to MATLAB users while benefiting from the performance of scientific Python libraries and a Copy-on-Write system for optimized memory management.

### Key Features

- ✅ Intuitive MATLAB-like interface
- ✅ Support for dense (NumPy) and sparse (SciPy.sparse) matrices
- ✅ **Copy-on-Write (COW) system** for memory optimization
- ✅ MATLAB-compatible advanced indexing and slicing
- ✅ Optimized matrix operations
- ✅ Comprehensive elementary mathematical functions
- ✅ Matrix generators (zeros, ones, eye, rand, randn)
- ✅ Linear system solving with `backslash`
- ✅ **In-place operations with automatic COW** (`+=`, `-=`)
- ✅ **COW diagnostic tools** for memory analysis
- ✅ **Full complex number support**


<!-- NOUVEAUTES_PyMatCOW_BEGIN -->
## ✨ New Features

Recent additions detected in `PyMatCOW.py` (without modifying the rest of the README):

- Built-in Copy-on-Write demo `demonstrate_cow()`
- `Matrix.atan2(Y, X)` function (two arguments)
- Global `backslash(A, b)` function to solve `A x = b` (dense/sparse)
- **In-place** operations with COW: `+=`
- **In-place** operations with COW: `-=`
- Memory diagnostic tool `memory_usage_info([...])` (COW)
- Matrix product using `@` (Python) in addition to `*`
- `imag` property (imaginary part)
- `real` property (real part)
- **Element-wise** exponentiation via `A ** n` (MATLAB equivalent `A.^n`)
- Matrix exponentiation via `A ^ n` (MATLAB equivalent `A^n`)
- Linear system solving with `A // b` (MATLAB equivalent `A \ b`)
- Element-wise `cos`
- `diag` to create/extract diagonals
- `eig` with dense/sparse support and options
- Element-wise `exp`
- MATLAB-compatible `max` (default reduction)
- MATLAB-compatible `min` (default reduction)
- `norm` (2, inf, 'fro')
- Element-wise `sin`
- MATLAB-compatible `sum` (default reduction)
- Element-wise `tan`
<!-- NOUVEAUTES_PyMatCOW_END -->

## Installation

```bash
git clone https://github.com/JC-Toussaint/PyMatCOW.git
cd PyMatCOW
pip install -r requirements.txt
```

### Dependencies

- NumPy
- SciPy
- Matplotlib (for the examples)

## Quick start guide

```python
from PyMatCOW import Matrix
import numpy as np

# Creating matrices
A = Matrix([[1, 2, 3], [4, 5, 6]])        # From a list
B = Matrix(np.random.randn(3, 2))          # From a NumPy array
C = Matrix.eye(3)                          # 3x3 identity matrix
D = Matrix.rand(5, 5, sparse=True)         # Random sparse matrix

# Matrix operations
result = A * B                             # Matrix product
transposed = A.H                           # Conjugate transpose
norm_val = Matrix.norm(A)                  # Matrix norm

# MATLAB-like indexing
A[0, 1] = 10                              # Modify an element
row = A[0, :]                             # Extract a row
col = A[:, 1]                             # Extract a column

# Solving a linear system Ax = b
x = Matrix.backslash(A.H * A, A.H * B)    # Least squares
```

## 🚀 New: Copy-on-Write (COW)

PyMatCOW integrates an advanced Copy-on-Write system that automatically optimizes memory usage:

```python
# Creating a large matrix
A = Matrix.rand(2000, 2000)  # ~32MB

# Copies share data until modified
B = Matrix(A)  # Instant, no memory copy
C = Matrix(A)  # Also shares data with A

# Modification automatically triggers a copy
B[0, 0] = 999  # Only B is copied, A and C remain shared

# Memory usage analysis
print("COW state of A:", A.is_cow_active())
print("COW state of B:", B.is_cow_active())

# Diagnostic tools
from PyMatCOW import memory_usage_info
memory_usage_info([A, B, C])
```

### Benefits of COW

- **Memory savings**: copies share data as long as no modification is made
- **Performance**: instant copying of large matrices
- **Transparency**: works automatically, no code changes needed
- **Safety**: guarantees data isolation upon modification

## Detailed documentation

### Creating matrices

```python
# Different ways to create matrices
A = Matrix([[1, 2], [3, 4]])              # List of lists → 2x2 matrix
v = Matrix([1, 2, 3])                     # List → 1x3 row vector
B = Matrix(np.array([[1], [2], [3]]))     # NumPy array → 3x1 column vector

# Matrix generators
zeros = Matrix.zeros(3, 4)                # 3x4 matrix of zeros
ones = Matrix.ones(2, 2)                  # 2x2 matrix of ones
eye = Matrix.eye(5, k=1)                  # 5x5 matrix, ones on the super-diagonal
rand = Matrix.rand(3, 3)                  # 3x3 random matrix [0,1]
randn = Matrix.randn(2, 4)                # 2x4 Gaussian matrix N(0,1)

# Sparse matrices
sparse_eye = Matrix.eye(1000, sparse=True)        # 1000x1000 sparse identity
sparse_rand = Matrix.rand(100, 100, sparse=True, density=0.05)  # 5% fill

# Complex matrices
complex_rand = Matrix.rand(3, 3, dtype=complex)   # Random complex matrix
complex_randn = Matrix.randn(3, 3, dtype=complex) # Gaussian complex matrix
```

### Advanced indexing and slicing

```python
A = Matrix.rand(5, 5)

# Accessing elements
element = A[2, 3]                         # Element (2,3)
A[1, 1] = 42                             # Modification (triggers COW if needed)

# Slicing with optimized COW
row = A[2, :]                            # Full row 2 (COW view if possible)
col = A[:, 1]                            # Full column 1 (COW view if possible)
submatrix = A[1:4, 0:3]                  # 3x3 submatrix (COW view if possible)

# Advanced indexing
selected = A[[0, 2, 4], [1, 3]]          # Specific elements
A[:, 0] = [1, 2, 3, 4, 5]               # Column assignment (automatic COW)

# Smart conversion of MATLAB formats
A[:, 0] = [[1], [2], [3], [4], [5]]     # Accepts MATLAB column formats
A[0, :] = [[1, 2, 3, 4, 5]]             # Accepts MATLAB row formats
```

### Matrix operations

```python
A = Matrix.randn(3, 3)
B = Matrix.randn(3, 3)
v = Matrix.randn(3, 1)

# Basic operations
C = A + B                                # Addition
C = A - B                                # Subtraction
C = A * B                                # Matrix product
C = A * 2.5                              # Product by scalar
C = A / 2.0                              # Division by scalar

# In-place operations with COW
A += B                                   # In-place addition (automatic COW)
A -= 2.5                                 # In-place subtraction (automatic COW)

# Advanced operations
At = A.H                                 # Conjugate transpose
abs_A = abs(A)                           # Absolute value (abs() overload)
neg_A = -A                               # Unary negation
norm_2 = Matrix.norm(A)                  # 2-norm
norm_inf = Matrix.norm(A, np.inf)        # Infinity norm
trace_val = A.trace()                    # Trace
det_val = A.det()                        # Determinant
rank_val = A.rank                        # Rank (property)
```

### Comprehensive mathematical functions

```python
A = Matrix.rand(3, 3) * 2 - 1  # Values in [-1, 1]

# Trigonometric functions
sin_A = A.sin() or sin_A = Matrix.sin(A)
cos_A = A.cos()
tan_A = A.tan()

# Inverse trigonometric functions
asin_A = A.asin() or asin_A = Matrix.asin(A)
acos_A = A.acos()
atan_A = A.atan()

# atan2 function (two arguments)
angle = Matrix.atan2(A[:, 0], A[:, 1])   # Angle in polar coordinates

# Other functions
abs_A = A.abs()  or abs_A = Matrix.abs(A) # Absolute value
exp_A = A.exp()                           # Exponential

# Complex matrices
A_complex = Matrix.randn(3, 3, dtype=complex)
real_part = A_complex.real               # Real part
imag_part = A_complex.imag               # Imaginary part
```

### MATLAB-like statistics and reductions

```python
A = Matrix.randn(4, 5)

# Default reductions (first non-singleton dimension, as in MATLAB)
max_val = A.max()  or max_val = Matrix.max(A) # Maximum per column → 1x5 row vector
min_val = A.min()                             # Minimum per column → 1x5 row vector
sum_val = A.sum()                             # Sum per column → 1x5 row vector

# Reductions with a specified dimension
max_rows = A.max(dim=1)                  # Maximum per row → 4x1 column vector
sum_cols = A.sum(dim=0)                  # Sum per column (explicit)

# For a vector
v = Matrix.randn(5, 1)
max_scalar = v.max()                     # Returns a scalar

# Sparse matrix support
sparse_A = Matrix.rand(1000, 1000, sparse=True, density=0.01)
sparse_sum = sparse_A.sum()              # Efficient computation for sparse matrices
```

### Diagonal matrices and diag()

```python
# Creating a diagonal matrix from a vector
v = Matrix([1, 2, 3, 4])
D = Matrix.diag(v)                       # 4x4 matrix with v on the diagonal
D_up = Matrix.diag(v, k=1)              # v on the super-diagonal

# Extracting a diagonal from a matrix
A = Matrix.randn(5, 5)
main_diag = Matrix.diag(A)               # Main diagonal → column vector
upper_diag = Matrix.diag(A, k=1)         # Super-diagonal → column vector
lower_diag = Matrix.diag(A, k=-1)        # Sub-diagonal → column vector
```

### Eigenvalues and eigenvectors

```python
A = Matrix.randn(5, 5)
A = A + A.H  # Make the matrix Hermitian

# All eigenvalues (dense matrices)
eigenvals, eigenvecs = A.eig()

# A few eigenvalues (dense or sparse matrices)
vals, vecs = A.eig(n=3, option='lm')     # 3 largest in magnitude
vals, vecs = A.eig(n=2, option='sm')     # 2 smallest in magnitude

# For sparse matrices (automatically optimized)
A_sparse = Matrix.rand(1000, 1000, sparse=True, density=0.01)
A_sparse = A_sparse + A_sparse.H
sparse_vals, sparse_vecs = A_sparse.eig(n=10, option='lm')
```

### Solving linear systems

```python
A = Matrix.randn(5, 5)
b = Matrix.randn(5, 1)

# Direct solve of Ax = b
x = Matrix.backslash(A, b)               # Uses the global function
x = A.backslash(b)                       # Class method

# Automatic dense/sparse support
A_sparse = Matrix.rand(1000, 1000, sparse=True, density=0.01)
b_sparse = Matrix.randn(1000, 1)
x_sparse = Matrix.backslash(A_sparse, b_sparse)  # Automatically uses spsolve

# Global backslash function with full format handling
from PyMatCOW import backslash
x = backslash(A, b)                      # Automatic type handling
```

## Optimized sparse matrices

PyMatCOW intelligently handles SciPy sparse matrices with specific optimizations:

```python
# Efficient creation of sparse matrices
A = Matrix.eye(1000, sparse=True)                    # Sparse identity matrix
B = Matrix.rand(1000, 1000, sparse=True, density=0.01)  # Random sparse matrix

# Operations preserve sparsity when beneficial
C = A + B                                           # Sparse result
D = A * B                                           # Optimized sparse product
norm_val = A.norm(2)                                # Sparse SVD computation for 2-norm

# Mathematical functions on sparse matrices
sin_sparse = A.sin()                                # Applied to non-zero elements
exp_sparse = B.exp()                                # Optimized for sparsity

# Statistics for sparse matrices
max_sparse = B.max()                                # Efficient maximum
rank_sparse = B.rank                                # Rank with sparse SVD if needed
```

## 🔧 COW diagnostic tools

PyMatCOW provides tools to analyze and optimize memory usage:

```python
from PyMatCOW import memory_usage_info, demonstrate_cow

# Creating several matrices with COW sharing
A = Matrix.rand(1000, 1000)
B = Matrix(A)  # Shares with A
C = Matrix(A)  # Shares with A
D = A[100:200, 100:200]  # View on a sub-region

# Detailed memory usage analysis
memory_usage_info([A, B, C, D])

# Individual COW state
print("COW state of A:", A.is_cow_active())
# Returns: {'is_view': False, 'has_children': True, 'is_modified': False,
#           'children_count': 3, 'has_parent': False}

# Full COW demonstration
demonstrate_cow()  # Interactive example of COW benefits
```

## Usage examples

### Conjugate Gradient algorithm with COW

```python
def cg(A, b, tol=1.0e-6):
    """COW-optimized conjugate gradient"""
    sz = A.shape
    assert sz[0] == sz[1]

    x = Matrix.rand(sz[0], 1, random_state=42)
    r = b - A * x  # COW avoids unnecessary copies
    p = Matrix(r)  # Initial sharing with r

    k = 0
    while Matrix.norm(r) > tol * Matrix.norm(b):
        k += 1
        a = (p.H * r) / (p.H * A * p)
        x += a * p  # In-place operation with COW
        r = b - A * x
        beta = -(p.H * A * r) / (p.H * A * p)
        p = r + beta * p

    return x, k

# Test with a positive-definite matrix
N = 100
A = Matrix.rand(N, N, random_state=42)
A = A + A.H + N * Matrix.eye(N)  # Make A positive-definite
b = Matrix.rand(N, 1, random_state=42)

x, iterations = cg(A, b)
print(f'Iterations: {iterations}, Residual: {Matrix.norm(b - A * x, np.inf)}')
```

### Spectral analysis with complex matrices

```python
# Complex Hermitian matrix
A = Matrix.randn(4, 4, dtype=complex)
A = A + A.H  # Make it Hermitian

# Compute eigenvalues (real for a Hermitian matrix)
eigenvals, eigenvecs = A.eig()
print("Eigenvalues:", eigenvals)
print("Real parts of the eigenvectors:")
print(eigenvecs.real)
print("Imaginary parts of the eigenvectors:")
print(eigenvecs.imag)

# Orthogonality check
Q = eigenvecs
QHQ = Q.H * Q
print("Orthogonality check (should be ≈ I):")
print(abs(QHQ - Matrix.eye(4, dtype=complex)))
```

### Data generation and analysis with memory optimization

```python
# Generating large matrices with COW
data = Matrix.randn(10000, 50)  # 100k points in 50D

# Creating views with COW for analysis
train_data = data[:8000, :]     # COW view on training data
test_data = data[8000:, :]      # COW view on test data

# Statistics (no memory copy thanks to COW)
train_means = train_data.sum(dim=0) / 8000    # Per-column means
train_stds = ((train_data - train_means).abs().sum(dim=0)) / 8000

# Normalization (triggers COW only when needed)
normalized_train = (train_data - train_means) / train_stds
normalized_test = (test_data - train_means) / train_stds

print("Memory analysis after normalization:")
memory_usage_info([data, train_data, test_data, normalized_train, normalized_test])
```

## Extended MATLAB compatibility

PyMatCOW faithfully reproduces MATLAB's behavior with extensions:

| MATLAB | PyMatCOW | Description |
|--------|---------|-------------|
| `A = [1 2; 3 4]` | `A = Matrix([[1, 2], [3, 4]])` | Matrix creation |
| `A(2,3)` | `A[1, 2]` | Indexing (0-based in Python) |
| `A(:,2)` | `A[:, 1]` | Column extraction |
| `A \ b` | `Matrix.backslash(A, b)` | Linear system solve |
| `max(A)` | `A.max()` | Maximum per column |
| `max(A, [], 2)` | `A.max(dim=1)` | Maximum per row |
| `norm(A,2)` | `A.norm(2)` | Matrix norm |
| `norm(A,'fro')` | `A.norm('fro')` | Frobenius norm |
| `eig(A)` | `A.eig()` | Eigenvalues/eigenvectors |
| `diag(v)` | `Matrix.diag(v)` | Diagonal matrix |
| `diag(A,k)` | `Matrix.diag(A, k)` | Diagonal extraction |
| `eye(n)` | `Matrix.eye(n)` | Identity matrix |
| `zeros(m,n)` | `Matrix.zeros(m, n)` | Matrix of zeros |
| `ones(m,n)` | `Matrix.ones(m, n)` | Matrix of ones |
| `rand(m,n)` | `Matrix.rand(m, n)` | Random matrix |
| `randn(m,n)` | `Matrix.randn(m, n)` | Gaussian matrix |
| `sin(A)` | `A.sin()` | Element-wise sine |
| `abs(A)` | `A.abs()` or `abs(A)` | Absolute value |
| `A += B` | `A += B` | **In-place addition (new)** |
| `real(A)` | `A.real` | **Real part (new)** |
| `imag(A)` | `A.imag` | **Imaginary part (new)** |
| `atan2(Y,X)` | `Matrix.atan2(Y, X)` | **atan2 function (new)** |
| `A^n`           | `A ^ n`                | Matrix power |
| `A.^n`          | `A ** n`               | Element-wise power |
| `c.^A`          | `c ** A`               | Scalar to the power of a matrix |
| `exp(A)`        | `A.exp()`              | Element-wise exponential |
| `tan(A)`        | `A.tan()`              | Element-wise tangent |
| `A \ b`        | `A // b`               | Linear system solve (operator) |

## Performance and memory optimization

### Comparison with/without COW

```python
import time

# COW performance test
A = Matrix.rand(2000, 2000)  # ~32MB

# COW copy (instant)
start = time.time()
B = Matrix(A)
print(f"COW copy: {time.time() - start:.6f}s")  # ~0.000001s

# Forced copy (slow)
start = time.time()
C = A.copy()
print(f"Force copy: {time.time() - start:.3f}s")  # ~0.1s

# Memory savings with COW
matrices = [Matrix(A) for _ in range(10)]  # 10 "copies"
memory_usage_info(matrices)  # Shows memory sharing
```

### Usage recommendations

1. **Use COW by default**: copies are automatically optimized
2. **Force a copy** if you know you'll be making many modifications: `A.copy()`
3. **Monitor the COW state** with `is_cow_active()` for debugging
4. **Prefer sparse matrices** for large, sparsely populated matrices
5. **Use in-place operations** (`+=`, `-=`) to avoid allocations

## Advanced diagnostic API

```python
# Detailed analysis of a matrix
A = Matrix.rand(100, 100)
B = Matrix(A)

print("Detailed COW information:")
print(f"A: {A.is_cow_active()}")
print(f"B: {B.is_cow_active()}")

# Modification and its impact on COW
B[0, 0] = 999
print(f"After modifying B: {B.is_cow_active()}")
print(f"Impact on A: {A.is_cow_active()}")

# Checking data independence
print(f"A[0,0] = {A[0,0]} (unchanged)")
print(f"B[0,0] = {B[0,0]} (modified)")
```

## License

This project is licensed under the MIT License.

## Contributing

Contributions are welcome! Feel free to:

1. Fork the project
2. Create a branch for your feature (`git checkout -b feature/new-feature`)
3. Commit your changes (`git commit -am 'Add a new feature'`)
4. Push to the branch (`git push origin feature/new-feature`)
5. Open a Pull Request

### Priority contribution areas

- Extension of mathematical functions
- Optimizations for very sparse matrices
- Support for new matrix formats
- Improvements to the COW diagnostic algorithms
- Additional documentation and examples

## Contact

For any questions or suggestions:
- **Author:** Jean-Christophe Toussaint
- **Affiliation:** Grenoble-INP Phelma

---

*PyMatCOW - Bringing MATLAB syntax to Python's scientific computing ecosystem with advanced memory optimization*
