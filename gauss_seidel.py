"""Metodo de Gauss-Seidel para sistemas lineales.

Este archivo contiene una implementacion general para resolver sistemas
lineales de la forma A x = b usando el metodo iterativo de Gauss-Seidel.

No usa librerias externas. Se puede ejecutar con Python 3:
    python3 gauss_seidel.py
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose, sqrt


Matrix = list[list[float]]
Vector = list[float]


@dataclass
class GaussSeidelResult:
    """Resultado de una ejecucion del metodo."""

    solution: Vector
    iterations: int
    converged: bool
    final_error: float
    residual_norm: float
    errors: list[float]


def validate_system(A: Matrix, b: Vector) -> None:
    """Valida que A y b formen un sistema lineal compatible."""

    if not A:
        raise ValueError("A no puede estar vacia.")

    n = len(A)
    if any(len(row) != n for row in A):
        raise ValueError("A debe ser una matriz cuadrada.")

    if len(b) != n:
        raise ValueError("La dimension de b debe coincidir con A.")

    if any(isclose(A[i][i], 0.0, abs_tol=1e-15) for i in range(n)):
        raise ValueError("La diagonal principal de A no puede contener ceros.")


def identity_matrix(n: int) -> Matrix:
    """Devuelve la matriz identidad de orden n."""

    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def matrix_vector_product(A: Matrix, x: Vector) -> Vector:
    """Calcula el producto A x."""

    return [sum(a_ij * x_j for a_ij, x_j in zip(row, x)) for row in A]


def matrix_product(A: Matrix, B: Matrix) -> Matrix:
    """Calcula el producto de matrices A B."""

    rows = len(A)
    cols = len(B[0])
    inner = len(B)
    return [
        [sum(A[i][k] * B[k][j] for k in range(inner)) for j in range(cols)]
        for i in range(rows)
    ]


def subtract_vectors(a: Vector, b: Vector) -> Vector:
    """Calcula a - b."""

    return [a_i - b_i for a_i, b_i in zip(a, b)]


def infinity_norm_vector(vector: Vector) -> float:
    """Calcula la norma infinito de un vector."""

    return max(abs(value) for value in vector)


def infinity_norm_matrix(A: Matrix) -> float:
    """Calcula la norma infinito de una matriz."""

    return max(sum(abs(value) for value in row) for row in A)


def euclidean_norm(vector: Vector) -> float:
    """Calcula la norma euclidea de un vector."""

    return sqrt(sum(value * value for value in vector))


def is_strictly_diagonally_dominant(A: Matrix) -> bool:
    """Indica si A es estrictamente diagonal dominante por filas."""

    for i, row in enumerate(A):
        diagonal = abs(row[i])
        off_diagonal_sum = sum(abs(value) for j, value in enumerate(row) if j != i)
        if diagonal <= off_diagonal_sum:
            return False

    return True


def inverse_matrix(A: Matrix) -> Matrix:
    """Calcula la inversa de A con eliminacion de Gauss-Jordan.

    Se usa para estimar el numero de condicion. Para el proyecto, con sistemas
    de orden 10 o similar, este procedimiento es suficiente y facil de explicar.
    """

    n = len(A)
    augmented = [A[i][:] + identity_matrix(n)[i] for i in range(n)]

    for column in range(n):
        pivot_row = max(range(column, n), key=lambda row: abs(augmented[row][column]))
        pivot = augmented[pivot_row][column]

        if isclose(pivot, 0.0, abs_tol=1e-15):
            raise ValueError("La matriz no es invertible.")

        if pivot_row != column:
            augmented[column], augmented[pivot_row] = augmented[pivot_row], augmented[column]

        pivot = augmented[column][column]
        augmented[column] = [value / pivot for value in augmented[column]]

        for row in range(n):
            if row == column:
                continue

            factor = augmented[row][column]
            augmented[row] = [
                current - factor * pivot_value
                for current, pivot_value in zip(augmented[row], augmented[column])
            ]

    return [row[n:] for row in augmented]


def condition_number_infinity(A: Matrix) -> float:
    """Calcula el numero de condicion usando norma infinito."""

    A_inverse = inverse_matrix(A)
    return infinity_norm_matrix(A) * infinity_norm_matrix(A_inverse)


def forward_substitution(L: Matrix, b: Vector) -> Vector:
    """Resuelve L x = b para una matriz triangular inferior L."""

    n = len(L)
    x = [0.0 for _ in range(n)]

    for i in range(n):
        previous_sum = sum(L[i][j] * x[j] for j in range(i))
        x[i] = (b[i] - previous_sum) / L[i][i]

    return x


def gauss_seidel_iteration_matrix(A: Matrix) -> Matrix:
    """Calcula la matriz de iteracion de Gauss-Seidel.

    Si A = D + L + U, entonces:
        x(k+1) = -(D + L)^(-1) U x(k) + (D + L)^(-1) b

    La matriz de iteracion es:
        T = -(D + L)^(-1) U
    """

    n = len(A)
    lower_with_diagonal = [
        [A[i][j] if j <= i else 0.0 for j in range(n)] for i in range(n)
    ]
    upper = [[A[i][j] if j > i else 0.0 for j in range(n)] for i in range(n)]

    columns: list[Vector] = []
    for column in range(n):
        right_side = [-upper[row][column] for row in range(n)]
        columns.append(forward_substitution(lower_with_diagonal, right_side))

    return [[columns[column][row] for column in range(n)] for row in range(n)]


def estimate_spectral_radius(
    matrix: Matrix,
    max_iterations: int = 1000,
    tolerance: float = 1e-12,
) -> float:
    """Estima el radio espectral mediante iteracion de potencias.

    Esta estimacion funciona bien para el ejemplo del proyecto porque la matriz
    de iteracion tiene un autovalor dominante. Si el valor estimado es menor
    que 1, se toma como evidencia numerica de convergencia.
    """

    n = len(matrix)
    vector = [1.0 for _ in range(n)]
    previous_estimate = 0.0

    for _ in range(max_iterations):
        product = matrix_vector_product(matrix, vector)
        norm = euclidean_norm(product)

        if isclose(norm, 0.0, abs_tol=1e-15):
            return 0.0

        vector = [value / norm for value in product]
        next_product = matrix_vector_product(matrix, vector)
        estimate = abs(sum(v_i * p_i for v_i, p_i in zip(vector, next_product)))

        if abs(estimate - previous_estimate) < tolerance:
            return estimate

        previous_estimate = estimate

    return previous_estimate


def analyze_matrix(A: Matrix) -> dict[str, float | bool]:
    """Calcula informacion util antes de aplicar Gauss-Seidel."""

    iteration_matrix = gauss_seidel_iteration_matrix(A)
    radius_estimate = estimate_spectral_radius(iteration_matrix)

    return {
        "condition_number_infinity": condition_number_infinity(A),
        "strict_diagonal_dominance": is_strictly_diagonally_dominant(A),
        "spectral_radius_estimate": radius_estimate,
        "convergence_by_spectral_radius": radius_estimate < 1.0,
    }


def gauss_seidel(
    A: Matrix,
    b: Vector,
    x0: Vector | None = None,
    tolerance: float = 1e-8,
    max_iterations: int = 1000,
) -> GaussSeidelResult:
    """Resuelve A x = b usando el metodo de Gauss-Seidel.

    El criterio de corte usa la norma infinito de la diferencia entre dos
    aproximaciones consecutivas:
        ||x(k+1) - x(k)||_inf < tolerance
    """

    validate_system(A, b)

    n = len(b)
    x = [0.0 for _ in range(n)] if x0 is None else [float(value) for value in x0]

    if len(x) != n:
        raise ValueError("x0 debe tener la misma dimension que b.")

    errors: list[float] = []
    converged = False

    for iteration in range(1, max_iterations + 1):
        previous_x = x[:]

        for i in range(n):
            lower_sum = sum(A[i][j] * x[j] for j in range(i))
            upper_sum = sum(A[i][j] * previous_x[j] for j in range(i + 1, n))
            x[i] = (b[i] - lower_sum - upper_sum) / A[i][i]

        error = infinity_norm_vector(subtract_vectors(x, previous_x))
        errors.append(error)

        if error < tolerance:
            converged = True
            break

    residual = subtract_vectors(matrix_vector_product(A, x), b)
    residual_norm = infinity_norm_vector(residual)
    final_error = errors[-1] if errors else 0.0

    return GaussSeidelResult(
        solution=x,
        iterations=iteration,
        converged=converged,
        final_error=final_error,
        residual_norm=residual_norm,
        errors=errors,
    )


def build_order_10_example() -> tuple[Matrix, Vector, Vector]:
    """Construye un sistema de orden 10 con solucion conocida.

    La matriz elegida es tridiagonal y estrictamente diagonal dominante, por
    lo que Gauss-Seidel converge. Se define una solucion exacta y luego se
    calcula b = A x_exacta para poder verificar el resultado numerico.
    """

    n = 10
    A = [[0.0 for _ in range(n)] for _ in range(n)]

    for i in range(n):
        A[i][i] = 4.0
        if i > 0:
            A[i][i - 1] = -1.0
        if i < n - 1:
            A[i][i + 1] = -1.0

    exact_solution = [float(value) for value in range(1, n + 1)]
    b = matrix_vector_product(A, exact_solution)
    return A, b, exact_solution


def print_matrix_analysis(analysis: dict[str, float | bool]) -> None:
    """Muestra el analisis previo del sistema."""

    print("Analisis previo de la matriz A")
    print("--------------------------------")
    print(f"Numero de condicion en norma infinito: {analysis['condition_number_infinity']:.6f}")
    print(
        "Dominancia diagonal estricta: "
        f"{'si' if analysis['strict_diagonal_dominance'] else 'no'}"
    )
    print(f"Estimacion del radio espectral de T_GS: {analysis['spectral_radius_estimate']:.6f}")
    print(
        "Convergencia por radio espectral estimado: "
        f"{'si' if analysis['convergence_by_spectral_radius'] else 'no'}"
    )


def print_result(result: GaussSeidelResult, exact_solution: Vector) -> None:
    """Muestra la solucion obtenida y la comparacion con la solucion exacta."""

    absolute_error = [abs(approx - exact) for approx, exact in zip(result.solution, exact_solution)]

    print("\nResultado de Gauss-Seidel")
    print("-------------------------")
    print(f"Convergio: {'si' if result.converged else 'no'}")
    print(f"Iteraciones: {result.iterations}")
    print(f"Error final entre iteraciones: {result.final_error:.12e}")
    print(f"Norma infinito del residuo ||Ax-b||: {result.residual_norm:.12e}")

    print("\nSolucion aproximada:")
    for index, value in enumerate(result.solution, start=1):
        print(f"x{index:02d} = {value:.10f}")

    print("\nComparacion con solucion exacta del ejemplo:")
    for index, (approx, exact, error) in enumerate(
        zip(result.solution, exact_solution, absolute_error), start=1
    ):
        print(
            f"x{index:02d}: aproximada={approx:.10f}, "
            f"exacta={exact:.10f}, error={error:.3e}"
        )


def main() -> None:
    """Ejecuta un ejemplo completo de orden 10."""

    A, b, exact_solution = build_order_10_example()

    analysis = analyze_matrix(A)
    print_matrix_analysis(analysis)

    result = gauss_seidel(A, b, tolerance=1e-10, max_iterations=500)
    print_result(result, exact_solution)


if __name__ == "__main__":
    main()
