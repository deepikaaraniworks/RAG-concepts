import math
import statistics
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("MathStatsMCP")

# 1. Power / Exponent
@mcp.tool()
def power(base: float, exponent: float) -> float:
    """Raise base to the power of exponent."""
    return math.pow(base, exponent)

# 2. Factorial
@mcp.tool()
def factorial(n: int) -> int:
    """Calculate the factorial (n!) of a non-negative integer."""
    if n < 0:
        raise ValueError("Factorial is not defined for negative numbers.")
    return math.factorial(n)

# 3. Greatest Common Divisor (GCD)
@mcp.tool()
def gcd(a: int, b: int) -> int:
    """Find the Greatest Common Divisor of two integers."""
    return math.gcd(a, b)

# 4. Least Common Multiple (LCM)
@mcp.tool()
def lcm(a: int, b: int) -> int:
    """Find the Least Common Multiple of two integers."""
    return math.lcm(a, b)

# 5. Prime Number Checker
@mcp.tool()
def is_prime(n: int) -> bool:
    """Check if an integer is a prime number."""
    if n < 2:
        return False
    for i in range(2, int(math.isqrt(n)) + 1):
        if n % i == 0:
            return False
    return True

# 6. Mean (Average)
@mcp.tool()
def mean(numbers: list[float]) -> float:
    """Calculate the arithmetic mean (average) of a list of numbers."""
    if not numbers:
        raise ValueError("List cannot be empty.")
    return statistics.mean(numbers)

# 7. Median
@mcp.tool()
def median(numbers: list[float]) -> float:
    """Calculate the median (middle value) of a list of numbers."""
    if not numbers:
        raise ValueError("List cannot be empty.")
    return statistics.median(numbers)

# 8. Standard Deviation
@mcp.tool()
def standard_deviation(numbers: list[float]) -> float:
    """Calculate the sample standard deviation of a list of numbers."""
    if len(numbers) < 2:
        raise ValueError("Need at least two numbers.")
    return round(statistics.stdev(numbers), 4)

# 9. Quadratic Equation Solver (ax^2 + bx + c = 0)
@mcp.tool()
def solve_quadratic(a: float, b: float, c: float) -> dict:
    """Solve a quadratic equation ax^2 + bx + c = 0 for real roots."""
    if a == 0:
        raise ValueError("Coefficient 'a' cannot be zero.")
    d = (b ** 2) - (4 * a * c)
    if d < 0:
        return {"status": "No real roots", "discriminant": d}
    r1 = (-b + math.sqrt(d)) / (2 * a)
    r2 = (-b - math.sqrt(d)) / (2 * a)
    return {"root_1": round(r1, 4), "root_2": round(r2, 4)}

# 10. Percentage Change
@mcp.tool()
def percentage_change(old_value: float, new_value: float) -> str:
    """Calculate the percentage increase or decrease from old_value to new_value."""
    if old_value == 0:
        raise ValueError("Old value cannot be zero.")
    change = ((new_value - old_value) / old_value) * 100
    return f"{change:+.2f}%"

if __name__ == "__main__":
    mcp.run()
