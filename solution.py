import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution
from scipy.spatial import cKDTree



data = pd.read_csv("xy_data.csv")

x_data = data["x"].to_numpy()
y_data = data["y"].to_numpy()

data_points = np.column_stack((x_data, y_data))

print("Number of points:", len(data))



def curve(t, theta, M, X):

    # Convert degrees to radians
    theta_rad = np.radians(theta)

    exponential_term = (
        np.exp(M * np.abs(t))
        * np.sin(0.3 * t)
    )

    x = (
        t * np.cos(theta_rad)
        - exponential_term * np.sin(theta_rad)
        + X
    )

    y = (
        42
        + t * np.sin(theta_rad)
        + exponential_term * np.cos(theta_rad)
    )

    return x, y



t = np.linspace(6, 60, 5000)



def objective(parameters):

    theta, M, X = parameters

    predicted_x, predicted_y = curve(
        t,
        theta,
        M,
        X
    )

    predicted_points = np.column_stack(
        (predicted_x, predicted_y)
    )

    # Find closest predicted point to every CSV point
    tree = cKDTree(predicted_points)

    distances, _ = tree.query(
        data_points,
        p=1
    )

    # Mean L1 distance
    return np.mean(distances)


bounds = [
    (0, 50),       # theta
    (-0.05, 0.05), # M
    (0, 100)       # X
]



print("\nSearching for best parameters...")
print("This may take a little time...\n")

result = differential_evolution(
    objective,
    bounds=bounds,
    seed=42,
    popsize=12,
    maxiter=80,
    tol=1e-8,
    polish=True
)



theta, M, X = result.x

print("-----------------------------------------")
print("BEST PARAMETERS")
print("-----------------------------------------")

print(f"Theta = {theta:.6f} degrees")
print(f"M     = {M:.6f}")
print(f"X     = {X:.6f}")

print("-----------------------------------------")
print(f"Mean L1 distance = {result.fun:.6f}")
print("-----------------------------------------")


final_x, final_y = curve(
    t,
    theta,
    M,
    X
)



plt.figure(figsize=(10, 6))

plt.scatter(
    x_data,
    y_data,
    s=8,
    label="CSV data"
)

plt.plot(
    final_x,
    final_y,
    linewidth=2,
    label="Fitted curve"
)

plt.xlabel("x")
plt.ylabel("y")

plt.title(
    "FLAM R&D Assignment - Curve Fitting"
)

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "curve_fit.png",
    dpi=300
)

plt.show()