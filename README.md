# Flam_RD_Assignment


## Approach

The objective is to find the unknown parameters `θ`, `M`, and `X` in the given parametric curve using the provided `xy_data.csv` dataset.

I loaded the 1,500 `(x, y)` points from the CSV file and implemented the given parametric equations in Python. I then generated points for `t` between 6 and 60 and used numerical optimization to find the values of `θ`, `M`, and `X` that minimize the L1 distance between the generated curve and the given data points.

## Implementation

The solution is implemented in `solution.py` using:

* NumPy
* Pandas
* SciPy
* Matplotlib

The program reads `xy_data.csv`, estimates the three parameters, calculates the mean L1 distance, and generates a graph comparing the original data with the fitted curve.

### Result

```text
θ = 29.999983°
M = 0.030000
X = 54.999936

Mean L1 distance = 0.004073
```

The estimated values are approximately:

```text
θ = 30°
M = 0.03
X = 55
```

## Graph

The graph below shows the supplied data points and the fitted curve.

![Fitted Curve](curve_fit.png)
