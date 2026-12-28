# Find a formula from 15 pairs of numbers

Suppose you know the values of $y$ at 15 different inputs $u$. How do you find a fraction that fits all 15 pairs?

Run the [example](../examples/fraction.py) from the repository root. It uses SymPy so you can follow the calculation with exact fractions.

```sh
uv run examples/fraction.py
```

Start with three columns: $1$, $u$ and $u^2$. Multiply each by $y$ and keep the original columns too. Now you have six columns, but only five are independent. If you add them with the right weights, every row sums to zero.

| Column | $1$ | $u$ | $u^2$ | $y$ | $uy$ | $u^2y$ |
|---|---:|---:|---:|---:|---:|---:|
| Weight | 12 | 0 | 3 | −4 | −4 | −1 |

Group the terms that contain $y$:

$$12 + 3u^2 = y(4 + 4u + u^2).$$

Divide by the expression in parentheses to get the formula:

$$y = \frac{3(u^2+4)}{(u+2)^2}.$$

The example checks the result on 32 more inputs using exact fractions. When it shuffles the $y$ values, the six columns become independent.
