import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# ======= INPUT SECTION =======

returns = np.array([0.0159, 0.0149, 0.0151])  # Sec6, Sec7, Sec9
std_devs = np.array([0.07, 0.0568, 0.0552])
corr_matrix = np.array([
    [1.0, 0.28, 0.55],
    [0.28, 1.0, 0.25],
    [0.55, 0.25, 1.0]
])

cov_matrix = np.outer(std_devs, std_devs) * corr_matrix

# ======= FUNCTIONS =======

def portfolio_return(weights, returns):
    return np.dot(weights, returns)

def portfolio_volatility(weights, cov_matrix):
    return np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

def min_variance(weights, cov_matrix):
    return np.dot(weights.T, np.dot(cov_matrix, weights))

def weight_sum_constraint(weights):
    return np.sum(weights) - 1

# ======= EFFICIENT FRONTIER =======

target_returns = np.linspace(0.0149, 0.0159, 50)
efficient_risks = []

for target in target_returns:
    constraints = [
        {'type': 'eq', 'fun': weight_sum_constraint},
        {'type': 'eq', 'fun': lambda w, t=target: portfolio_return(w, returns) - t}
    ]
    bounds = tuple((0, 1) for _ in range(len(returns)))
    result = minimize(min_variance, x0=np.ones(3)/3, args=(cov_matrix,),
                      constraints=constraints, bounds=bounds)
    if result.success:
        risk = np.sqrt(result.fun)
        efficient_risks.append(risk)
    else:
        efficient_risks.append(np.nan)

# ======= GLOBAL MINIMUM VARIANCE PORTFOLIO =======

constraints = [{'type': 'eq', 'fun': weight_sum_constraint}]
bounds = tuple((0, 1) for _ in range(len(returns)))
result_gmv = minimize(min_variance, x0=np.ones(3)/3, args=(cov_matrix,),
                      constraints=constraints, bounds=bounds)
gmv_weights = result_gmv.x
gmv_return = portfolio_return(gmv_weights, returns)
gmv_risk = portfolio_volatility(gmv_weights, cov_matrix)

# ======= CONVERT TO PERCENTAGES =======

target_returns_pct = target_returns * 100
efficient_risks_pct = np.array(efficient_risks) * 100
gmv_return_pct = gmv_return * 100
gmv_risk_pct = gmv_risk * 100

# ======= OUTPUT =======

print("\nGlobal Minimum Variance Portfolio:")
print(f"Weights: Sec6={gmv_weights[0]*100:.2f}%, Sec7={gmv_weights[1]*100:.2f}%, Sec9={gmv_weights[2]*100:.2f}%")
print(f"Expected Return: {gmv_return_pct:.2f}%")
print(f"Standard Deviation: {gmv_risk_pct:.2f}%")

# ======= TABLE =======

df = pd.DataFrame({
    'Expected Return (%)': target_returns_pct,
    'Minimum Standard Deviation (%)': efficient_risks_pct
}).round(4)

print("\nEfficient Frontier Table (first 10 rows):")
print(df.head(10))

# ======= PLOT =======

plt.figure(figsize=(8,5))
plt.plot(efficient_risks_pct, target_returns_pct, 'b-', label='Efficient Frontier')
plt.scatter(efficient_risks_pct, target_returns_pct, color='blue', s=25)
plt.scatter(gmv_risk_pct, gmv_return_pct, color='red', marker='o', s=80, label='Min Variance Portfolio')

# Label every 10th data point on the curve
for i in range(0, len(df), 10):
    plt.text(efficient_risks_pct[i] + 0.02, target_returns_pct[i],
             f"{target_returns_pct[i]:.2f}%", fontsize=8)

plt.title('Efficient Frontier (3 Assets)')
plt.xlabel('Portfolio Risk (Standard Deviation %)')
plt.ylabel('Portfolio Expected Return (%)')
plt.legend()
plt.grid(True)
plt.show()
