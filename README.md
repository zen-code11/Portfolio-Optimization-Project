# Portfolio Optimization
This is the Portfolio Optimization Project which is done as a part of Operations Research Course. 

## Introduction
- We select 9 stocks/equity from BSE and 24K Gold as an asset.
- Here, we calculate the expected return rate and standard deviation of each stock based on the last 52W data.
- Standard deviation is based on the annualised volatility value as published by BSE.
- So our end goal is to minimise the total variability in investment.
- Then we get the objective function as a function of those constraints which we will solve by **Revised Simplex** method which we are going to code.

## Formulation
- Here n = 10 which means we are taking a total of 10 assets into consideration.
- Assets = i which varies from 1,....,n
- ***Decision Variables***:
   - xᵢ : Investment amount in asset i
   - wᵢ : Weight/fraction invested in each asset
- Relationship between weights and investment:
   - wᵢ = xᵢ / B
   - Σ xᵢ = B
   - B = total investment budget
- Returns = R₁, R₂, ..., Rₙ (where Rᵢ is the returns on asset i).
   - Also we can find the expected return of asset i by: E(Rᵢ) = rᵢ
   - So rᵢ also denotes the average return of asset i
   - Here R₁, R₂, ..., Rₙ are n random variables.
- ***Constraints***:
  1. Target Return Constraint: Σ rᵢ wᵢ  ≥  T
     - where T is the user defined target
     - rᵢ and wᵢ denote the average returns and weight of asset i
  2. Sum of Weights equals to 1.
     - Σ wᵢ = 1
  3. All weights are non-negative in nature.
     - wᵢ ≥ 0    for i = 1,2,...,n
     - This constraint prevents any short selling.
- Covariance(Σ) :
   - Σᵢⱼ = E[(Rᵢ − rᵢ)(Rⱼ − rⱼ)]   (since cov(X,Y) = E[(X − μₓ)(Y − μᵧ)])
   - The covariance matrix can be represented as Cov(Rᵢ,Rⱼ) in an n*n matrix where the principal diagonal contains the Var(R₁), Var(R₂),       ..., Var(Rₙ) as i=j and others have covariance between returns of different assets. Here i and j varie from 1,..,n
- ***Objective Function*** :
   - **Minimize  wᵀ Σ w**
   - Here w is a column matrix with weights w₁, w₂, ..., wₙ

 ## Resources
- Stock prices, charts and volatility values: https://www.nseindia.com/
