import numpy as np
from scipy.stats import norm 

def Black_Scholes(S,K,T,r,sigma):
    d1_num = np.log(S/K) + (r+ 0.5* sigma**2)*T
    d1_denom = sigma * np.sqrt(T)
    d1 = d1_num/d1_denom

    d2 = d1 - sigma * np.sqrt(T)

    C_callprice = S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    return C_callprice

def Generate_OptionData(n = 5000, seed=42):
    np.random.seed(seed)

    S=np.random.uniform(50,150,n)
    K=np.random.uniform(80,120,n)
    T=np.random.uniform(0.1,2.0,n)
    r=np.random.uniform(0.01,0.05,n)
    sigma=np.random.uniform(0.10,0.50,n)

    X=np.column_stack((S,K,T,r,sigma))
    y = Black_Scholes(S, K, T, r, sigma)
    return X,y

