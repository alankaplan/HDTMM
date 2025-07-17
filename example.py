#!/usr/bin/env python3
import numpy as np

from hdtmm.model import HDTMM
from hdtmm.distributions import (
    CategoricalDist,
    ZeroInflatedGammaDist,
    OrderedDist,
    RealDist
)

# 1) Define the same model schema
model_def = {
    'var1': (CategoricalDist,        None, None, None),
    'var2': (ZeroInflatedGammaDist,  None, None, None),
    'var3': (OrderedDist,             1,    8,    None),
    'var4': (RealDist,               None, None, None),
}

# 2) Build ground‐truth HDTMM and manually assign π and components

pi_true = np.array([0.7, 0.2, 0.1])

# var1: CategoricalDist(missp, probs)
var1_comps = [
    CategoricalDist(missp=0.1, probs={'A': 0.1, 'B': 0.9}),
    CategoricalDist(missp=0.2, probs={'A': 0.9, 'B': 0.1}),
    CategoricalDist(missp=0.1, probs={'A': 0.5, 'B': 0.5}),
]

# var2: ZeroInflatedGammaDist(missp, p_zero, shape, scale)
var2_comps = [
    ZeroInflatedGammaDist(missp=0.1, p_zero=0.2, shape=2, scale=2),
    ZeroInflatedGammaDist(missp=0.2, p_zero=0.1, shape=5, scale=1),
    ZeroInflatedGammaDist(missp=0.1, p_zero=0.2, shape=1, scale=2),
]

# var3: OrderedDist(missp, mu, var, minv, maxv)
var3_comps = [
    OrderedDist(missp=0.1, mu=3, var=1,  minv=1, maxv=8),
    OrderedDist(missp=0.2, mu=6, var=1,  minv=1, maxv=8),
    OrderedDist(missp=0.1, mu=4, var=9,  minv=1, maxv=8),
]

# var4: RealDist(missp, mu, var)
var4_comps = [
    RealDist(missp=0.1, mu=10, var=9),
    RealDist(missp=0.2, mu=20, var=9),
    RealDist(missp=0.1, mu=30, var=100),
]

model = HDTMM(model_def, M=3)
model.initial_pi = pi_true
model.components = {
    'var1': var1_comps,
    'var2': var2_comps,
    'var3': var3_comps,
    'var4': var4_comps,
}

print("Total free parameters:", model.num_params)


# 3) Sample data
print("Sampling data …")
data = model.sample(10_000, seed=1)
print(data.head())

data.to_csv('ex_data.csv', index=False)

# 4) Fit a fresh HDTMM
print("\nEstimating model from data …")
model_est = HDTMM(model_def, M=3)
model_est.fit(data, tol=1e-6, max_iter=500, verbose=True, seed=1)
model_est.save('model_est')

# 5) Compare π
print("\nMixing weights (π):")
print("  True:", pi_true)
print("  Est :", model_est.initial_pi)


# 6) Align components by nearest π
mapping = [
    int(np.argmin(np.abs(model_est.initial_pi - pi_true[i])))
    for i in range(3)
]


# 7) Detailed parameter comparison
print("\nComponent‐wise parameter comparison:")
for i_true, i_est in enumerate(mapping):
    print(f"\n--- Component #{i_true+1} ---")
    print(f" π   true {pi_true[i_true]:.3f} | est {model_est.initial_pi[i_est]:.3f}")

    for var in ['var1', 'var2', 'var3', 'var4']:
        gt = model.components[var][i_true]
        es = model_est.components[var][i_est]

        print(f"\n {var}:")
        print(f"   missp  true {gt.missp:.3f} | est {es.missp:.3f}")

        if var == 'var1':
            for cat in sorted(gt.probs):
                print(f"   Pr({cat})  true {gt.probs[cat]:.3f} | est {es.probs.get(cat,0):.3f}")

        elif var == 'var2':
            print(f"   p_zero true {gt.p_zero:.3f} | est {es.p_zero:.3f}")
            print(f"   shape  true {gt.shape:.3f} | est {es.shape:.3f}")
            print(f"   scale  true {gt.scale:.3f} | est {es.scale:.3f}")

        elif var == 'var3':
            print(f"   μ      true {gt.mu:.3f} | est {es.mu:.3f}")
            print(f"   var    true {gt.var:.3f} | est {es.var:.3f}")

        elif var == 'var4':
            print(f"   μ      true {gt.mu:.3f} | est {es.mu:.3f}")
            print(f"   var    true {gt.var:.3f} | est {es.var:.3f}")

#(selected, KL_list) = model_est.varSub(data)
#print('Variable importance order')
#print(selected)
#print('KL metric')
#print(KL_list)

kl_full, kl = model_est.kl_posterior_split(data=data)
print('uniform')
print(np.log2(3))
print('ent initial')
pinit = model_est.initial_pi
kl_init = -1*np.log2(np.exp(1))*np.sum(pinit * np.log(pinit))
print(kl_init)
print('kl full')
print(kl_full)
print('kl each')
print(kl)

print("Sampling data …")
data_pred = model.sample(10_000, seed=1)
pred = model_est.conditional_predict(data=data_pred, given=['var1', 'var2', 'var3'])
print(pred)

err = np.mean(np.abs(data_pred['var4'] - pred['var4']))
popavg = np.mean(data['var4'])
err_baseline = np.mean(np.abs(data_pred['var4'] - popavg))

print('baseline error:')
print(err_baseline)
print('model error:')
print(err)

pred = model_est.conditional_predict(data=data_pred, given=['var4'])
print(pred)

# Creating object from type file
model_est2 = HDTMM.from_file('types', M=3)
model_est2.fit(data, tol=1e-6, max_iter=500, verbose=True, seed=1)
