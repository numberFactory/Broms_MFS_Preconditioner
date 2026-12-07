import numpy as np
import matplotlib.pyplot as plt

f = lambda n: 12 + 10 * (n**2 - 1)
n = np.arange(2,14)
m = np.arange(1,13)

print(f(12)/f(11))

theta = f(n)/f(m)

plt.rcParams['lines.linewidth'] = 3

plt.figure()
plt.plot(n,theta, '-*')
plt.plot(n, 1.2*np.ones_like(n), 'r--')
plt.xlabel("Collocation Subdivision Frequency")
plt.ylabel("m/n Ratio")
plt.title("Icosphere source to collocation ratios")
plt.show()
