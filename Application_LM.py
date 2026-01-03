import numpy as np
import matplotlib.pyplot as plt
import time

# ------------------------------
# 0. Import du LM du premier fichier
# ------------------------------
from main import levenberg_marquardt  # LM manuel importé

# ------------------------------
# 1. Génération d’un problème d’apprentissage
#    Modèle quadratique non linéaire
# ------------------------------
np.random.seed(42)
x = np.linspace(-2, 2, 50)
a_true, b_true, c_true = 1.5, -0.5, 2.0
y = a_true * x**2 + b_true * x + c_true + np.random.normal(0, 0.5, x.shape)

# ------------------------------
# 2. Wrappers pour le nouveau modèle   --Exprime le nouveau modèle sous la forme 𝑓(𝑥,𝜃)
# ------------------------------
def model_wrapper(x, theta):
    a, b, c = theta
    return a*x**2 + b*x + c

def residuals_wrapper(theta, x, y):
    return y - model_wrapper(x, theta)

def jacobian_wrapper(theta, x):
    a, b, c = theta
    J = np.zeros((len(x), 3))
    J[:,0] = -x**2
    J[:,1] = -x
    J[:,2] = -1
    return J

# ------------------------------
# 3. Exécution LM avec wrappers
# ------------------------------
theta_init = np.array([0.0, 0.0, 0.0])
start_time = time.time()
theta_est, errors = levenberg_marquardt(
    x, y, theta_init=theta_init,
    residuals_func=residuals_wrapper,
    jacobian_func=jacobian_wrapper
)
end_time = time.time()

# ------------------------------
# 4. Analyse des performances
# ------------------------------
# Erreur : RMSE
rmse = np.sqrt(np.mean((y - model_wrapper(x, theta_est))**2))
print("Paramètres estimés :", theta_est)
print("Paramètres réels   :", [a_true, b_true, c_true])
print("RMSE :", rmse)
print("Temps d'exécution :", end_time - start_time, "s")

# Robustesse : tester différentes initialisations
print("\nTest de robustesse : différentes initialisations")
inits = [np.array([0,0,0]), np.array([2,2,2]), np.array([-1,-1,1])]
for t0 in inits:
    t_est,_ = levenberg_marquardt(
        x, y, theta_init=t0,
        residuals_func=residuals_wrapper,
        jacobian_func=jacobian_wrapper
    )
    print(f"Init={t0} → converge vers {t_est}")

# ------------------------------
# 5. Visualisation
# ------------------------------
plt.figure(figsize=(10,6))
plt.scatter(x, y, label="Données bruitées")
plt.plot(x, model_wrapper(x, theta_est), color='red', label="LM ajusté")
plt.plot(x, model_wrapper(x, [a_true,b_true,c_true]), '--', color='green', label="Réel")
plt.title("Ajustement LM sur modèle quadratique")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.show()

plt.figure()
plt.semilogy(errors)
plt.title("Évolution de l'erreur (LM)")
plt.xlabel("Itération")
plt.ylabel("Erreur quadratique")
plt.grid(True)
plt.show()
