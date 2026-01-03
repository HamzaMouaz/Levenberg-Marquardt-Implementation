import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ------------------------------
# 1. Génération des données         --J’utilise des données synthétiques afin de contrôler la vérité 
#                                   terrain et évaluer objectivement la performance de l’algorithme.
# ------------------------------
np.random.seed(42)

x = np.linspace(0, 4, 50)
a_true, b_true = 2.5, 1.3
y = a_true * np.exp(b_true * x) + np.random.normal(0, 0.5, x.shape)

# ------------------------------
# 2. Définition du modèle           -- ici j'ai utilisé un modlee non lineaire pour l'utilisation 
#                                       de LM
# ------------------------------
def model(x, a, b):
    return a * np.exp(b * x)

# ------------------------------
# 3. Implémentation manuelle LM (déjà développée)
# ------------------------------
def residuals(theta, x, y):        # ici la fonction pour calculer les difference entre y et fx point 
                                   # par point, car LM cerche a minimiser cette difference
    return y - model(x, *theta)

def jacobian(theta, x):     # Le Jacobien permet : d’approximer la Hessienne,
                            # & de calculer la direction de mise à jour
    a, b = theta
    J = np.zeros((x.size, 2))
    J[:, 0] = -np.exp(b * x)
    J[:, 1] = -a * x * np.exp(b * x)
    return J


#J’ai conçu l’algorithme de manière modulaire afin de pouvoir l’appliquer à d’autres 
# problèmes d’apprentissage.
def levenberg_marquardt(x, y, theta_init, lambd_init=0.01, max_iter=200, tol=1e-6,
                        residuals_func=None, jacobian_func=None):
    # Si aucune fonction de résidus n’est fournie,
    # on utilise celle définie par défaut pour le modèle exponentiel
    if residuals_func is None:
        residuals_func = residuals
    if jacobian_func is None:
        jacobian_func = jacobian

    # Initialisation des paramètres à partir du point de départ choisi
    theta = theta_init.copy()

    # Initialisation du paramètre de régularisation λ
    # λ contrôle le compromis entre Gauss–Newton et descente de gradient
    lambd = lambd_init
    # Liste pour stocker l’évolution de l’erreur quadratique
    errors = []

    # Boucle principale de l’algorithme LM
    for i in range(max_iter):
        # Calcul du vecteur des résidus r(θ)
        # r_i = y_i - f(x_i, θ)
        r = residuals_func(theta, x, y)
        # Calcul du Jacobien J(θ) des résidus
        J = jacobian_func(theta, x)
        
        # Approximation de la matrice Hessienne : H ≈ JᵀJ
        H = J.T @ J
        # Calcul du gradient du critère des moindres carrés : g = Jᵀr
        g = J.T @ r

        # Calcul de la mise à jour des paramètres selon Levenberg–Marquardt :
        # δ = −(JᵀJ + λI)⁻¹ Jᵀr
        # Le terme λI stabilise l’inversion et améliore la robustesse
        delta = -np.linalg.inv(H + lambd * np.eye(len(theta))) @ g

        # Mise à jour candidate des paramètres
        new_theta = theta + delta
        # Calcul des nouveaux résidus associés à new_theta
        new_r = residuals_func(new_theta, x, y)

        # Calcul de l’erreur quadratique avant mise à jour
        old_error = np.sum(r**2)
        # Calcul de l’erreur quadratique après mise à jour
        new_error = np.sum(new_r**2)
         # Sauvegarde de l’erreur pour analyse de la convergence
        errors.append(old_error)

        # Ajustement adaptatif de λ :
        # - si l’erreur diminue, on accepte la mise à jour
        #   et on réduit λ (comportement proche de Gauss–Newton)
        if new_error < old_error:
            lambd /= 10
            theta = new_theta
        # - sinon, on rejette la mise à jour
        #   et on augmente λ (comportement proche de la descente de gradient)
        else:
            lambd *= 10

        # Critère d’arrêt :
        # si la norme de la mise à jour devient très petite,
        # on considère que l’algorithme a convergé
        if np.linalg.norm(delta) < tol:
            break
        
    # Retour des paramètres optimisés et de l’historique des erreurs
    return theta, errors


theta_init = np.array([5,5])  # plus proche de la vraie solution

#theta_init = np.array([1.0, 0.5])
theta_LM, errors = levenberg_marquardt(x, y, theta_init)



# ------------------------------
# 4. Ajustement avec SciPy
# ------------------------------
popt, pcov = curve_fit(model, x, y, theta_init)

# ------------------------------
# 5. Résultats
# ------------------------------
print("=== Résultats de comparaison ===")
print(f"Paramètres réels : a = {a_true:.4f}, b = {b_true:.4f}")
print(f"LM manuel       : a = {theta_LM[0]:.4f}, b = {theta_LM[1]:.4f}")
print(f"SciPy curve_fit : a = {popt[0]:.4f}, b = {popt[1]:.4f}")

# ------------------------------
# 6. Visualisation comparative
# ------------------------------
plt.figure(figsize=(10, 6))

plt.scatter(x, y, color='blue', label="Données expérimentales")
plt.plot(x, model(x, a_true, b_true), '--', color='green', label="Modèle réel")
plt.plot(x, model(x, *theta_LM), color='red', label="Ajustement LM manuel")
plt.plot(x, model(x, *popt), color='purple', linestyle=':', label="Ajustement SciPy")

plt.title("Comparaison entre LM manuel et SciPy")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.show()

# ------------------------------
# 7. Évolution de l’erreur LM
# ------------------------------
plt.figure()
plt.semilogy(errors)
plt.title("Évolution de l’erreur (LM manuel)")
plt.xlabel("Itération")
plt.ylabel("Erreur quadratique")
plt.grid(True)
plt.show()
