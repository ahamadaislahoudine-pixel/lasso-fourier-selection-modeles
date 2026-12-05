# %%
# =============================================================================
# TP V - Statistique mathématique - Exercice 1
# Régression LASSO sur le jeu de données California Housing
# =============================================================================
#
# QUESTION 1 - Estimateur LASSO
# -----------------------------
# Modèle linéaire : Y = X beta + epsilon.
#
# - Moindres carrés ordinaires (MCO) :
#       beta_MCO = argmin_beta ||Y - X beta||_2^2
#   Tous les coefficients sont en général non nuls.
#
# - LASSO, pour un paramètre de régularisation lambda >= 0 :
#       beta_lambda = argmin_beta ( ||Y - X beta||_2^2 + lambda * ||beta||_1 )
#   avec ||beta||_1 = |beta_1| + ... + |beta_p|.
#
# Différences avec les MCO :
#   * la pénalité L1 "rétrécit" les coefficients vers 0 (biais, mais variance
#     plus faible) ;
#   * elle met certains coefficients EXACTEMENT à 0 : le LASSO fait donc aussi
#     de la SÉLECTION DE VARIABLES ;
#   * lambda = 0 redonne les MCO ; lambda très grand donne beta = 0.
#
# Remarque : scikit-learn minimise (1 / 2n) ||Y - X beta||^2 + alpha ||beta||_1,
# le paramètre "alpha" de Lasso joue donc le rôle de lambda (à une constante près).
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import Lasso, LassoCV
from sklearn.model_selection import KFold

# Dossier où l'on enregistre les figures (pour le README GitHub)
from pathlib import Path
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

# %%
# -----------------------------------------------------------------------------
# QUESTION 2 - Chargement des données
# -----------------------------------------------------------------------------
data = fetch_california_housing()
X, y = data.data, data.target          # X : 20 640 x 8 ; y : 20 640 valeurs
variables = data.feature_names         # noms des 8 variables explicatives

print(variables)
print(data.target)

#%%
# (a) Description du dataset
# Chaque ligne est un "block group" (petit quartier) de Californie (recensement 1990).
# Variable à expliquer y : valeur médiane des maisons du quartier (en 100 000 $).
# Variables explicatives :
#   MedInc     : revenu médian du quartier (en dizaines de milliers de $)
#   HouseAge   : âge médian des maisons
#   AveRooms   : nombre moyen de pièces par logement
#   AveBedrms  : nombre moyen de chambres par logement
#   Population : population du quartier
#   AveOccup   : nombre moyen d'occupants par logement
#   Latitude, Longitude : position géographique du quartier
print(data.DESCR)

# %%
# (b) Centrage-réduction : chaque colonne a une moyenne 0 et un écart-type 1.
# Indispensable pour le LASSO : la pénalité |beta_j| doit traiter toutes les
# variables de la même façon, quelle que soit leur unité.
X_scaled = (X - X.mean(axis=0, keepdims=True)) / X.std(axis=0, keepdims=True)

# %%
# (c) Chemins de régularisation : on trace chaque coefficient beta_j(lambda)
# pour 100 valeurs de lambda réparties sur une échelle log entre 10^-3 et 10^3.
lambdas = np.logspace(-3, 3, 100)
coefs = []      # coefficients estimés pour chaque lambda
eqm = []        # erreur quadratique moyenne (sur les données d'apprentissage)
for lambda_ in lambdas:
    lasso = Lasso(alpha=lambda_, max_iter=10000)   # modèle LASSO pour ce lambda
    lasso.fit(X_scaled, y)                         # estimation de beta
    coefs.append(lasso.coef_)
    y_pred = lasso.predict(X_scaled)               # valeurs ajustées
    eqm.append(((y - y_pred) ** 2).mean())

coefs = np.array(coefs)   # tableau 100 x 8 : une ligne par lambda
eqm = np.array(eqm)

# %%
# Graphique : coefficients (axe de gauche) et EQM (axe de droite) en fonction de log10(lambda)
plt.figure(figsize=(14, 6))

# Plot coeffs
ax1 = plt.gca()
for i, name in enumerate(variables):
    ax1.plot(np.log10(lambdas), coefs[:, i], label=name)
ax1.set_xlabel("$\\log_{10}(\\lambda)$")
ax1.set_ylabel("Coefficients", color="red")
ax1.tick_params(axis="y", labelcolor="red")

# Plot EQM
ax2 = ax1.twinx()
ax2.plot(np.log10(lambdas), eqm, "k--", label="EQM", linewidth=2)
ax2.set_ylabel("EQM", color="k")
ax2.tick_params(axis="y", labelcolor="k")

plt.title("Chemins de régularisation du LASSO")
plt.tight_layout()

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(
    lines1 + lines2, labels1 + labels2, bbox_to_anchor=(1.1, 1), loc="upper left"
)

plt.savefig(FIG / "ex1_chemins_regularisation.png", dpi=120, bbox_inches="tight")
plt.show()

# Lecture : quand lambda augmente, les coefficients tendent vers 0 un par un ;
# MedInc (revenu) est la dernière variable à disparaître : c'est la plus importante.
# Au-delà de lambda ~ 1, tous les coefficients sont nuls et l'EQM vaut Var(y).

# %%
# (d) Validation croisée K-fold (ici K = 5)
# Principe : on découpe les données en K blocs. Pour chaque bloc k :
#   - on estime le modèle sur les K-1 autres blocs (apprentissage),
#   - on calcule l'erreur de prédiction sur le bloc k (validation).
# L'erreur de VC est la moyenne des K erreurs. On choisit le lambda qui la
# minimise : on évalue le modèle sur des données qu'il n'a pas vues.
def lasso_cv(X, y, lambdas, n_folds=5, max_iter=10000):
    # Centrage-réduction des variables
    X_scaled = (X - X.mean(axis=0, keepdims=True)) / X.std(axis=0, keepdims=True)

    # Initialisation : découpage aléatoire (mais reproductible) en n_folds blocs
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=0)

    # Pour stocker les EQM
    cv_errors = {lambd: [] for lambd in lambdas}

    for lambd in lambdas:
        fold_errors = []

        for train_idx, val_idx in kf.split(X_scaled):
            # Création des Folds : apprentissage / validation
            X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            # Ajustement modèle sur les données d'apprentissage uniquement
            lasso = Lasso(alpha=lambd, max_iter=max_iter)
            lasso.fit(X_train, y_train)

            # Prédiction et calcul de l'EQM sur le bloc de validation
            y_pred = lasso.predict(X_val)
            eqm = ((y_val - y_pred) ** 2).mean()
            fold_errors.append(eqm)

        # Erreur de validation croisée pour ce lambda = moyenne sur les blocs
        cv_errors[lambd] = np.mean(fold_errors)

    # lambda optimal = celui qui minimise l'erreur de validation croisée
    lambd_opt = min(cv_errors.items(), key=lambda x: x[1])[0]

    return lambd_opt, cv_errors

lambd_opt, cv_errors = lasso_cv(X, y, lambdas)
print(f"λ optimal (VC): {lambd_opt:.4f}")
print(f"EQM de validation croisée : {cv_errors[lambd_opt]:.4f}")

# Modèle final, ré-estimé sur toutes les données avec le lambda choisi
model = Lasso(alpha=lambd_opt, max_iter=10000).fit(X_scaled, y)
print("Coefficients du modèle retenu :")
for name, c in zip(variables, model.coef_):
    print(f"  {name:>10s} : {c: .4f}")

# Courbe de l'erreur de validation croisée
plt.figure(figsize=(7, 4))
plt.semilogx(list(cv_errors.keys()), list(cv_errors.values()), marker=".")
plt.axvline(lambd_opt, color="red", linestyle="--", label=f"λ optimal = {lambd_opt:.4f}")
plt.xlabel("λ")
plt.ylabel("EQM de validation croisée (5-fold)")
plt.title("Choix de λ par validation croisée")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "ex1_validation_croisee.png", dpi=120)
plt.show()

# Possibilité d'utiliser la fonction LassoCV
# (même calcul, déjà programmé dans scikit-learn)

# lasso_cv = LassoCV(alphas=lambdas, cv=5, max_iter=10000).fit(X_scaled, y)
# lambda_vc = lasso_cv.alpha_
# print(f"λ optimal (VC): {lambda_vc:.4f}")

# %%
# -----------------------------------------------------------------------------
# QUESTION 3 - LASSO pondéré pour réduire la dépendance à Latitude / Longitude
# -----------------------------------------------------------------------------
# Idée : pénaliser PLUS FORTEMENT les coefficients géographiques.
# On remplace la pénalité lambda * sum_j |beta_j| par
#       lambda * sum_j w_j |beta_j|      (poids w_j > 0)
# avec un poids w_j élevé pour Latitude et Longitude.
#
# Astuce pour réutiliser Lasso de scikit-learn : on pose
#       X_tilde_j = X_j / w_j     et     beta_tilde_j = w_j * beta_j.
# Alors X_tilde beta_tilde = X beta et sum_j |beta_tilde_j| = sum_j w_j |beta_j| :
# un LASSO ordinaire sur X_tilde est exactement le LASSO pondéré sur X.
# On revient ensuite aux coefficients d'origine par beta_j = beta_tilde_j / w_j.
#
# Ici (comme dans l'énoncé du code) les poids sont notés gamma :
#   gamma = 1 pour les variables géographiques, gamma = 0.01 pour les autres.
# Les variables géographiques sont donc pénalisées 100 fois plus que les autres.

# Indices des variables géo
geo_idx = [list(variables).index(n) for n in ["Latitude", "Longitude"]]

print("\nEstimation initiale pour les variables géo:")
for i in geo_idx:
    print(f"{variables[i]}: {model.coef_[i]:.4f}")

# diag(\gamma_1, ..., \gamma_p)
# Correction : "~geo_idx" sur un tableau d'entiers ne donne pas "les autres
# indices" (c'est un NON bit à bit). On utilise donc un masque booléen.
gamma = np.ones(X.shape[1])
est_geo = np.zeros(X.shape[1], dtype=bool)
est_geo[geo_idx] = True
gamma[est_geo] = 1.0
gamma[~est_geo] = 0.01

# X_tilde (on part des variables centrées-réduites, comme pour le LASSO initial)
X_tilde = X_scaled / gamma

# Calcul de lambd_opt avec CV 5-fold
# (on utilise le même découpage aléatoire que plus haut : les données sont
#  rangées par zone géographique, un découpage sans mélange serait biaisé)
kf = KFold(n_splits=5, shuffle=True, random_state=0)
lasso_cv_pond = LassoCV(alphas=lambdas, cv=kf, max_iter=10000).fit(X_tilde, y)
lambd_opt_pond = lasso_cv_pond.alpha_
model_pond = Lasso(alpha=lambd_opt_pond, max_iter=10000).fit(X_tilde, y)

# Retour aux coefficients sur l'échelle d'origine (centrée-réduite)
beta_tilde = model_pond.coef_ / gamma

print(f"λ optimal (VC, LASSO pondéré) : {lambd_opt_pond:.4f}")
print("Estimation après correction: ")
for i in geo_idx:
    print(f"{variables[i]}: {beta_tilde[i]:.4f}")

# Constat : la validation croisée choisit un lambda très petit, donc la
# pénalité ne change presque rien. C'est logique : la VC ne regarde que la
# qualité de prédiction, et la géographie aide à prédire le prix.
# Pour vraiment réduire la dépendance à la géographie, il faut accepter
# une erreur un peu plus grande : on regarde le chemin du LASSO pondéré
# et on prend le plus petit lambda pour lequel Latitude et Longitude valent 0.

coefs_pond = []
for lambda_ in lambdas:
    m_ = Lasso(alpha=lambda_, max_iter=10000).fit(X_tilde, y)
    coefs_pond.append(m_.coef_ / gamma)          # retour à l'échelle d'origine
coefs_pond = np.array(coefs_pond)

# Premier lambda où les deux coefficients géographiques sont nuls
sans_geo = np.all(coefs_pond[:, est_geo] == 0, axis=1)
lambd_geo = lambdas[np.argmax(sans_geo)]
beta_sans_geo = coefs_pond[np.argmax(sans_geo)]

# Erreur de validation croisée de ce modèle (mse_path_ : une ligne par lambda,
# rangés par ordre décroissant dans LassoCV)
alphas_cv = lasso_cv_pond.alphas_
eqm_vc_pond = lasso_cv_pond.mse_path_.mean(axis=1)
eqm_sans_geo = eqm_vc_pond[np.argmin(np.abs(alphas_cv - lambd_geo))]

print(f"\nλ à partir duquel Latitude et Longitude sont exclues : {lambd_geo:.4f}")
for name, c in zip(variables, beta_sans_geo):
    print(f"  {name:>10s} : {c: .4f}")

# Chemin de régularisation du LASSO pondéré
plt.figure(figsize=(9, 5))
for i, name in enumerate(variables):
    style = "-" if est_geo[i] else "--"
    plt.plot(np.log10(lambdas), coefs_pond[:, i], style, label=name, linewidth=2 if est_geo[i] else 1)
plt.axvline(np.log10(lambd_geo), color="red", linestyle=":", label="Géographie exclue")
plt.xlabel("$\\log_{10}(\\lambda)$")
plt.ylabel("Coefficients")
plt.title("LASSO pondéré : Latitude et Longitude (traits pleins) disparaissent en premier")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "ex1_chemins_lasso_pondere.png", dpi=120)
plt.show()

# Comparaison graphique des coefficients : LASSO classique vs LASSO pondéré
plt.figure(figsize=(9, 4))
position = np.arange(len(variables))
plt.bar(position - 0.2, model.coef_, width=0.4, label="LASSO classique (λ choisi par VC)")
plt.bar(position + 0.2, beta_sans_geo, width=0.4, label=f"LASSO pondéré (λ = {lambd_geo:.2f})")
plt.xticks(position, variables, rotation=30)
plt.axhline(0, color="black", linewidth=0.8)
plt.ylabel("Coefficient (variables centrées-réduites)")
plt.title("Effet de la pondération sur les coefficients")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "ex1_lasso_pondere.png", dpi=120)
plt.show()

# Le prix à payer pour ne plus dépendre de la géographie : une erreur plus grande
print(f"EQM VC LASSO classique             : {cv_errors[lambd_opt]:.4f}")
print(f"EQM VC LASSO pondéré, sans géographie : {eqm_sans_geo:.4f}")
