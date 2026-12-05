# Validation croisée et sélection de modèles : LASSO et régression de Fourier 📈

Deux études de statistique en **Python** autour d'une même question : **comment choisir la complexité d'un modèle ?**

1. **LASSO** sur les prix de l'immobilier en Californie : chemins de régularisation, choix de λ par validation croisée, et **LASSO pondéré** pour réduire le poids de la géographie.
2. **Consommation électrique française** (RTE, une mesure par demi-heure de 2012 à 2024) : régression sur une **base de Fourier** et choix du nombre de fréquences par **AIC, BIC, validation croisée leave-one-out, heuristique de pente et saut de dimension**.

![Prédiction de la consommation](figures/ex2_prediction_zoom.png)

## 1. LASSO sur California Housing (`exo1.py`)

**Données** : 20 640 quartiers de Californie (recensement de 1990), 8 variables (revenu médian, âge des maisons, nombre de pièces, population, latitude, longitude…). La cible est la valeur médiane des maisons.

**Méthodes** :
- variables centrées-réduites, chemins de régularisation pour λ ∈ [10⁻³, 10³] ;
- validation croisée 5-fold programmée à la main, puis vérifiée avec `LassoCV` ;
- **LASSO pondéré** : pénalité λ Σ wⱼ|βⱼ| plus forte sur Latitude et Longitude, obtenue par le changement de variables X̃ⱼ = Xⱼ / wⱼ.

**Résultats** :
- λ optimal par validation croisée : **0,002**, erreur quadratique de validation **0,528**.
- Le **revenu médian** est la variable la plus importante : c'est la dernière à sortir du modèle quand λ augmente.
- La validation croisée garde la géographie, car elle améliore la prédiction. Pour l'exclure, il faut λ ≥ 0,066 dans le LASSO pondéré : l'erreur passe de **0,528 à 0,619** (+ 17 %), et le revenu prend une partie du rôle de la géographie (coefficient de 0,82 à 1,01).

| Chemins du LASSO | LASSO pondéré : la géographie disparaît en premier |
|---|---|
| ![Chemins](figures/ex1_chemins_regularisation.png) | ![Pondéré](figures/ex1_chemins_lasso_pondere.png) |

## 2. Consommation électrique et base de Fourier (`exo2.py`)

**Modèle** : Yₜ = f(t) + εₜ, où f est périodique et décomposée sur la base de Fourier jusqu'à la fréquence m :
f(t) = a₀ + Σₖ₌₁ᵐ [aₖ cos(2πkt/T) + bₖ sin(2πkt/T)], un modèle linéaire à 2m + 1 paramètres estimé par moindres carrés.

**Démarche** :
1. Variation **quotidienne** (T = 1 jour), séparément pour la semaine et le week-end, avec m entre 1 et 24.
2. Variation **annuelle** (T = 1 an) sur les résidus de l'étape 1, avec m entre 1 et 40.
3. Prédiction finale = somme des deux composantes.

**Choix de m** :

| Composante | AIC | BIC | LOOCV | Heuristique de pente | Saut de dimension |
|---|---|---|---|---|---|
| Quotidienne, semaine | 8 | 7 | 8 | **8** | 10 |
| Quotidienne, week-end | 7 | 7 | 7 | **7** | 7 |
| Annuelle | 40 | 40 | 40 | **22** | 22 |

- Pour le cycle quotidien, toutes les méthodes s'accordent autour de **m = 7 ou 8**.
- Pour le cycle annuel, AIC, BIC et la validation croisée choisissent le plus grand modèle testé : avec 225 000 observations, leur pénalité est trop faible. L'**heuristique de pente** et le **saut de dimension** donnent un modèle plus raisonnable (m = 22).
- Les valeurs de AIC, BIC et de la log-vraisemblance calculées à la main coïncident avec celles de `statsmodels`.

**Résultat final** : le modèle (cycle quotidien + cycle annuel) explique **84 % de la variance** de la consommation (R² = 0,838), avec une erreur relative moyenne de **6,5 %** (RMSE de 4 760 MW pour une consommation moyenne de 53 000 MW). Ce qui reste dépend surtout de la météo (vagues de froid) et des jours fériés, absents du modèle.

| Profil journalier estimé | Choix de m par l'heuristique de pente (cycle annuel) |
|---|---|
| ![Profil](figures/ex2_profil_journalier.png) | ![Pente](figures/ex2_pente_annuel.png) |

## ▶️ Reproduire l'analyse

```bash
pip install -r requirements.txt
python exo1.py      # télécharge automatiquement California Housing (scikit-learn)
python exo2.py      # nécessite consommation-quotidienne-brute.csv dans le dossier
```

Le fichier de consommation (open data, environ 19 Mo) se télécharge sur
[ODRE – Consommation quotidienne brute](https://odre.opendatasoft.com/explore/dataset/consommation-quotidienne-brute/information/) (export CSV).

## 📁 Structure

```
├── exo1.py             # LASSO, validation croisée, LASSO pondéré
├── exo2.py             # base de Fourier, AIC/BIC, LOOCV, heuristique de pente, saut de dimension
├── figures/            # toutes les figures générées
└── requirements.txt
```

## 👤 Auteur

**Islahoudine Ahamada** — Master Mathématiques appliquées, Université Côte d'Azur
[LinkedIn](https://www.linkedin.com/in/ahamada-islahoudine-979ab328a/)

*TP de statistique mathématique (M1, Université Côte d'Azur, 2025-2026), réalisé à partir d'un code de départ fourni par l'enseignant.*
