# =============================================================================
# TP V - Statistique mathématique - Exercice 2
# Modélisation de la consommation électrique française (RTE) par régression
# sur une base de Fourier, et choix du nombre de fréquences m
# (AIC, BIC, validation croisée, heuristique de pente, saut de dimension).
#
# Données : consommation-quotidienne-brute.csv (ODRE / RTE), une mesure par
# demi-heure du 1er janvier 2012 au 31 octobre 2024.
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from pathlib import Path

# Dossier où l'on enregistre les figures (pour le README GitHub)
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

def sauver(nom):
    """Enregistre la figure courante dans figures/ puis l'affiche."""
    plt.tight_layout()
    plt.savefig(FIG / nom, dpi=110)
    plt.show()

# -----------------------------------------------------------------------------
# QUESTION 1 - Import des données
# -----------------------------------------------------------------------------
# Le fichier est un CSV séparé par des ";" ; on lit tout en texte (dtype chaîne).
my_data = np.genfromtxt('consommation-quotidienne-brute.csv',
                        delimiter=';', dtype='<U44', encoding='utf-8-sig')

#my_data = my_data[:(48*365*2),:]

# Colonne 0 : instant de mesure, par ex. "2024-10-31T22:30:00+00:00" (heure UTC).
# On garde les 19 premiers caractères (sans le fuseau "+00:00") puis on convertit
# en datetime64 à la seconde, et enfin en nombre de secondes.
instants = np.array([s[:19] for s in my_data[1:, 0]]).astype("datetime64[s]")

# Colonne 8 : consommation brute d'électricité (en MW).
electricity = my_data[1:, 8].astype('float')

# Colonne 1 : date locale "jj/mm/aaaa" (utile pour repérer les week-ends).
dates_locales = my_data[1:, 1]

# MODIFICATION : dans le fichier téléchargé, les lignes ne sont PAS dans l'ordre
# chronologique (et 29 instants apparaissent deux fois). On trie donc par date
# et on supprime les doublons, sinon les courbes et les découpages sont faux.
instants, ordre = np.unique(instants, return_index=True)   # trie + enlève les doublons
electricity = electricity[ordre]
dates_locales = dates_locales[ordre]

# Temps en secondes depuis la première mesure
time = instants.astype("float")
time = time - np.min(time)

n = time.size
print(f"{n} mesures, du {instants[0]} au {instants[-1]} (UTC)")

# Unités de temps (en secondes) pour les axes des graphiques
JOUR = 24 * 3600
AN = 365.25 * JOUR

#%%
# -----------------------------------------------------------------------------
# QUESTION 2 - Visualisation
# -----------------------------------------------------------------------------
# Toute la période (axe en années)
plt.figure(figsize=(8, 6))
plt.plot(time / AN, electricity, linewidth=0.2)
plt.xlabel("time (year)")
plt.ylabel("electricity (MW)")
plt.title(f"Consommation électrique par demi-heure, tout le jeu de données")
sauver("ex2_conso_totale.png")
# On voit une forte saisonnalité annuelle : pic en hiver (chauffage), creux en été.

#%%
# Dernière année : 48 demi-heures par jour x 365 jours
plot_span = 48 * 365
offset = n - plot_span

plt.figure(figsize=(8, 6))
plt.plot(time[offset:offset+plot_span] / JOUR,
         electricity[offset:offset+plot_span], linewidth=0.3)
plt.xlabel("time (days)")
plt.ylabel("electricity (MW)")
plt.title(f"Consommation électrique par demi-heure, dernière année")
sauver("ex2_conso_derniere_annee.png")

#%%
# Dernier mois : 48 x 31 demi-heures
plot_span = 48 * 31
offset = n - plot_span

plt.figure(figsize=(8, 6))
plt.plot(time[offset:offset+plot_span] / JOUR,
         electricity[offset:offset+plot_span])
plt.xlabel("time (days)")
plt.ylabel("electricity (MW)")
plt.title(f"Consommation électrique par demi-heure, dernier mois")
sauver("ex2_conso_dernier_mois.png")
# On voit le cycle quotidien (creux la nuit, pics le matin et le soir)
# et une consommation plus faible le week-end.

#%%
# -----------------------------------------------------------------------------
# QUESTION 3 (a)-(b) - Modèle de Fourier et matrice de design
# -----------------------------------------------------------------------------
# Modèle : Y_t = f(t) + eps_t, f périodique de période T (1 jour ici).
# Décomposition sur la base de Fourier jusqu'à la fréquence m :
#   f(t) = a_0 + sum_{k=1}^{m} [ a_k cos(2 pi k t / T) + b_k sin(2 pi k t / T) ]
# C'est un modèle LINÉAIRE en les paramètres (a_0, a_1, b_1, ..., a_m, b_m) :
#   Y = D theta + eps, où la ligne t de la matrice de design D vaut
#   (1, cos(2 pi t/T), sin(2 pi t/T), ..., cos(2 pi m t/T), sin(2 pi m t/T)).
# Il y a donc 2m + 1 paramètres.

def make_design_matrix(degree, period):
    """Matrice de design n x (2*degree+1) de la base de Fourier de période `period`."""
    design = np.ones((n, 2*degree+1))          # 1re colonne : constante a_0
    for i in range(degree):
        k = i + 1                              # fréquence k = 1, ..., degree
        design[:,2*i+1] = np.cos(2 * np.pi * k * time / period)
        design[:,2*i+2] = np.sin(2 * np.pi * k * time / period)
    return design

def compute_criteria(observations, m_max, period, current_indices):
    """Pour m = 1, ..., m_max : ajuste le modèle de Fourier à m fréquences
    (sur les instants `current_indices`) et calcule AIC, BIC,
    log-vraisemblance et erreur de validation croisée leave-one-out.
    La case [m-1] des tableaux correspond au modèle à m fréquences."""
    design_max = make_design_matrix(m_max, period)
    y_obs = observations[current_indices]

    AIC = np.zeros(m_max)
    BIC = np.zeros(m_max)
    llik= np.zeros(m_max)
    LOOCV=np.zeros(m_max)

    for m in range(m_max):
        print(f"Now computing criteria for m={m+1}")
        # MODIFICATION : on garde 2(m+1)+1 colonnes, pour que la case m
        # corresponde bien au modèle à m+1 fréquences (et pas m).
        cur_design = design_max[current_indices,:2*(m+1)+1]
        results = sm.OLS(y_obs, cur_design).fit()   # moindres carrés ordinaires
        AIC[m] = results.aic
        BIC[m] = results.bic
        llik[m]= results.llf

        # Validation croisée "un contre tous" (leave-one-out) sans refaire n
        # régressions : pour la régression linéaire,
        #   LOOCV = (1/n) sum_i ( (Y_i - Yhat_i) / (1 - H_ii) )^2
        # où H = D (D^T D)^{-1} D^T est la matrice chapeau (on n'a besoin que
        # de sa diagonale H_ii).
        central_matrix = np.linalg.inv( np.matmul(cur_design.T, cur_design) )
        right_matrix = np.matmul(central_matrix, cur_design.T).T
        # MODIFICATION : calcul vectorisé de la diagonale (au lieu d'une boucle
        # sur les ~160 000 lignes, beaucoup plus lent)
        H = np.sum(cur_design * right_matrix, axis=1)
        fitted_values = results.predict( cur_design )
        LOOCV[m] = np.mean( ( (fitted_values - y_obs)
                              / (1 - H)
                            )**2 )
    return([AIC,BIC,llik,LOOCV])

#%%
# -----------------------------------------------------------------------------
# Séparer week-ends (samedi et dimanche) et jours de semaine
# -----------------------------------------------------------------------------
# MODIFICATION : au lieu de compter les demi-heures à partir du 1er janvier 2012
# (fragile s'il manque des mesures), on lit directement le jour de la semaine
# de la date locale. Pour numpy, le 1er janvier 1970 (jour 0) était un jeudi :
# (jours + 3) % 7 donne 0 = lundi, ..., 5 = samedi, 6 = dimanche.
jours = np.array([d[6:10] + "-" + d[3:5] + "-" + d[0:2] for d in dates_locales]).astype("datetime64[D]")
jour_semaine = (jours.astype(int) + 3) % 7

indices_weekend = np.where(jour_semaine >= 5)[0]   # samedis et dimanches
indices_semaine = np.where(jour_semaine < 5)[0]    # du lundi au vendredi

plt.figure(figsize=(12,6))

plt.subplot(1,2,1)
plt.plot(time[indices_weekend] / AN, electricity[indices_weekend], linewidth=0.2)
plt.xlabel("time (year)")
plt.title("Consommation week-ends")

plt.subplot(1,2,2)
plt.plot(time[indices_semaine] / AN, electricity[indices_semaine], linewidth=0.2)
plt.xlabel("time (year)")
plt.title("Consommation semaine")

sauver("ex2_weekend_semaine.png")

#%%
# -----------------------------------------------------------------------------
# QUESTION 3 (c)-(d) - Estimation pour un m donné et vérification de AIC / BIC
# -----------------------------------------------------------------------------
# Pour un modèle gaussien à p paramètres de moyenne, estimé sur N observations :
#   log-vraisemblance maximale : llf = -N/2 * ( log(2 pi) + log(RSS/N) + 1 )
#   AIC = -2 llf + 2 p      et     BIC = -2 llf + p log(N)
# (statsmodels compte p = nombre de colonnes de la matrice de design)
m_test = 5
D = make_design_matrix(m_test, JOUR)[indices_semaine]
Y = electricity[indices_semaine]
res = sm.OLS(Y, D).fit()
N, p = D.shape
RSS = np.sum(res.resid ** 2)
llf_main = -N / 2 * (np.log(2 * np.pi) + np.log(RSS / N) + 1)
print(f"m = {m_test} : log-vraisemblance (à la main) = {llf_main:.1f} | statsmodels = {res.llf:.1f}")
print(f"           AIC (à la main) = {-2*llf_main + 2*p:.1f} | statsmodels = {res.aic:.1f}")
print(f"           BIC (à la main) = {-2*llf_main + p*np.log(N):.1f} | statsmodels = {res.bic:.1f}")

#%%
# -----------------------------------------------------------------------------
# Outils pour tracer les critères et appliquer les deux méthodes de pénalité
# -----------------------------------------------------------------------------
def tracer_criteres(AIC, BIC, llik, LOOCV, m_debut, titre, nom_fichier):
    """Trace AIC, BIC, log-vraisemblance et LOOCV en fonction de m."""
    x = np.arange(start=m_debut, stop=AIC.size+1)
    plt.figure(figsize=(10, 7))
    for j, (crit, nom) in enumerate([(AIC, "AIC"), (BIC, "BIC"),
                                     (llik, "log-likelihood"),
                                     (LOOCV, "Leave-one-out cross validation")]):
        plt.subplot(2, 2, j + 1)
        plt.plot(x, crit[x-1], marker=".")
        plt.xlabel("m")
        plt.title(nom if j else f"AIC, {titre}")
    sauver(nom_fichier)

def heuristique_pente(llik, m_start, titre, nom_fichier):
    """Heuristique de pente : on estime la pente de la log-vraisemblance en
    fonction de la dimension D = 2m + 1, sur les grandes valeurs de m (là où
    elle croît linéairement). La pénalité optimale vaut 2 x pente x D."""
    m_max = llik.size
    x = np.arange(1, m_max + 1)
    x_slope = np.arange(start=m_start,stop=m_max+1)
    design = np.ones((x_slope.size, 2))
    design[:,1] = 2*x_slope+1                       # dimension du modèle
    slope_results = sm.OLS(llik[x_slope-1], design).fit()
    pente = slope_results.params[1]
    selected_m = x[np.argmax(llik[x-1] - 2*pente*(2*x+1))]

    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(x, llik[x-1], label = "log-vraisemblance")
    plt.plot(x_slope, slope_results.fittedvalues, color="red",
             label="pente estimée")
    plt.xlabel("m")
    plt.title(f"Heuristique de pente ({titre})")
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(x, llik[x-1] - 2*pente*(2*x+1))
    plt.axvline(selected_m, color="green", linestyle="dashed",
                label=f"Meilleur m = {selected_m}")
    plt.xlabel("m")
    plt.title("Log-vraisemblance pénalisée")
    plt.legend()
    sauver(nom_fichier)
    return selected_m

def saut_dimension(llik, titre, nom_fichier):
    """Saut de dimension : pour chaque constante c, on choisit
    m(c) = argmax [ llik(m) - c (2m+1) ]. On repère le plus grand saut de m(c),
    à la constante c*, puis on prend la pénalité 2 c* (2m+1)."""
    m_max = llik.size
    nb_pentes = 300
    # MODIFICATION : la log-vraisemblance vaut ici plusieurs milliers d'unités
    # (beaucoup d'observations), il faut donc des constantes c plus grandes
    # que dans le code de départ (10^-3 à 1) pour voir les sauts.
    c_vec = np.logspace(-1, 6, nb_pentes)
    model = np.zeros(nb_pentes)
    dimension = np.arange(1,m_max+1)
    for i,c in enumerate(c_vec) :
        model[i] = dimension[np.argmax(llik - c*(2*dimension+1))]

    selected_c = c_vec[np.argmax(model[:-1]-model[1:])]
    selected_m = dimension[np.argmax(llik - 2*selected_c*(2*dimension+1))]

    plt.figure(figsize=(6,4))
    plt.semilogx(c_vec, model, label = "Indice du modèle sélectionné")
    plt.ylim([0,m_max+1])
    plt.axvline(selected_c, color="green", linestyle="dashed",
                label=f"Constante sélectionnée : {selected_c:.2e}")
    plt.vlines(2*selected_c, 0, selected_m,
               color="red", linestyle="dashed",
               label=f"Modèle choisi : {selected_m}")
    plt.hlines(selected_m, c_vec[0], 2*selected_c,
               color="red", linestyle="dashed")
    plt.xlabel("c")
    plt.title(f"Saut de dimension ({titre})")
    plt.legend()
    sauver(nom_fichier)
    return selected_m

def resume(AIC, BIC, LOOCV, m_pente, m_saut, titre):
    """Affiche le m choisi par chaque méthode."""
    print(f"\n=== {titre} ===")
    print(f"  m choisi par AIC         : {np.argmin(AIC) + 1}")
    print(f"  m choisi par BIC         : {np.argmin(BIC) + 1}")
    print(f"  m choisi par LOOCV       : {np.argmin(LOOCV) + 1}")
    print(f"  m heuristique de pente   : {m_pente}")
    print(f"  m saut de dimension      : {m_saut}")

#%%
# -----------------------------------------------------------------------------
# QUESTION 3 (e)-(h) - VARIATION QUOTIDIENNE, WEEK-ENDS
# -----------------------------------------------------------------------------
m_max = 24
day_length = 24*3600

AIC,BIC,llik,LOOCV = compute_criteria(electricity, m_max, day_length, indices_weekend)
tracer_criteres(AIC, BIC, llik, LOOCV, 1, "DAILY variations, WEEKENDS", "ex2_criteres_weekend.png")
m_pente_we = heuristique_pente(llik, 12, "week-ends", "ex2_pente_weekend.png")
m_saut_we = saut_dimension(llik, "week-ends", "ex2_saut_weekend.png")
resume(AIC, BIC, LOOCV, m_pente_we, m_saut_we, "Quotidien, week-ends")

#%%
# -----------------------------------------------------------------------------
# VARIATION QUOTIDIENNE, SEMAINE
# -----------------------------------------------------------------------------
AIC,BIC,llik,LOOCV = compute_criteria(electricity, m_max, day_length, indices_semaine)
tracer_criteres(AIC, BIC, llik, LOOCV, 1, "DAILY variations, SEMAINE", "ex2_criteres_semaine.png")
m_pente_se = heuristique_pente(llik, 12, "semaine", "ex2_pente_semaine.png")
m_saut_se = saut_dimension(llik, "semaine", "ex2_saut_semaine.png")
resume(AIC, BIC, LOOCV, m_pente_se, m_saut_se, "Quotidien, semaine")

#%%
# Modèles retenus : on prend le m donné par l'heuristique de pente.
# Pour la variation quotidienne, toutes les méthodes sont d'accord (m = 7 ou 8) :
# au-delà, la log-vraisemblance ne progresse presque plus (palier visible).
# Pour la variation annuelle (question 4), AIC, BIC et LOOCV choisissent le
# plus grand m testé : avec 225 000 observations, leur pénalité est trop faible,
# alors que l'heuristique de pente donne un modèle plus raisonnable.
m_used_we = m_pente_we
m_used_se = m_pente_se

cur_design = make_design_matrix(m_used_we, day_length)[indices_weekend,:]
results_weekend = sm.OLS(electricity[indices_weekend], cur_design).fit()
electricity_fitted_weekend = results_weekend.predict( cur_design )

cur_design = make_design_matrix(m_used_se, day_length)[indices_semaine,:]
results_semaine = sm.OLS(electricity[indices_semaine], cur_design).fit()
electricity_fitted_semaine = results_semaine.predict( cur_design )

# Profil journalier estimé (une journée type, heure UTC)
heures = np.linspace(0, 1, 200)
def profil(results, m):
    d = np.ones((heures.size, 2*m+1))
    for i in range(m):
        d[:, 2*i+1] = np.cos(2*np.pi*(i+1)*heures)
        d[:, 2*i+2] = np.sin(2*np.pi*(i+1)*heures)
    return d @ results.params

plt.figure(figsize=(8, 5))
plt.plot(24 * heures, profil(results_semaine, m_used_se), label=f"Semaine (m = {m_used_se})")
plt.plot(24 * heures, profil(results_weekend, m_used_we), label=f"Week-end (m = {m_used_we})")
plt.xlabel("Heure (UTC)")
plt.ylabel("Consommation moyenne estimée (MW)")
plt.title("Profil journalier estimé par la base de Fourier")
plt.legend()
sauver("ex2_profil_journalier.png")

#%%
# ON RECOLLE TOUT : prédiction quotidienne pour chaque instant, puis résidus
electricity_fitted_total = np.zeros(time.size)
electricity_fitted_total[indices_weekend] = electricity_fitted_weekend
electricity_fitted_total[indices_semaine] = electricity_fitted_semaine
electricity_residuals = electricity - electricity_fitted_total

plt.figure(figsize=(8, 6))
plt.plot(time / AN, electricity, label="Consommation brute", linewidth=0.2)
plt.plot(time / AN, electricity_residuals + np.mean(electricity),
         color="green", label="Résidus (+ moyenne)", linewidth=0.2)
plt.xlabel("time (year)")
plt.ylabel("electricity (MW)")
plt.legend()
sauver("ex2_residus_quotidiens.png")
# Les résidus gardent la saisonnalité annuelle : il faut la modéliser.

#%%
# -----------------------------------------------------------------------------
# QUESTION 4 - VARIATION ANNUELLE (sur les résidus du modèle quotidien)
# -----------------------------------------------------------------------------
m_max = 40
year_length = 24*3600 * 365.25

AIC,BIC,llik,LOOCV = compute_criteria(electricity_residuals, m_max,
                                      year_length, np.arange(n))
tracer_criteres(AIC, BIC, llik, LOOCV, 1, "YEARLY variations", "ex2_criteres_annuel.png")
m_pente_an = heuristique_pente(llik, 20, "annuel", "ex2_pente_annuel.png")
m_saut_an = saut_dimension(llik, "annuel", "ex2_saut_annuel.png")
resume(AIC, BIC, LOOCV, m_pente_an, m_saut_an, "Annuel")

#%%
m_used_an = m_pente_an

cur_design = make_design_matrix(m_used_an, year_length)
results_year = sm.OLS(electricity_residuals, cur_design).fit()
electricity_fitted_year = results_year.predict( cur_design )

#%%
# -----------------------------------------------------------------------------
# QUESTION 5 - Prédiction finale = variation quotidienne + variation annuelle
# -----------------------------------------------------------------------------
electricity_fitted_final = electricity_fitted_total + electricity_fitted_year
electricity_residuals_final = electricity - electricity_fitted_final

# Qualité de l'ajustement
r2 = 1 - np.var(electricity_residuals_final) / np.var(electricity)
rmse = np.sqrt(np.mean(electricity_residuals_final ** 2))
erreur_rel = np.mean(np.abs(electricity_residuals_final) / electricity)
print(f"\nModèle final : R2 = {r2:.3f} | RMSE = {rmse:.0f} MW | erreur relative moyenne = {100*erreur_rel:.1f} %")
print(f"(consommation moyenne : {electricity.mean():.0f} MW)")

# Comparaison sur la dernière année
plot_span = 48*365
offset = n - plot_span

plt.figure(figsize=(10, 5))
plt.plot(time[offset:offset+plot_span] / AN,
         electricity[offset:offset+plot_span],
         label="Consommation brute", linewidth=0.3)
plt.plot(time[offset:offset+plot_span] / AN,
         electricity_fitted_final[offset:offset+plot_span],
         color="green", label="Valeurs estimées (final, an + jour)", linewidth=0.3)
plt.xlabel("time (year)")
plt.ylabel("electricity (MW)")
plt.title("Consommation observée et prédite, dernière année")
plt.legend()
sauver("ex2_prediction_annee.png")

# Comparaison sur deux semaines de janvier 2024 (on voit le détail jour par jour)
debut = np.searchsorted(instants, np.datetime64("2024-01-08T00:00:00"))
zoom = slice(debut, debut + 48 * 14)
plt.figure(figsize=(10, 5))
plt.plot(instants[zoom], electricity[zoom], label="Consommation brute")
plt.plot(instants[zoom], electricity_fitted_final[zoom], color="green",
         label="Valeurs estimées (final, an + jour)")
plt.ylabel("electricity (MW)")
plt.title("Zoom sur deux semaines de janvier 2024")
plt.xticks(rotation=30)
plt.legend()
sauver("ex2_prediction_zoom.png")
