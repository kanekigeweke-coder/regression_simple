import math
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.stats import t


st.set_page_config(page_title="Régression linéaire simple", layout="wide")


# ============================================================
# Outils généraux
# ============================================================

def parse_observations(text: str) -> List[float]:
    """
    Convertit une chaîne en liste de nombres.
    Séparateurs acceptés : espace, virgule, point-virgule, retour ligne.
    """
    if not text.strip():
        return []

    cleaned = text.replace(";", " ").replace(",", " ").replace("\n", " ")
    parts = [p for p in cleaned.split() if p.strip()]

    try:
        return [float(p) for p in parts]
    except ValueError:
        raise ValueError("Toutes les observations doivent être numériques.")



def format_num(x: float, ndigits: int = 4) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return ""
    txt = f"{x:.{ndigits}f}"
    return txt.replace(".", ",")



def format_percent_clean(alpha: float) -> str:
    val = 100 * alpha
    if abs(val - round(val)) < 1e-10:
        return f"{int(round(val))}%"
    txt = f"{val:.2f}".rstrip("0").rstrip(".")
    return f"{txt}%"



def format_prob_clean(x: float) -> str:
    return f"{x:.4f}".rstrip("0").rstrip(".")


# ============================================================
# Calculs du modèle
# ============================================================

def compute_simple_ols(x: List[float], y: List[float]) -> Dict:
    if len(x) != len(y):
        raise ValueError("Les listes x et y doivent avoir la même longueur.")

    n = len(x)
    if n < 3:
        raise ValueError("Il faut au moins 3 observations pour estimer une régression linéaire simple et la variance résiduelle.")

    x_arr = np.array(x, dtype=float)
    y_arr = np.array(y, dtype=float)

    x_bar = x_arr.mean()
    y_bar = y_arr.mean()

    x_centered = x_arr - x_bar
    y_centered = y_arr - y_bar

    sxx = np.sum(x_centered ** 2)
    sxy = np.sum(x_centered * y_centered)

    if abs(sxx) < 1e-14:
        raise ValueError("La variance de x est nulle : impossible d'estimer la pente.")

    b1 = sxy / sxx
    b0 = y_bar - b1 * x_bar

    y_hat = b0 + b1 * x_arr
    u_hat = y_arr - y_hat

    sct = np.sum((y_arr - y_bar) ** 2)
    scr = np.sum(u_hat ** 2)
    sce = np.sum((y_hat - y_bar) ** 2)

    # Pour stabilité numérique
    if abs((sce + scr) - sct) < 1e-8:
        sct = sce + scr

    sigma2_hat = scr / (n - 2)
    var_b1 = sigma2_hat / sxx
    var_b0 = sigma2_hat * (1 / n + (x_bar ** 2) / sxx)
    se_b1 = math.sqrt(var_b1)
    se_b0 = math.sqrt(var_b0)

    df1 = pd.DataFrame({
        "i": np.arange(1, n + 1),
        "x_i": x_arr,
        "y_i": y_arr,
        "x_i - x̄": x_centered,
        "y_i - ȳ": y_centered,
        "(x_i - x̄)^2": x_centered ** 2,
        "(x_i - x̄)(y_i - ȳ)": x_centered * y_centered,
    })

    sum_row_1 = pd.DataFrame({
        "i": ["Σ"],
        "x_i": [np.sum(x_arr)],
        "y_i": [np.sum(y_arr)],
        "x_i - x̄": [np.sum(x_centered)],
        "y_i - ȳ": [np.sum(y_centered)],
        "(x_i - x̄)^2": [np.sum(x_centered ** 2)],
        "(x_i - x̄)(y_i - ȳ)": [np.sum(x_centered * y_centered)],
    })
    table1 = pd.concat([df1, sum_row_1], ignore_index=True)

    df2 = pd.DataFrame({
        "i": np.arange(1, n + 1),
        "y_i": y_arr,
        "ŷ_i": y_hat,
        "û_i = y_i - ŷ_i": u_hat,
        "û_i^2": u_hat ** 2,
        "y_i - ȳ": y_arr - y_bar,
        "(y_i - ȳ)^2": (y_arr - y_bar) ** 2,
        "ŷ_i - ȳ": y_hat - y_bar,
        "(ŷ_i - ȳ)^2": (y_hat - y_bar) ** 2,
    })

    sum_row_2 = pd.DataFrame({
        "i": ["Σ"],
        "y_i": [np.sum(y_arr)],
        "ŷ_i": [np.sum(y_hat)],
        "û_i = y_i - ŷ_i": [np.sum(u_hat)],
        "û_i^2": [np.sum(u_hat ** 2)],
        "y_i - ȳ": [np.sum(y_arr - y_bar)],
        "(y_i - ȳ)^2": [np.sum((y_arr - y_bar) ** 2)],
        "ŷ_i - ȳ": [np.sum(y_hat - y_bar)],
        "(ŷ_i - ȳ)^2": [np.sum((y_hat - y_bar) ** 2)],
    })
    table2 = pd.concat([df2, sum_row_2], ignore_index=True)

    return {
        "n": n,
        "x": x_arr,
        "y": y_arr,
        "x_bar": x_bar,
        "y_bar": y_bar,
        "Sxx": sxx,
        "Sxy": sxy,
        "b0": b0,
        "b1": b1,
        "y_hat": y_hat,
        "u_hat": u_hat,
        "SCT": sct,
        "SCR": scr,
        "SCE": sce,
        "sigma2_hat": sigma2_hat,
        "var_b0": var_b0,
        "var_b1": var_b1,
        "se_b0": se_b0,
        "se_b1": se_b1,
        "ddl": n - 2,
        "table1": table1,
        "table2": table2,
    }


# ============================================================
# Intervalles de confiance
# ============================================================

def confidence_interval(theta_hat: float, se_theta: float, alpha: float, ddl: int) -> Dict:
    if not (0 < alpha < 1):
        raise ValueError("Le niveau alpha doit être strictement entre 0 et 1.")

    q = t.ppf(1 - alpha / 2, ddl)
    lower = theta_hat - q * se_theta
    upper = theta_hat + q * se_theta

    return {
        "alpha": alpha,
        "confidence_level": 1 - alpha,
        "quantile": q,
        "lower": lower,
        "upper": upper,
    }


# ============================================================
# Test d'hypothèse sur un paramètre
# ============================================================

def test_parameter(theta_hat: float, se_theta: float, theta0: float, alpha: float, ddl: int, alternative: str, param_name: str) -> Dict:
    if se_theta <= 0:
        raise ValueError("L'écart-type estimé doit être strictement positif.")
    if alternative not in {"bilateral", "left", "right"}:
        raise ValueError("Alternative invalide.")

    stat = (theta_hat - theta0) / se_theta
    alpha_label = format_percent_clean(alpha)

    if alternative == "bilateral":
        q = t.ppf(1 - alpha / 2, ddl)
        reject = abs(stat) > q
        p_value = 2 * (1 - t.cdf(abs(stat), ddl))
        h1 = rf"{param_name} \neq {theta0}"

        if reject:
            conclusion = (
                rf"Comme $|T_{{obs}}| = {abs(stat):.4f} > {q:.4f} = t_{{\alpha/2,{ddl}}}$, "
                rf"on rejette $H_0$ au seuil de {alpha_label}. "
                rf"Le paramètre {param_name} est statistiquement différent de {theta0}."
            )
        else:
            conclusion = (
                rf"Comme $|T_{{obs}}| = {abs(stat):.4f} < {q:.4f} = t_{{\alpha/2,{ddl}}}$, "
                rf"on ne rejette pas $H_0$ au seuil de {alpha_label}. "
                rf"Le paramètre {param_name} n'est pas statistiquement différent de {theta0}."
            )

    elif alternative == "left":
        q = t.ppf(alpha, ddl)
        reject = stat < q
        p_value = t.cdf(stat, ddl)
        h1 = rf"{param_name} < {theta0}"

        if reject:
            conclusion = (
                rf"Comme $T_{{obs}} = {stat:.4f} < {q:.4f} = -t_{{\alpha,{ddl}}}$, "
                rf"on rejette $H_0$ au seuil de {alpha_label}. "
                rf"Le paramètre {param_name} est statistiquement inférieur à {theta0}."
            )
        else:
            conclusion = (
                rf"Comme $T_{{obs}} = {stat:.4f} > {q:.4f} = -t_{{\alpha,{ddl}}}$, "
                rf"on ne rejette pas $H_0$ au seuil de {alpha_label}. "
                rf"Le paramètre {param_name} n'est pas statistiquement inférieur à {theta0}."
            )

    else:
        q = t.ppf(1 - alpha, ddl)
        reject = stat > q
        p_value = 1 - t.cdf(stat, ddl)
        h1 = rf"{param_name} > {theta0}"

        if reject:
            conclusion = (
                rf"Comme $T_{{obs}} = {stat:.4f} > {q:.4f} = t_{{\alpha,{ddl}}}$, "
                rf"on rejette $H_0$ au seuil de {alpha_label}. "
                rf"Le paramètre {param_name} est statistiquement supérieur à {theta0}."
            )
        else:
            conclusion = (
                rf"Comme $T_{{obs}} = {stat:.4f} < {q:.4f} = t_{{\alpha,{ddl}}}$, "
                rf"on ne rejette pas $H_0$ au seuil de {alpha_label}. "
                rf"Le paramètre {param_name} n'est pas statistiquement supérieur à {theta0}."
            )

    return {
        "theta_hat": theta_hat,
        "se_theta": se_theta,
        "theta0": theta0,
        "alpha": alpha,
        "alpha_label": alpha_label,
        "ddl": ddl,
        "alternative": alternative,
        "statistique": stat,
        "quantile": q,
        "p_value": p_value,
        "rejet_H0": reject,
        "H1": h1,
        "conclusion": conclusion,
        "param_name": param_name,
    }


# ============================================================
# Affichage
# ============================================================

def display_dataframe_nicely(df: pd.DataFrame, ndigits: int = 4):
    df_disp = df.copy()
    for col in df_disp.columns:
        if col == "i":
            continue
        df_disp[col] = df_disp[col].apply(lambda z: float(z) if pd.notnull(z) else z)
    st.dataframe(df_disp.style.format(lambda z: format_num(z, ndigits) if isinstance(z, (int, float, np.floating)) else z), use_container_width=True)



def tracer_regression(x: np.ndarray, y: np.ndarray, b0: float, b1: float):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x, y)
    x_sorted = np.sort(x)
    y_line = b0 + b1 * x_sorted
    ax.plot(x_sorted, y_line)
    ax.set_title("Nuage de points et droite de régression estimée")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig



def tracer_distribution_test_parametre(resultats_test: Dict):
    statistique = resultats_test["statistique"]
    quantile = resultats_test["quantile"]
    alpha = resultats_test["alpha"]
    alternative = resultats_test["alternative"]
    ddl = resultats_test["ddl"]
    theta0 = resultats_test["theta0"]
    param_name = resultats_test["param_name"]

    borne = max(4, abs(statistique) + 1, abs(quantile) + 1)
    x = np.linspace(-borne, borne, 3000)
    y = t.pdf(x, ddl)

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.plot(x, y, color="black", linewidth=1.5)

    alpha_pct = format_percent_clean(alpha)
    alpha_half_pct = format_percent_clean(alpha / 2)
    non_rejet_pct = format_percent_clean(1 - alpha)

    if alternative == "bilateral":
        mask_L = x <= -quantile
        mask_C = (x >= -quantile) & (x <= quantile)
        mask_R = x >= quantile
        ax.fill_between(x, 0, y, where=mask_L, alpha=0.5, label=f"Zone de rejet (α/2 = {alpha_half_pct})")
        ax.fill_between(x, 0, y, where=mask_R, alpha=0.5)
        ax.fill_between(x, 0, y, where=mask_C, alpha=0.3, label=f"Zone de non-rejet ({non_rejet_pct})")
        ax.axvline(-quantile, linewidth=1.2, linestyle="--")
        ax.axvline(quantile, linewidth=1.2, linestyle="--")
        ax.set_xticks([-quantile, 0, quantile])
        ax.set_xticklabels([f"{-quantile:.2f}", "0", f"{quantile:.2f}"])
    elif alternative == "left":
        mask_L = x <= quantile
        mask_C = x >= quantile
        ax.fill_between(x, 0, y, where=mask_L, alpha=0.5, label=f"Zone de rejet (α = {alpha_pct})")
        ax.fill_between(x, 0, y, where=mask_C, alpha=0.3, label=f"Zone de non-rejet ({non_rejet_pct})")
        ax.axvline(quantile, linewidth=1.2, linestyle="--")
        ax.set_xticks([quantile, 0])
        ax.set_xticklabels([f"{quantile:.2f}", "0"])
    else:
        mask_C = x <= quantile
        mask_R = x >= quantile
        ax.fill_between(x, 0, y, where=mask_R, alpha=0.5, label=f"Zone de rejet (α = {alpha_pct})")
        ax.fill_between(x, 0, y, where=mask_C, alpha=0.3, label=f"Zone de non-rejet ({non_rejet_pct})")
        ax.axvline(quantile, linewidth=1.2, linestyle="--")
        ax.set_xticks([0, quantile])
        ax.set_xticklabels(["0", f"{quantile:.2f}"])

    ax.axvline(statistique, color="red", linewidth=1.8, linestyle="-", label=f"T_obs = {statistique:.4f}")

    if alternative == "bilateral":
        titre_test = f"Test bilatéral : H₀ : {param_name} = {theta0} contre H₁ : {param_name} ≠ {theta0}"
    elif alternative == "left":
        titre_test = f"Test unilatéral gauche : H₀ : {param_name} = {theta0} contre H₁ : {param_name} < {theta0}"
    else:
        titre_test = f"Test unilatéral droit : H₀ : {param_name} = {theta0} contre H₁ : {param_name} > {theta0}"

    ax.set_title(f"{titre_test}
Loi de Student à {ddl} ddl (α = {alpha_pct}, t_obs = {statistique:.4f})", fontsize=11)
    ax.set_xlabel("t")
    ax.set_ylabel("Densité")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9, edgecolor="gray")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig



def afficher_bloc_test(resultats_test: Dict):
    param_name = resultats_test["param_name"]
    theta0 = resultats_test["theta0"]
    ddl = resultats_test["ddl"]
    stat = resultats_test["statistique"]
    q = resultats_test["quantile"]

    if param_name == "β_0":
        estimateur = "b_0"
        se_name = "s_{b_0}"
    else:
        estimateur = "b_1"
        se_name = "s_{b_1}"

    st.markdown("**i) Les hypothèses du test :**")
    st.latex(rf"H_0 : {param_name} = {theta0}")
    st.write("contre")
    st.latex(rf"H_1 : {resultats_test['H1']}")

    st.markdown("**ii) Statistique de test : loi et calcul**")
    st.write("Sous H₀, la statistique de test suit une loi de Student :")
    st.latex(rf"T = \frac{{{estimateur} - {theta0}}}{{{se_name}}} \sim_{{H_0}} t_{{{ddl}}}")
    st.write("Calculons la statistique de test :")
    st.latex(rf"T_{{obs}} = \frac{{{resultats_test['theta_hat']:.6f} - {theta0}}}{{{resultats_test['se_theta']:.6f}}} = {stat:.4f}")

    st.markdown("**iii) Règle de décision**")

    if resultats_test["alternative"] == "bilateral":
        st.markdown(rf"Comme le test est bilatéral, on prend le quantile $t_{{1-\alpha/2,{ddl}}}$. ")
        st.markdown(rf"On rejette $H_0$ si $|T_{{obs}}| > t_{{1-\alpha/2,{ddl}}} = {q:.4f}$. ")
        symbole = ">" if resultats_test["rejet_H0"] else "<"
        st.latex(rf"|T_{{obs}}| = {abs(stat):.4f} {symbole} {q:.4f}")
    elif resultats_test["alternative"] == "left":
        st.markdown(rf"Comme le test est unilatéral gauche, on prend le quantile $t_{{\alpha,{ddl}}}$. ")
        st.markdown(rf"On rejette $H_0$ si $T_{{obs}} < t_{{\alpha,{ddl}}} = {q:.4f}$. ")
        symbole = "<" if resultats_test["rejet_H0"] else ">"
        st.latex(rf"T_{{obs}} = {stat:.4f} {symbole} {q:.4f}")
    else:
        st.markdown(rf"Comme le test est unilatéral droit, on prend le quantile $t_{{1-\alpha,{ddl}}}$. ")
        st.markdown(rf"On rejette $H_0$ si $T_{{obs}} > t_{{1-\alpha,{ddl}}} = {q:.4f}$. ")
        symbole = ">" if resultats_test["rejet_H0"] else "<"
        st.latex(rf"T_{{obs}} = {stat:.4f} {symbole} {q:.4f}")

    st.markdown("**Conclusion :**")
    st.markdown(resultats_test["conclusion"])

    st.write(f"**p-value :** {resultats_test['p_value']:.4f}")

    st.markdown("**Illustration graphique**")
    fig = tracer_distribution_test_parametre(resultats_test)
    st.pyplot(fig)


# ============================================================
# Interface Streamlit
# ============================================================

st.title("Application Streamlit : régression linéaire simple")

st.markdown(
    r"""
Cette application estime le modèle :

\[
 y_i = \beta_0 + \beta_1 x_i + \varepsilon_i
\]

Elle calcule automatiquement :

- les estimateurs MCO \(b_0\) et \(b_1\),
- les tableaux intermédiaires,
- \(SCE\), \(SCR\), \(SCT\),
- la variance résiduelle estimée,
- \(s^2_{b_0}\) et \(s^2_{b_1}\),
- les écarts-types de \(b_0\) et \(b_1\),
- les intervalles de confiance optionnels,
- les tests d'hypothèse optionnels sur \(\beta_0\) et \(\beta_1\).
"""
)

col_left, col_right = st.columns([1, 1])

with col_left:
    x_text = st.text_area(
        "Valeurs de x",
        value="1 3 4 6 8 10 12 14 14 18",
        height=130,
        help="Séparer les valeurs par des espaces, virgules, points-virgules ou retours à la ligne."
    )

with col_right:
    y_text = st.text_area(
        "Valeurs de y",
        value="8 5 8 7 6 3 5 2 4 2",
        height=130,
        help="Séparer les valeurs par des espaces, virgules, points-virgules ou retours à la ligne."
    )

st.markdown("---")
st.subheader("Options d'analyse")

opt1, opt2 = st.columns(2)

with opt1:
    show_ci_b0 = st.checkbox("Construire l'intervalle de confiance de β₀", value=False)
    alpha_ci_b0 = None
    if show_ci_b0:
        alpha_ci_b0 = st.number_input("Niveau α pour IC de β₀", min_value=0.001, max_value=0.50, value=0.05, step=0.01, key="alpha_ci_b0")

    show_test_b0 = st.checkbox("Tester β₀", value=False)
    test_b0_options = {}
    if show_test_b0:
        test_b0_options["theta0"] = st.number_input("Valeur sous H₀ pour β₀", value=0.0, step=0.1, key="theta0_b0")
        test_b0_options["alpha"] = st.number_input("Niveau α du test pour β₀", min_value=0.001, max_value=0.50, value=0.05, step=0.01, key="alpha_test_b0")
        label_b0 = st.selectbox(
            "Type de test pour β₀",
            [
                "Bilatéral : H₁ : β₀ ≠ valeur",
                "Unilatéral gauche : H₁ : β₀ < valeur",
                "Unilatéral droit : H₁ : β₀ > valeur",
            ],
            key="alt_b0"
        )
        test_b0_options["alternative"] = {
            "Bilatéral : H₁ : β₀ ≠ valeur": "bilateral",
            "Unilatéral gauche : H₁ : β₀ < valeur": "left",
            "Unilatéral droit : H₁ : β₀ > valeur": "right",
        }[label_b0]

with opt2:
    show_ci_b1 = st.checkbox("Construire l'intervalle de confiance de β₁", value=False)
    alpha_ci_b1 = None
    if show_ci_b1:
        alpha_ci_b1 = st.number_input("Niveau α pour IC de β₁", min_value=0.001, max_value=0.50, value=0.05, step=0.01, key="alpha_ci_b1")

    show_test_b1 = st.checkbox("Tester β₁", value=False)
    test_b1_options = {}
    if show_test_b1:
        test_b1_options["theta0"] = st.number_input("Valeur sous H₀ pour β₁", value=0.0, step=0.1, key="theta0_b1")
        test_b1_options["alpha"] = st.number_input("Niveau α du test pour β₁", min_value=0.001, max_value=0.50, value=0.05, step=0.01, key="alpha_test_b1")
        label_b1 = st.selectbox(
            "Type de test pour β₁",
            [
                "Bilatéral : H₁ : β₁ ≠ valeur",
                "Unilatéral gauche : H₁ : β₁ < valeur",
                "Unilatéral droit : H₁ : β₁ > valeur",
            ],
            key="alt_b1"
        )
        test_b1_options["alternative"] = {
            "Bilatéral : H₁ : β₁ ≠ valeur": "bilateral",
            "Unilatéral gauche : H₁ : β₁ < valeur": "left",
            "Unilatéral droit : H₁ : β₁ > valeur": "right",
        }[label_b1]

st.markdown("---")

if st.button("Calculer"):
    try:
        x = parse_observations(x_text)
        y = parse_observations(y_text)

        if not x or not y:
            raise ValueError("Les deux séries x et y doivent être renseignées.")

        results = compute_simple_ols(x, y)

        st.subheader("1) Tableau de centrage")
        display_dataframe_nicely(results["table1"], ndigits=4)

        st.subheader("2) Estimateurs MCO")
        st.markdown("**Moyennes empiriques**")
        st.latex(rf"\bar{{x}} = {results['x_bar']:.4f} \qquad \bar{{y}} = {results['y_bar']:.4f}")

        st.markdown("**Sommes utiles**")
        st.latex(rf"S_{{xx}} = \sum (x_i - \bar{{x}})^2 = {results['Sxx']:.4f}")
        st.latex(rf"S_{{xy}} = \sum (x_i - \bar{{x}})(y_i - \bar{{y}}) = {results['Sxy']:.4f}")

        st.markdown("**Calcul de la pente et de l'ordonnée à l'origine**")
        st.latex(rf"b_1 = \frac{{S_{{xy}}}}{{S_{{xx}}}} = \frac{{{results['Sxy']:.4f}}}{{{results['Sxx']:.4f}}} = {results['b1']:.6f}")
        st.latex(rf"b_0 = \bar{{y}} - b_1\bar{{x}} = {results['y_bar']:.4f} - ({results['b1']:.6f})({results['x_bar']:.4f}) = {results['b0']:.6f}")

        st.latex(rf"\hat{{y}}_i = {results['b0']:.6f} + ({results['b1']:.6f})x_i")

        st.subheader("3) Tableau des valeurs ajustées et résidus")
        display_dataframe_nicely(results["table2"], ndigits=4)

        st.subheader("4) Sommes des carrés")
        st.latex(rf"SCT = \sum (y_i - \bar{{y}})^2 = {results['SCT']:.6f}")
        st.latex(rf"SCR = \sum \hat{{u}}_i^2 = {results['SCR']:.6f}")
        st.latex(rf"SCE = \sum (\hat{{y}}_i - \bar{{y}})^2 = {results['SCE']:.6f}")
        st.latex(rf"SCT = SCE + SCR = {results['SCE']:.6f} + {results['SCR']:.6f} = {results['SCT']:.6f}")

        st.subheader("5) Variances estimées et écarts-types")
        st.latex(rf"\hat{{\sigma}}^2 = \frac{{SCR}}{{n-2}} = \frac{{{results['SCR']:.6f}}}{{{results['n'] - 2}}} = {results['sigma2_hat']:.6f}")
        st.latex(rf"s^2_{{b_1}} = \frac{{\hat{{\sigma}}^2}}{{S_{{xx}}}} = \frac{{{results['sigma2_hat']:.6f}}}{{{results['Sxx']:.6f}}} = {results['var_b1']:.8f}")
        st.latex(rf"s^2_{{b_0}} = \hat{{\sigma}}^2 \left( \frac{{1}}{{n}} + \frac{{\bar{{x}}^2}}{{S_{{xx}}}} \right) = {results['var_b0']:.8f}")
        st.latex(rf"s_{{b_1}} = \sqrt{{s^2_{{b_1}}}} = {results['se_b1']:.6f}")
        st.latex(rf"s_{{b_0}} = \sqrt{{s^2_{{b_0}}}} = {results['se_b0']:.6f}")

        st.subheader("6) Résumé numérique")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("b₀", f"{results['b0']:.6f}")
        c2.metric("b₁", f"{results['b1']:.6f}")
        c3.metric("SCR", f"{results['SCR']:.6f}")
        c4.metric("σ̂²", f"{results['sigma2_hat']:.6f}")

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("s²_b₀", f"{results['var_b0']:.8f}")
        c6.metric("s²_b₁", f"{results['var_b1']:.8f}")
        c7.metric("s_b₀", f"{results['se_b0']:.6f}")
        c8.metric("s_b₁", f"{results['se_b1']:.6f}")

        st.subheader("7) Droite estimée")
        fig = tracer_regression(results["x"], results["y"], results["b0"], results["b1"])
        st.pyplot(fig)

        # Intervalles de confiance
        if show_ci_b0 or show_ci_b1:
            st.subheader("8) Intervalles de confiance")

            if show_ci_b0:
                ci_b0 = confidence_interval(results["b0"], results["se_b0"], alpha_ci_b0, results["ddl"])
                st.markdown("**Intervalle de confiance de β₀**")
                st.latex(rf"IC_{{{format_percent_clean(1 - alpha_ci_b0)}}}(\beta_0) = \left[b_0 - t_{{\alpha/2,{results['ddl']}}} s_{{b_0}},\ b_0 + t_{{\alpha/2,{results['ddl']}}} s_{{b_0}}\right]")
                st.latex(rf"IC(\beta_0) = [{ci_b0['lower']:.6f},\ {ci_b0['upper']:.6f}]")

            if show_ci_b1:
                ci_b1 = confidence_interval(results["b1"], results["se_b1"], alpha_ci_b1, results["ddl"])
                st.markdown("**Intervalle de confiance de β₁**")
                st.latex(rf"IC_{{{format_percent_clean(1 - alpha_ci_b1)}}}(\beta_1) = \left[b_1 - t_{{\alpha/2,{results['ddl']}}} s_{{b_1}},\ b_1 + t_{{\alpha/2,{results['ddl']}}} s_{{b_1}}\right]")
                st.latex(rf"IC(\beta_1) = [{ci_b1['lower']:.6f},\ {ci_b1['upper']:.6f}]")

        # Tests d'hypothèse
        if show_test_b0 or show_test_b1:
            st.subheader("9) Tests d'hypothèse sur les paramètres")

            if show_test_b0:
                res_test_b0 = test_parameter(
                    theta_hat=results["b0"],
                    se_theta=results["se_b0"],
                    theta0=test_b0_options["theta0"],
                    alpha=test_b0_options["alpha"],
                    ddl=results["ddl"],
                    alternative=test_b0_options["alternative"],
                    param_name="β_0",
                )
                st.markdown("### Test sur β₀")
                afficher_bloc_test(res_test_b0)

            if show_test_b1:
                res_test_b1 = test_parameter(
                    theta_hat=results["b1"],
                    se_theta=results["se_b1"],
                    theta0=test_b1_options["theta0"],
                    alpha=test_b1_options["alpha"],
                    ddl=results["ddl"],
                    alternative=test_b1_options["alternative"],
                    param_name="β_1",
                )
                st.markdown("### Test sur β₁")
                afficher_bloc_test(res_test_b1)

    except Exception as e:
        st.error(f"Erreur : {e}")
