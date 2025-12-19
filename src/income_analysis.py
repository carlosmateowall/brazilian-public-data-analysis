'''
Análise de Desigualdade de Renda no Brasil.
Fonte: IBGE — Pesquisa Nacional por Amostra de Domicílios (PNAD).
'''

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from loguru import logger

# Configuração visual
plt.rcParams.update({
    "figure.figsize": (12, 6),
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False
})
sns.set_palette("husl")


def load_ibge_data(filepath: str) -> pd.DataFrame:
    '''Carrega dados do IBGE.'''
    logger.info(f"Carregando dados: {filepath}")
    df = pd.read_csv(filepath, encoding="utf-8", sep=";")
    logger.info(f"✅ {len(df)} registros | {df.shape[1]} colunas")
    return df


def analyze_income_distribution(df: pd.DataFrame):
    '''Análise de distribuição de renda por região.'''
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Boxplot de renda por região
    regioes = df.groupby("regiao")["renda_mensal"].describe()
    df.boxplot(column="renda_mensal", by="regiao", ax=axes[0])
    axes[0].set_title("Distribuição de Renda por Região")
    axes[0].set_xlabel("Região")
    axes[0].set_ylabel("Renda Mensal (R$)")

    # Gini por estado
    gini_estado = df.groupby("estado")["gini"].mean().sort_values(ascending=False)
    gini_estado.plot(kind="bar", ax=axes[1], color="steelblue")
    axes[1].set_title("Coeficiente de Gini por Estado")
    axes[1].set_xlabel("Estado")
    axes[1].set_ylabel("Gini")
    axes[1].tick_params(axis="x", rotation=45)

    plt.suptitle("Desigualdade de Renda — Brasil", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/desigualdade_renda.png", dpi=150, bbox_inches="tight")
    plt.show()
    logger.info("✅ Gráfico salvo em outputs/desigualdade_renda.png")


def compute_lorenz_curve(incomes: pd.Series) -> tuple:
    '''Calcula a Curva de Lorenz para análise de desigualdade.'''
    sorted_incomes = np.sort(incomes.dropna())
    cumulative_income = np.cumsum(sorted_incomes) / sorted_incomes.sum()
    cumulative_share = np.linspace(0, 1, len(sorted_incomes))
    return cumulative_share, cumulative_income


def compute_gini(incomes: pd.Series) -> float:
    '''Calcula o Coeficiente de Gini.'''
    x, y = compute_lorenz_curve(incomes)
    # Área abaixo da curva de Lorenz
    B = np.trapz(y, x)
    # Gini = 1 - 2B
    return round(1 - 2 * B, 4)


def generate_synthetic_brazil_data(n: int = 10_000) -> pd.DataFrame:
    '''Gera dados sintéticos representativos do Brasil para demonstração.'''
    np.random.seed(42)
    regioes = {
        "Norte":     {"renda_media": 1_800, "gini_base": 0.52},
        "Nordeste":  {"renda_media": 1_600, "gini_base": 0.55},
        "Centro-Oeste": {"renda_media": 2_800, "gini_base": 0.49},
        "Sudeste":   {"renda_media": 3_200, "gini_base": 0.48},
        "Sul":       {"renda_media": 2_900, "gini_base": 0.44},
    }

    records = []
    for regiao, params in regioes.items():
        n_regiao = n // len(regioes)
        rendas = np.random.lognormal(
            mean=np.log(params["renda_media"]),
            sigma=0.8,
            size=n_regiao
        )
        for renda in rendas:
            records.append({
                "regiao": regiao,
                "renda_mensal": round(renda, 2),
                "gini": params["gini_base"] + np.random.normal(0, 0.02),
                "escolaridade_anos": np.random.randint(0, 20),
            })

    return pd.DataFrame(records)


if __name__ == "__main__":
    df = generate_synthetic_brazil_data()
    gini_nacional = compute_gini(df["renda_mensal"])
    logger.info(f"🇧🇷 Gini Nacional (simulado): {gini_nacional}")
    print(df.groupby("regiao")["renda_mensal"].describe().round(2))
