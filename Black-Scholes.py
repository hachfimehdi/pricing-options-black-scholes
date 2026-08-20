import yfinance as yf
import pandas as pd
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# 1. PARAMÈTRES DU PROJET
# ============================================================

TICKER = "AAPL"

# Ici, on choisit l'échéance de marché la plus proche de 30 jours,
# puis on calcule la maturité exacte de cette échéance.
TARGET_DAYS = 30

# Hypothèse de taux sans risque.
# À modifier si vous souhaitez utiliser un taux de marché différent.
RISK_FREE_RATE = 0.03

# Dossier de sortie
OUTPUT_DIR = Path.home() / "Desktop" / "Pricing_options"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. FONCTIONS UTILITAIRES
# ============================================================

def save_figure(filename):
    """Met en page, sauvegarde puis ferme la figure courante."""
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()


def get_latest_spot(stock):
    """
    Récupère le dernier prix disponible du sous-jacent.
    On essaie d'abord des données intraday, puis on revient au daily
    si les données intraday ne sont pas disponibles.
    """
    try:
        intraday = stock.history(
            period="5d",
            interval="1m",
            prepost=False,
            auto_adjust=False
        )
        close = intraday["Close"].dropna()
        if not close.empty:
            return float(close.iloc[-1])
    except Exception:
        pass

    daily = stock.history(period="5d", auto_adjust=False)
    close = daily["Close"].dropna()

    if close.empty:
        raise RuntimeError("Impossible de récupérer le prix spot.")

    return float(close.iloc[-1])


def expiration_datetime(expiration):
    """
    Convertit une date d'échéance Yahoo en date/heure New York.
    On retient 16h00 comme approximation de la fin de séance.
    """
    return (
        pd.Timestamp(expiration)
        .tz_localize("America/New_York")
        + pd.Timedelta(hours=16)
    )


def choose_expiration(expirations, target_days=30):
    """
    Choisit l'échéance future dont la maturité est la plus proche
    du nombre de jours cible.
    """
    now = pd.Timestamp.now(tz="America/New_York")

    future_expirations = []
    for exp in expirations:
        exp_dt = expiration_datetime(exp)
        if exp_dt > now:
            days = (exp_dt - now).total_seconds() / (24 * 60 * 60)
            future_expirations.append((exp, exp_dt, days))

    if not future_expirations:
        raise RuntimeError("Aucune échéance future disponible.")

    selected = min(
        future_expirations,
        key=lambda x: abs(x[2] - target_days)
    )

    return selected


def estimate_continuous_dividend_yield(stock, spot):
    """
    Approximation simple du rendement annuel du dividende à partir
    des dividendes versés sur les 12 derniers mois.

    q est utilisé comme rendement de dividende continu dans
    Black-Scholes-Merton.

    Pour une étude professionnelle, on préférerait utiliser les
    dividendes futurs attendus / ex-dividend dates.
    """
    try:
        hist = stock.history(period="1y", actions=True, auto_adjust=False)

        if "Dividends" not in hist.columns:
            return 0.0

        annual_dividend = float(hist["Dividends"].fillna(0).sum())

        if annual_dividend <= 0 or spot <= 0:
            return 0.0

        simple_yield = annual_dividend / spot

        # Conversion approximative d'un rendement simple en taux continu.
        return float(np.log1p(simple_yield))

    except Exception:
        return 0.0


def build_market_price(df):
    """
    Construit un prix de marché à partir du midpoint bid/ask.

    On n'utilise le midpoint que lorsque :
    - bid > 0
    - ask > 0
    - ask >= bid

    Les autres cotations sont laissées à NaN plutôt que d'utiliser
    lastPrice, car un lastPrice peut être ancien.
    """
    df = df.copy()

    valid_quote = (
        df["bid"].notna()
        & df["ask"].notna()
        & (df["bid"] > 0)
        & (df["ask"] > 0)
        & (df["ask"] >= df["bid"])
    )

    df["marketPrice"] = np.nan
    df.loc[valid_quote, "marketPrice"] = (
        df.loc[valid_quote, "bid"] + df.loc[valid_quote, "ask"]
    ) / 2

    df["spread"] = df["ask"] - df["bid"]
    df["relativeSpread"] = np.where(
        df["marketPrice"] > 0,
        df["spread"] / df["marketPrice"],
        np.nan
    )

    return df


def valid_market_iv(x):
    """Retourne une volatilité Yahoo exploitable ou NaN."""
    sigma = x["impliedVolatility"]

    if pd.isna(sigma) or not np.isfinite(sigma) or sigma <= 0:
        return np.nan

    return float(sigma)


# ============================================================
# 3. BLACK-SCHOLES-MERTON
# ============================================================

def d1(S, K, T, r, sigma, q=0.0):
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        return np.nan

    return (
        np.log(S / K)
        + (r - q + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))


def d2(S, K, T, r, sigma, q=0.0):
    d_1 = d1(S, K, T, r, sigma, q)

    if np.isnan(d_1):
        return np.nan

    return d_1 - sigma * np.sqrt(T)


def black_scholes(S, K, T, r, sigma, option_type, q=0.0):
    """
    Prix Black-Scholes avec rendement de dividende continu q.
    """
    if (
        not np.isfinite(S)
        or not np.isfinite(K)
        or not np.isfinite(T)
        or not np.isfinite(r)
        or not np.isfinite(sigma)
        or not np.isfinite(q)
        or S <= 0
        or K <= 0
        or T <= 0
        or sigma <= 0
    ):
        return np.nan

    d_1 = d1(S, K, T, r, sigma, q)
    d_2 = d2(S, K, T, r, sigma, q)

    if option_type == "call":
        return (
            S * np.exp(-q * T) * norm.cdf(d_1)
            - K * np.exp(-r * T) * norm.cdf(d_2)
        )

    if option_type == "put":
        return (
            K * np.exp(-r * T) * norm.cdf(-d_2)
            - S * np.exp(-q * T) * norm.cdf(-d_1)
        )

    raise ValueError("option_type doit être 'call' ou 'put'.")


# ============================================================
# 4. GREEKS
# ============================================================

def delta_call(S, K, T, r, sigma, q=0.0):
    d_1 = d1(S, K, T, r, sigma, q)

    if np.isnan(d_1):
        return np.nan

    return np.exp(-q * T) * norm.cdf(d_1)


def delta_put(S, K, T, r, sigma, q=0.0):
    d_1 = d1(S, K, T, r, sigma, q)

    if np.isnan(d_1):
        return np.nan

    return np.exp(-q * T) * (norm.cdf(d_1) - 1)


def gamma(S, K, T, r, sigma, q=0.0):
    d_1 = d1(S, K, T, r, sigma, q)

    if np.isnan(d_1):
        return np.nan

    return (
        np.exp(-q * T)
        * norm.pdf(d_1)
        / (S * sigma * np.sqrt(T))
    )


def vega(S, K, T, r, sigma, q=0.0):
    """
    Vega brut : variation du prix pour une variation de sigma de 1.00.
    Pour obtenir le Vega par +1 point de volatilité, diviser par 100.
    """
    d_1 = d1(S, K, T, r, sigma, q)

    if np.isnan(d_1):
        return np.nan

    return (
        S
        * np.exp(-q * T)
        * norm.pdf(d_1)
        * np.sqrt(T)
    )


def theta_call(S, K, T, r, sigma, q=0.0):
    """
    Theta annualisé.
    Pour obtenir un theta approximatif par jour, diviser par 365.
    """
    d_1 = d1(S, K, T, r, sigma, q)
    d_2 = d2(S, K, T, r, sigma, q)

    if np.isnan(d_1) or np.isnan(d_2):
        return np.nan

    term1 = (
        -S
        * np.exp(-q * T)
        * norm.pdf(d_1)
        * sigma
        / (2 * np.sqrt(T))
    )

    term2 = (
        q
        * S
        * np.exp(-q * T)
        * norm.cdf(d_1)
    )

    term3 = (
        -r
        * K
        * np.exp(-r * T)
        * norm.cdf(d_2)
    )

    return term1 + term2 + term3


def theta_put(S, K, T, r, sigma, q=0.0):
    """
    Theta annualisé.
    """
    d_1 = d1(S, K, T, r, sigma, q)
    d_2 = d2(S, K, T, r, sigma, q)

    if np.isnan(d_1) or np.isnan(d_2):
        return np.nan

    term1 = (
        -S
        * np.exp(-q * T)
        * norm.pdf(d_1)
        * sigma
        / (2 * np.sqrt(T))
    )

    term2 = (
        -q
        * S
        * np.exp(-q * T)
        * norm.cdf(-d_1)
    )

    term3 = (
        r
        * K
        * np.exp(-r * T)
        * norm.cdf(-d_2)
    )

    return term1 + term2 + term3


def rho_call(S, K, T, r, sigma, q=0.0):
    d_2 = d2(S, K, T, r, sigma, q)

    if np.isnan(d_2):
        return np.nan

    return (
        K
        * T
        * np.exp(-r * T)
        * norm.cdf(d_2)
    )


def rho_put(S, K, T, r, sigma, q=0.0):
    d_2 = d2(S, K, T, r, sigma, q)

    if np.isnan(d_2):
        return np.nan

    return (
        -K
        * T
        * np.exp(-r * T)
        * norm.cdf(-d_2)
    )


# ============================================================
# 5. VOLATILITÉ IMPLICITE PAR BRENT
# ============================================================

def arbitrage_bounds(S, K, T, r, option_type, q=0.0):
    """
    Bornes théoriques simples d'une option européenne.
    """
    discounted_spot = S * np.exp(-q * T)
    discounted_strike = K * np.exp(-r * T)

    if option_type == "call":
        lower = max(discounted_spot - discounted_strike, 0.0)
        upper = discounted_spot
    elif option_type == "put":
        lower = max(discounted_strike - discounted_spot, 0.0)
        upper = discounted_strike
    else:
        raise ValueError("option_type doit être 'call' ou 'put'.")

    return lower, upper


def implied_volatility(
    option_price,
    S,
    K,
    T,
    r,
    option_type,
    q=0.0,
    sigma_min=1e-6,
    sigma_max=5.0
):
    """
    Inverse Black-Scholes avec brentq.
    """
    if (
        pd.isna(option_price)
        or not np.isfinite(option_price)
        or option_price <= 0
        or T <= 0
    ):
        return np.nan

    lower, upper = arbitrage_bounds(
        S, K, T, r, option_type, q
    )

    tolerance = 1e-8

    if option_price < lower - tolerance:
        return np.nan

    if option_price > upper + tolerance:
        return np.nan

    def objective_function(sigma):
        return (
            black_scholes(
                S,
                K,
                T,
                r,
                sigma,
                option_type,
                q
            )
            - option_price
        )

    f_low = objective_function(sigma_min)
    f_high = objective_function(sigma_max)

    if not np.isfinite(f_low) or not np.isfinite(f_high):
        return np.nan

    # brentq exige un changement de signe sur l'intervalle.
    if f_low * f_high > 0:
        return np.nan

    try:
        return brentq(
            objective_function,
            sigma_min,
            sigma_max,
            xtol=1e-10,
            rtol=1e-10,
            maxiter=200
        )
    except (ValueError, RuntimeError):
        return np.nan


# ============================================================
# 6. RÉCUPÉRATION DES DONNÉES DE MARCHÉ
# ============================================================

stock = yf.Ticker(TICKER)

spot_price = get_latest_spot(stock)
S = spot_price

expirations = stock.options

if len(expirations) == 0:
    raise RuntimeError(
        f"Aucune échéance d'option disponible pour {TICKER}."
    )

expiration, expiration_date, days_to_expiration = choose_expiration(
    expirations,
    TARGET_DAYS
)

now = pd.Timestamp.now(tz="America/New_York")

T = (
    expiration_date - now
).total_seconds() / (365 * 24 * 60 * 60)

if T <= 0:
    raise RuntimeError("La maturité calculée est négative ou nulle.")

r = RISK_FREE_RATE
q = estimate_continuous_dividend_yield(stock, S)

print("=" * 60)
print(f"Sous-jacent : {TICKER}")
print(f"Spot utilisé : {S:.4f}")
print(f"Échéance sélectionnée : {expiration}")
print(f"Jours jusqu'à l'échéance : {days_to_expiration:.4f}")
print(f"Maturité T : {T:.8f} année")
print(f"Taux sans risque r : {r:.4%}")
print(f"Rendement de dividende continu q estimé : {q:.4%}")
print("=" * 60)

option_chain = stock.option_chain(expiration)

calls = option_chain.calls.copy()
puts = option_chain.puts.copy()

calls = build_market_price(calls)
puts = build_market_price(puts)

calls["marketIV"] = calls.apply(valid_market_iv, axis=1)
puts["marketIV"] = puts.apply(valid_market_iv, axis=1)


# ============================================================
# 7. PRIX BLACK-SCHOLES À PARTIR DE L'IV DE MARCHÉ
# ============================================================

calls["BS_price"] = calls.apply(
    lambda x: black_scholes(
        S,
        x["strike"],
        T,
        r,
        x["marketIV"],
        "call",
        q
    ),
    axis=1
)

puts["BS_price"] = puts.apply(
    lambda x: black_scholes(
        S,
        x["strike"],
        T,
        r,
        x["marketIV"],
        "put",
        q
    ),
    axis=1
)

# Erreur uniquement lorsque le midpoint bid/ask est valide.
calls["error_BS_Market"] = (
    calls["BS_price"] - calls["marketPrice"]
)

puts["error_BS_Market"] = (
    puts["BS_price"] - puts["marketPrice"]
)


# ============================================================
# 8. GRAPHIQUES : BS VS MARCHÉ
# ============================================================

calls_error_plot = calls[
    calls["error_BS_Market"].notna()
].sort_values("strike")

puts_error_plot = puts[
    puts["error_BS_Market"].notna()
].sort_values("strike")

plt.figure()
plt.scatter(
    calls_error_plot["strike"],
    calls_error_plot["error_BS_Market"]
)
plt.axhline(0, linewidth=1)
plt.xlabel("Strike")
plt.ylabel("Erreur BS - Marché")
plt.title("Erreur de pricing Black-Scholes vs Strike (Calls)")
save_figure("bs_error_calls.png")

plt.figure()
plt.scatter(
    puts_error_plot["strike"],
    puts_error_plot["error_BS_Market"]
)
plt.axhline(0, linewidth=1)
plt.xlabel("Strike")
plt.ylabel("Erreur BS - Marché")
plt.title("Erreur de pricing Black-Scholes vs Strike (Puts)")
save_figure("bs_error_puts.png")


def plot_bs_vs_market(df, option_name, filename):
    plot_df = df[
        df["marketPrice"].notna()
        & df["BS_price"].notna()
    ].copy()

    if plot_df.empty:
        print(
            f"Aucune cotation valide pour le graphique "
            f"BS vs marché ({option_name})."
        )
        return

    min_price = min(
        plot_df["marketPrice"].min(),
        plot_df["BS_price"].min()
    )

    max_price = max(
        plot_df["marketPrice"].max(),
        plot_df["BS_price"].max()
    )

    plt.figure()
    plt.scatter(
        plot_df["marketPrice"],
        plot_df["BS_price"]
    )
    plt.plot(
        [min_price, max_price],
        [min_price, max_price]
    )
    plt.xlabel("Prix de marché (mid bid/ask)")
    plt.ylabel("Prix Black-Scholes-Merton")
    plt.title(
        f"Prix Black-Scholes vs Prix de marché ({option_name})"
    )
    save_figure(filename)


plot_bs_vs_market(
    calls,
    "Calls",
    "bs_vs_market_calls.png"
)

plot_bs_vs_market(
    puts,
    "Puts",
    "bs_vs_market_puts.png"
)


# ============================================================
# 9. GREEKS POUR CHAQUE STRIKE DE MARCHÉ
# ============================================================

def add_call_greeks(df):
    df = df.copy()

    df["delta_k"] = df.apply(
        lambda x: delta_call(
            S, x["strike"], T, r, x["marketIV"], q
        ),
        axis=1
    )

    df["gamma_k"] = df.apply(
        lambda x: gamma(
            S, x["strike"], T, r, x["marketIV"], q
        ),
        axis=1
    )

    df["vega_k"] = df.apply(
        lambda x: vega(
            S, x["strike"], T, r, x["marketIV"], q
        ),
        axis=1
    )

    df["theta_k"] = df.apply(
        lambda x: theta_call(
            S, x["strike"], T, r, x["marketIV"], q
        ),
        axis=1
    )

    df["rho_k"] = df.apply(
        lambda x: rho_call(
            S, x["strike"], T, r, x["marketIV"], q
        ),
        axis=1
    )

    # Colonnes avec conventions plus usuelles
    df["vega_1pct"] = df["vega_k"] / 100
    df["theta_day"] = df["theta_k"] / 365
    df["rho_1pct"] = df["rho_k"] / 100

    return df


def add_put_greeks(df):
    df = df.copy()

    df["delta_k"] = df.apply(
        lambda x: delta_put(
            S, x["strike"], T, r, x["marketIV"], q
        ),
        axis=1
    )

    df["gamma_k"] = df.apply(
        lambda x: gamma(
            S, x["strike"], T, r, x["marketIV"], q
        ),
        axis=1
    )

    df["vega_k"] = df.apply(
        lambda x: vega(
            S, x["strike"], T, r, x["marketIV"], q
        ),
        axis=1
    )

    df["theta_k"] = df.apply(
        lambda x: theta_put(
            S, x["strike"], T, r, x["marketIV"], q
        ),
        axis=1
    )

    df["rho_k"] = df.apply(
        lambda x: rho_put(
            S, x["strike"], T, r, x["marketIV"], q
        ),
        axis=1
    )

    df["vega_1pct"] = df["vega_k"] / 100
    df["theta_day"] = df["theta_k"] / 365
    df["rho_1pct"] = df["rho_k"] / 100

    return df


calls = add_call_greeks(calls)
puts = add_put_greeks(puts)


def plot_greek_vs_strike(
    df,
    column,
    ylabel,
    title,
    filename
):
    plot_df = df[
        df[column].notna()
    ].sort_values("strike")

    if plot_df.empty:
        print(f"Aucune donnée pour {title}.")
        return

    plt.figure()
    plt.plot(
        plot_df["strike"],
        plot_df[column],
        marker="o",
        markersize=3
    )
    plt.xlabel("Strike")
    plt.ylabel(ylabel)
    plt.title(title)
    save_figure(filename)


plot_greek_vs_strike(
    calls,
    "delta_k",
    "Delta",
    "Call Delta vs Strike",
    "call_delta_strike.png"
)

plot_greek_vs_strike(
    calls,
    "gamma_k",
    "Gamma",
    "Call Gamma vs Strike",
    "call_gamma_strike.png"
)

plot_greek_vs_strike(
    calls,
    "vega_1pct",
    "Vega (pour +1 point de volatilité)",
    "Call Vega vs Strike",
    "call_vega_strike.png"
)

plot_greek_vs_strike(
    calls,
    "theta_day",
    "Theta par jour",
    "Call Theta vs Strike",
    "call_theta_strike.png"
)

plot_greek_vs_strike(
    calls,
    "rho_1pct",
    "Rho (pour +1 point de taux)",
    "Call Rho vs Strike",
    "call_rho_strike.png"
)


plot_greek_vs_strike(
    puts,
    "delta_k",
    "Delta",
    "Put Delta vs Strike",
    "put_delta_strike.png"
)

plot_greek_vs_strike(
    puts,
    "gamma_k",
    "Gamma",
    "Put Gamma vs Strike",
    "put_gamma_strike.png"
)

plot_greek_vs_strike(
    puts,
    "vega_1pct",
    "Vega (pour +1 point de volatilité)",
    "Put Vega vs Strike",
    "put_vega_strike.png"
)

plot_greek_vs_strike(
    puts,
    "theta_day",
    "Theta par jour",
    "Put Theta vs Strike",
    "put_theta_strike.png"
)

plot_greek_vs_strike(
    puts,
    "rho_1pct",
    "Rho (pour +1 point de taux)",
    "Put Rho vs Strike",
    "put_rho_strike.png"
)


# ============================================================
# 10. SENSIBILITÉ DES GREEKS AU PRIX DU SOUS-JACENT
# ============================================================

S_range = np.linspace(
    0.5 * spot_price,
    1.5 * spot_price,
    200
)

K_ATM = spot_price
SIGMA_FIXED = 0.25


def plot_sensitivity(
    x,
    y,
    xlabel,
    ylabel,
    title,
    filename
):
    plt.figure()
    plt.plot(x, y)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    save_figure(filename)


call_delta_S = [
    delta_call(
        s, K_ATM, T, r, SIGMA_FIXED, q
    )
    for s in S_range
]

gamma_S = [
    gamma(
        s, K_ATM, T, r, SIGMA_FIXED, q
    )
    for s in S_range
]

vega_S = [
    vega(
        s, K_ATM, T, r, SIGMA_FIXED, q
    ) / 100
    for s in S_range
]

call_theta_S = [
    theta_call(
        s, K_ATM, T, r, SIGMA_FIXED, q
    ) / 365
    for s in S_range
]

call_rho_S = [
    rho_call(
        s, K_ATM, T, r, SIGMA_FIXED, q
    ) / 100
    for s in S_range
]


put_delta_S = [
    delta_put(
        s, K_ATM, T, r, SIGMA_FIXED, q
    )
    for s in S_range
]

put_theta_S = [
    theta_put(
        s, K_ATM, T, r, SIGMA_FIXED, q
    ) / 365
    for s in S_range
]

put_rho_S = [
    rho_put(
        s, K_ATM, T, r, SIGMA_FIXED, q
    ) / 100
    for s in S_range
]


plot_sensitivity(
    S_range,
    call_delta_S,
    "Prix du sous-jacent S",
    "Delta",
    "Call Delta vs Underlying Price",
    "call_delta_underlying.png"
)

plot_sensitivity(
    S_range,
    gamma_S,
    "Prix du sous-jacent S",
    "Gamma",
    "Call Gamma vs Underlying Price",
    "call_gamma_underlying.png"
)

plot_sensitivity(
    S_range,
    vega_S,
    "Prix du sous-jacent S",
    "Vega (+1 point de volatilité)",
    "Call Vega vs Underlying Price",
    "call_vega_underlying.png"
)

plot_sensitivity(
    S_range,
    call_theta_S,
    "Prix du sous-jacent S",
    "Theta par jour",
    "Call Theta vs Underlying Price",
    "call_theta_underlying.png"
)

plot_sensitivity(
    S_range,
    call_rho_S,
    "Prix du sous-jacent S",
    "Rho (+1 point de taux)",
    "Call Rho vs Underlying Price",
    "call_rho_underlying.png"
)


plot_sensitivity(
    S_range,
    put_delta_S,
    "Prix du sous-jacent S",
    "Delta",
    "Put Delta vs Underlying Price",
    "put_delta_underlying.png"
)

plot_sensitivity(
    S_range,
    gamma_S,
    "Prix du sous-jacent S",
    "Gamma",
    "Put Gamma vs Underlying Price",
    "put_gamma_underlying.png"
)

plot_sensitivity(
    S_range,
    vega_S,
    "Prix du sous-jacent S",
    "Vega (+1 point de volatilité)",
    "Put Vega vs Underlying Price",
    "put_vega_underlying.png"
)

plot_sensitivity(
    S_range,
    put_theta_S,
    "Prix du sous-jacent S",
    "Theta par jour",
    "Put Theta vs Underlying Price",
    "put_theta_underlying.png"
)

plot_sensitivity(
    S_range,
    put_rho_S,
    "Prix du sous-jacent S",
    "Rho (+1 point de taux)",
    "Put Rho vs Underlying Price",
    "put_rho_underlying.png"
)


# ============================================================
# 11. VOLATILITÉ IMPLICITE RECALCULÉE À PARTIR DU MIDPOINT
# ============================================================

calls["impliedVolatilityBS"] = calls.apply(
    lambda x: implied_volatility(
        x["marketPrice"],
        S,
        x["strike"],
        T,
        r,
        "call",
        q
    ),
    axis=1
)

puts["impliedVolatilityBS"] = puts.apply(
    lambda x: implied_volatility(
        x["marketPrice"],
        S,
        x["strike"],
        T,
        r,
        "put",
        q
    ),
    axis=1
)


# ============================================================
# 12. GRAPHIQUES DE VOLATILITÉ
# ============================================================

calls_market_iv_plot = calls[
    calls["marketIV"].notna()
].sort_values("strike")

puts_market_iv_plot = puts[
    puts["marketIV"].notna()
].sort_values("strike")

calls_computed_iv_plot = calls[
    calls["impliedVolatilityBS"].notna()
].sort_values("strike")

puts_computed_iv_plot = puts[
    puts["impliedVolatilityBS"].notna()
].sort_values("strike")


plt.figure()
plt.plot(
    calls_market_iv_plot["strike"],
    calls_market_iv_plot["marketIV"],
    marker="o",
    markersize=3
)
plt.xlabel("Strike")
plt.ylabel("Volatilité implicite")
plt.title("Volatility Smile - Call Options")
save_figure("implied_call_vol_smile.png")


plt.figure()
plt.plot(
    puts_market_iv_plot["strike"],
    puts_market_iv_plot["marketIV"],
    marker="o",
    markersize=3
)
plt.xlabel("Strike")
plt.ylabel("Volatilité implicite")
plt.title("Volatility Smile - Put Options")
save_figure("implied_put_vol_smile.png")


plt.figure()
plt.plot(
    calls_computed_iv_plot["strike"],
    calls_computed_iv_plot["impliedVolatilityBS"],
    marker="o",
    markersize=3
)
plt.xlabel("Strike")
plt.ylabel("Volatilité implicite recalculée")
plt.title("Volatility Smile - Calls - IV recalculée")
save_figure("implied_vol_smile_BS_calls.png")


plt.figure()
plt.plot(
    puts_computed_iv_plot["strike"],
    puts_computed_iv_plot["impliedVolatilityBS"],
    marker="o",
    markersize=3
)
plt.xlabel("Strike")
plt.ylabel("Volatilité implicite recalculée")
plt.title("Volatility Smile - Puts - IV recalculée")
save_figure("implied_vol_smile_BS_puts.png")


# Comparaison uniquement sur les lignes ayant les deux IV.
calls_iv_comparison = calls[
    calls["marketIV"].notna()
    & calls["impliedVolatilityBS"].notna()
].sort_values("strike")

plt.figure()
plt.scatter(
    calls_iv_comparison["strike"],
    calls_iv_comparison["marketIV"],
    label="Market IV"
)
plt.scatter(
    calls_iv_comparison["strike"],
    calls_iv_comparison["impliedVolatilityBS"],
    label="Computed IV",
    marker="x"
)
plt.xlabel("Strike")
plt.ylabel("Volatilité")
plt.title(
    "Implied Volatility: Market vs Computed - Calls"
)
plt.legend()
save_figure(
    "comparison_implied_vol_smile_BS_VS_Market_calls.png"
)


puts_iv_comparison = puts[
    puts["marketIV"].notna()
    & puts["impliedVolatilityBS"].notna()
].sort_values("strike")

plt.figure()
plt.scatter(
    puts_iv_comparison["strike"],
    puts_iv_comparison["marketIV"],
    label="Market IV"
)
plt.scatter(
    puts_iv_comparison["strike"],
    puts_iv_comparison["impliedVolatilityBS"],
    label="Computed IV",
    marker="x"
)
plt.xlabel("Strike")
plt.ylabel("Volatilité")
plt.title(
    "Implied Volatility: Market vs Computed - Puts"
)
plt.legend()
save_figure(
    "comparison_implied_vol_smile_BS_VS_Market_puts.png"
)


# ============================================================
# 13. MÉTRIQUES D'ERREUR
# ============================================================

def compute_error_metrics(series):
    valid = series.dropna()

    if valid.empty:
        return np.nan, np.nan, 0

    mse = float(np.mean(valid**2))
    rmse = float(np.sqrt(mse))

    return mse, rmse, len(valid)


mse_calls_BS, rmse_calls_BS, n_calls = compute_error_metrics(
    calls["error_BS_Market"]
)

mse_puts_BS, rmse_puts_BS, n_puts = compute_error_metrics(
    puts["error_BS_Market"]
)

print("\n" + "=" * 60)
print("RÉSULTATS DE COMPARAISON")
print("=" * 60)

print(
    f"Calls : n={n_calls}, "
    f"RMSE={rmse_calls_BS:.6f}, "
    f"MSE={mse_calls_BS:.6f}"
)

print(
    f"Puts  : n={n_puts}, "
    f"RMSE={rmse_puts_BS:.6f}, "
    f"MSE={mse_puts_BS:.6f}"
)

print(
    f"IV recalculées valides - Calls : "
    f"{calls['impliedVolatilityBS'].notna().sum()} "
    f"/ {len(calls)}"
)

print(
    f"IV recalculées valides - Puts : "
    f"{puts['impliedVolatilityBS'].notna().sum()} "
    f"/ {len(puts)}"
)


# ============================================================
# 14. EXPORT DES DONNÉES
# ============================================================

calls.to_csv(
    OUTPUT_DIR / "calls_market.csv",
    index=False
)

puts.to_csv(
    OUTPUT_DIR / "puts_market.csv",
    index=False
)

summary = pd.DataFrame(
    {
        "ticker": [TICKER],
        "spot": [S],
        "expiration": [expiration],
        "days_to_expiration": [days_to_expiration],
        "T_years": [T],
        "risk_free_rate": [r],
        "dividend_yield_q": [q],
        "calls_used_for_error": [n_calls],
        "puts_used_for_error": [n_puts],
        "calls_mse": [mse_calls_BS],
        "calls_rmse": [rmse_calls_BS],
        "puts_mse": [mse_puts_BS],
        "puts_rmse": [rmse_puts_BS],
    }
)

summary.to_csv(
    OUTPUT_DIR / "pricing_summary.csv",
    index=False
)

print("\nFichiers enregistrés dans :")
print(OUTPUT_DIR)

print("\nAnalyse terminée.")
