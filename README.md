# Option Pricing with Black-Scholes-Merton

This project implements the Black-Scholes-Merton model to price Apple (AAPL) call and put options using real market data retrieved with `yfinance`.

## Project objectives

- Retrieve AAPL option market data
- Select an expiration close to 30 days
- Compute the actual time to maturity
- Price calls and puts using the Black-Scholes-Merton model
- Compare theoretical prices with market mid-prices
- Calculate the main Greeks
- Estimate implied volatility using Brent's root-finding method
- Analyze volatility smiles
- Evaluate the model using MSE and RMSE

## Main features

### Market data
The program retrieves:
- AAPL spot price
- available option expirations
- call and put option chains
- bid and ask prices
- market implied volatility

The market price of an option is approximated by the midpoint:

```text
Market Price = (Bid + Ask) / 2
```

### Black-Scholes-Merton pricing

The project uses the Black-Scholes-Merton model with a continuous dividend yield.

For a call:

```text
C = S exp(-qT) N(d1) - K exp(-rT) N(d2)
```

For a put:

```text
P = K exp(-rT) N(-d2) - S exp(-qT) N(-d1)
```

where:
- `S` = current stock price
- `K` = strike price
- `T` = time to maturity
- `r` = risk-free interest rate
- `q` = continuous dividend yield
- `sigma` = volatility

## Greeks

The following Greeks are calculated:

- Delta
- Gamma
- Vega
- Theta
- Rho

The project studies their evolution as a function of:
- strike price
- underlying stock price

## Implied volatility

Implied volatility is recalculated from market prices using Brent's numerical root-finding method (`scipy.optimize.brentq`).

The project also compares:
- market implied volatility
- computed implied volatility

and analyzes the volatility smile/skew.

## Model evaluation

The difference between theoretical and market prices is evaluated using:

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)

## Technologies

- Python
- yfinance
- pandas
- NumPy
- SciPy
- Matplotlib

## Project structure

```text
Pricing_options/
│
├── pricing_options_black_scholes_corrige.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── calls_market.csv
│   ├── puts_market.csv
│   └── pricing_summary.csv
│
├── figures/
│   └── generated charts
│
└── report/
    └── project report
```

## Installation

Install the required Python packages with:

```bash
pip install yfinance pandas numpy scipy matplotlib
```

## Running the project

Run:

```bash
python pricing_options_black_scholes_corrige.py
```

The script retrieves current market data, performs the pricing analysis, calculates the Greeks and implied volatility, and exports the results and figures.

## Notes

Market data changes over time, so numerical results may differ between executions.

This project is intended for educational and quantitative finance analysis purposes.
