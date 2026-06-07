WEIGHTS = {
    "technical":   0.30,
    "fundamental": 0.30,
    "eps":         0.20,
    "valuation":   0.20,
}

SCORE_LABELS = [
    (75, "強力買入 (Strong Buy)",  "bold green"),
    (60, "買入 (Buy)",             "green"),
    (45, "持有/觀望 (Hold/Watch)", "yellow"),
    (30, "賣出 (Sell)",            "red"),
    (0,  "強力賣出 (Strong Sell)", "bold red"),
]

# Taiwan sector average P/E benchmarks
SECTOR_PE_BENCHMARKS = {
    "Technology":         22.0,
    "Semiconductors":     20.0,
    "Financial Services": 12.0,
    "Consumer Cyclical":  18.0,
    "Industrials":        16.0,
    "Healthcare":         25.0,
    "Communication":      18.0,
    "Utilities":          14.0,
    "Basic Materials":    14.0,
    "Energy":             12.0,
    "default":            18.0,
}

# How many years of price history to fetch
DEFAULT_PERIOD = "2y"
