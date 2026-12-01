# Trading 212 Daily Advisor: Autonomous Operations & Reliability Rules

## 1. Autonomous Scheduling & Laptop-Off Guarantee
- **Cloud-First Execution**: The daily pipeline runs autonomously in GitHub Actions (`.github/workflows/daily_trading_digest.yml`) so it executes reliably when your laptop is off, or can be run locally on demand via `./run.sh`.
- **Target Dispatch**: Exactly ONE morning email digest delivered daily at 09:00 Europe/London time.

## 2. GitHub Actions Workflow Invariants
- **No `||` Fallbacks in Workflow Env**: Never write `${{ secrets.VAR || 'fallback' }}` in workflow files. In GitHub Actions expressions, `||` is a boolean operator that yields string `"true"`, crashing downstream `int()` and `float()` parsers in Python.
- **Defensive Python Parsing**: All environment variables representing numbers or booleans must be parsed via `_safe_int(os.getenv(...), default)` and `_safe_float(os.getenv(...), default)` in `config.py`.
- **Offset Cron Schedules & Multi-Tick Morning Retries**: Workflows are scheduled off peak minute `:00` across 15-minute retry intervals (`5 8`, `20 8`, `35 8`, `50 8` for BST; `5 9`, `20 9`, `35 9`, `50 9` for GMT). The deduplication gatekeeper (`data/last_email_sent.json`) guarantees exactly ONE dispatch per calendar day.
- **Resilient Gatekeeper & Deduplication**:
  - The gatekeeper allows execution if `LONDON_HOUR >= 9` while checking `data/last_email_sent.json` to guarantee exactly 1 dispatch per calendar day.
- **Single-Line Python in YAML Steps**: Python commands inside workflow `run: |` blocks avoid multiline strings with column-0 indentation.
- **Never `git add` Gitignored Files**: Never include files from `.gitignore` (e.g., `latest_digest.html`) in workflow `git add` commands.

## 3. Financial Research & Broker Ticker Normalization
- **Exchange Suffix Mapping**: When ingesting Trading 212 broker tickers, map European suffixes cleanly:
  - London: `_?[lL]_EQ` -> `.L`
  - Deutsche Boerse Xetra: `_?[dD]_EQ` -> `.DE`
  - Euronext Amsterdam: `_?(as|nl|a|AS|NL|A)_EQ` -> `.AS` (e.g. `ASMLa_EQ` -> `ASML.AS`)
  - Euronext Paris: `_?(fp|pa|FP|PA)_EQ` -> `.PA`
  - Swiss Exchange: `_?[sS]_EQ` -> `.SW`
- **Fallback Stripping**: Unrecognized `_?[a-zA-Z0-9]+_EQ` suffixes are stripped to prevent 404 lookup failures on financial data providers.
- **Currency Conversion**: Non-GBP assets (EUR, USD, GBp) pass through `to_gbp()` with live currency conversion rates.

## 4. Ground-Truth Broker Cash Accounting & Buy Invariants
- **Live Cash Balance is Authoritative**: Never treat `free_cash == 0.0` as an API failure or trigger for fallback values. When an investor is 100% invested, £0.00 uninvested cash is the accurate ground truth.
- **Strict Fallback Isolation**: `manual_cash` overrides are ONLY engaged when the broker API endpoint completely fails to return a response (`raw_cash is None` or missing `"free"` key). In all cases, default fallback cash is `0.0`.
- **Protected Cash Reserve Guarantee**: Never recommend BUY orders unless uninvested liquid cash exceeds the configured `MIN_CASH_RESERVE_GBP` PLUS the minimum deployment threshold. If cash is below the ring-fenced reserve or £0.00, the rebalancing engine outputs `ALL SET — SIT BACK & RELAX`.

## 5. Strategy v5 & Backtest-Code Alignment Invariants
- **2-Month Circuit-Breaker Confirmation**: Maintain `DEFAULT_REGIME_CONFIRM_MONTHS = 2` (configured via `REGIME_CONFIRM_MONTHS` in `config.py`). A single completed month-end close below the 10-month SMA MUST enter `REGIME_RISK_WATCH` (freeze new tech/semiconductor satellite buys, display watch warning, emit zero emergency sells). Only **2 consecutive completed month-ends below** trigger `REGIME_RISK_OFF`, which clears on the first completed month-end close back above the 10-month SMA.
- **Never Market-Time Core (`BUCKET_CORE`)**: During `REGIME_RISK_OFF`, only new `BUCKET_SATELLITE` inflows park in cash; `BUCKET_CORE` (`VWRP.L`) MUST continue deploying up to its target weight. Never allow `strategy_engine.py` and the survivorship-free backtest (`scripts/backtest.py` / `scripts/crash_study.py`) to diverge on regime or allocation rules.
- **Tech-First Circuit-Breaker Sell Priority**: During confirmed `REGIME_RISK_OFF` trims, tech and semiconductor satellites (`sleeve in ("tech", "semis")`) MUST strictly outrank non-tech compounders regardless of single-name cap weight or position size.

## 6. Action-State Cleanup & Runtime Hygiene
- **Clear Stale Intraday Action State**: Whenever strategy logic or sell signals change, inspect and clear any superseded orders in `data/latest_actions.json` so `watch.py` (`intraday_watch.yml`) stops emailing stale execution reminders.
- **Python 3.9 Compatibility & Full `unittest` Gate**: Maintain Python 3.9 syntax compatibility (avoid 3.10+ syntax and backslashes inside f-string `{...}` expressions). Run and pass the full `python3 -m unittest discover -s tests` suite before pushing.
