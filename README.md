# Finance and stock markets

Area 3 of 10 under [ai-agent-skills](https://github.com/hussainaty/ai-agent-skills), which installs every area together.

## Skills

- [`backtest-leakage-guard`](skills/backtest-leakage-guard): finds look-ahead and leakage in backtest code, train/test splits and feature dates
- [`forecast-check`](skills/forecast-check): tests whether saved forecasts really beat a simple guess, by more than luck

Every script is read-only and tested; `SKILL.md` says what was measured and what was not.

## Check

```
python tools/validate_skills.py skills
python tools/skill_pack.py verify
```
