# 24bit: slide outline

**Slide 1. 24bit: how much will Bitcoin move tomorrow?**
- It forecasts the size of the move, not the direction
- One forecast at the end of each UTC day
- Say: "Direction is close to a coin toss. Size has patterns we can learn."

**Slide 2. Volatility comes in spells** (chart `1_history.png`)
- 838,362 five-minute prices, January 2019 to December 2026
- 288 prices a day become one number: that day's volatility
- Biggest day: 33% on 13 March 2020

**Slide 3. A fair contest**
- Four simple rivals: last value, EWMA, GARCH, HAR. One challenger: a small neural net (LSTM)
- Every method got the same data and at most 10 settings
- Rules were written first, and 2026 was locked away until the end

**Slide 4. Choosing on 2022-2025** (chart `3_scores_2022_2025.png`)
- HAR was the best simple method
- The neural net scored 0.278, HAR with extra features 0.290 (lower is better)

**Slide 5. Too good to be true?** (chart `2_weekdays.png`)
- The neural net beat HAR by 12% using volatility alone, so we looked for a leak
- There was none. It had discovered that weekends are calmer
- Mixing up the days inside each week removed almost all of its lead

**Slide 6. The locked test: 2026** (chart `4_scores_2026.png`)
- Neural net 0.180, HAR with features 0.206, "tomorrow = today" 0.351
- All 5 seeds beat HAR
- The CALM/NORMAL/WILD label was right on 75% of days. Always saying CALM gets 47%
- It follows the level but misses sudden spikes (chart `5_forecast_2026.png`)

**Slide 7. Is it really better?** (chart `6_verdict.png`)
- Ahead in both periods, but both 95% ranges include zero
- So: probably better, not proven
- Most of the lead comes from Saturdays

**Slide 8. What I learned**
- A simple model with the right clue (weekends) gets most of the way
- Test for leaks when a result looks too good
- Next: give HAR separate Saturday and Sunday switches, and test on 2027 data
- Demo: run `python scripts/predict.py`
