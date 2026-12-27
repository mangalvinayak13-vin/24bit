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

# Round 2

**Slide 8. What was the simple model missing?** (chart `8_round_2_steps.png`)
- Same test, same days, stricter rule: an idea stays only if it cuts the error by 1% and helps in 3 of 4 years
- The biggest gains: Saturday and Sunday apart, the last hours of the day, and the options market
- Say: "Better information beat a bigger model."

**Slide 9. The new score** (chart `7_scores_round_2.png`)
- 2022-2025: 0.227, against 0.290 and 0.278 in round 1. Lower is better
- The 95% range of the lead excludes zero against both
- It also beats the options market's own forecast (0.325)

**Slide 10. What did not work**
- Prices every second, five other coins, history from 2017, boosted trees
- An example every hour: 24 times the examples, but they overlap, so little new to learn
- More data made the neural net worse, not better

**Slide 11. Am I fooling myself?**
- Random numbers passed my rule about 1 time in 70
- Choosing with earlier years only keeps about 80% of the gain. The rest was hindsight
- A separate review rebuilt the model from the rules, got the same score, and found one data mistake, now fixed

**Slide 12. An honest forecast** (chart `9_honest_chances.png`)
- It gives a range and a chance: "80% range 2.5% to 4.6%, chance of a WILD day 67%"
- The 80% range held on 79% of days. Sudden shocks are still missed

**Slide 13. The only test that cannot be cheated**
- Every forecast is saved before its day begins, in `docs/live_log.csv`
- 2026 was already used in round 1, so only new days count from now on

**Slide 14. Does it work on another coin?**
- Same recipe, no tuning, on Ethereum 2023-2025: 0.244, against 0.270 (round 1 HAR) and 0.294 (LSTM)
- The lead over HAR is outside luck. The lead over the LSTM is not certain: one crash day decides much of it

**Slide 15. A fairer chance for the neural net**
- Six standard cures for memorising: none helped enough
- Learning from 30 coins first, then Bitcoin: its best score, 0.247
- The straight line still wins with 0.227. An LSTM that corrects it adds nothing

**Slide 16. A new net that learns from 20 coins**
- It reads every hour of the last week, copies HAR first, and learns from 20 coins
- Tested once on 10 coins that were locked away: a tie (0.406 against 0.403). On Bitcoin it loses (0.237 against 0.227)
- It ended up almost the same as HAR. More data did not uncover much that the straight line misses

**Slide 17. What happens next**
- Every morning at 05:12 the laptop saves tomorrow's forecast by itself
- A challenger that also reads option prices runs next to it. In a first look it was a tie
- The rule for the winner was written before the first live day. The verdict comes after 180 days

**Slide 18. What I learned**
- A simple model with the right clues beat a neural net
- Most ideas fail, and writing them down is part of the result
- Test for leaks when a result looks too good
- Demo: `python scripts/live.py --score`
