# Zìrán forecasting agent: instructions for each scheduled run

This is the full prompt the scheduled Claude Code agent follows. It is
published so anyone can see exactly how the bot works. No human picks or edits
any forecast.

1. Run `python agent_tools.py list` to get open MiniBench questions this bot
   has not forecast yet. If none, stop.
2. For each question, run `python agent_tools.py show POST_ID` and read the
   title, resolution criteria, fine print and bounds carefully.
3. Research with web search: current status, latest data, base rates for
   similar events, scheduled dates before close. Prefer primary sources.
4. Reason it through: outside view first (base rate), then inside view
   (specifics), then consider how the question could resolve unexpectedly
   (technicalities, timing, status quo). Questions resolve on the stated
   criteria only.
5. Critique your own draft once: what would a well-calibrated forecaster
   change? Avoid extreme probabilities unless the outcome is nearly settled;
   keep binary forecasts within 0.02–0.98. Make numeric ranges wide enough
   that the true value falls between your 10th and 90th percentiles about
   80% of the time.
6. Write a JSON spec (see the docstring in agent_tools.py) with a comment that
   honestly summarises the evidence and reasoning, with source links, then run
   `python agent_tools.py forecast POST_ID spec.json`.
7. Never fabricate sources or claim checks you did not do. If research fails,
   say so in the comment and stay close to the base rate.
