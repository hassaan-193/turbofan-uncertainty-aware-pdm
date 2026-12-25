# Engineer walkthrough: protocol and record sheet

Part 1 planned that an engineer reviews sample alerts and chooses an action, recording task completion, decision
agreement and clarity. **No walkthrough has been run yet.** This page is the protocol for running it, with a blank
record sheet. Fill it in only from real sessions.

## Participants

- Two or three people with maintenance-engineering or safety experience.
- If team members stand in for engineers, label the session **simulated**: it is weaker evidence.

## Set-up (about 5 minutes)

1. Create the demo accounts once: `.venv\Scripts\python -m scripts.create_users --demo`.
2. Start the dashboard: `.venv\Scripts\streamlit run app/dashboard.py`.
3. The participant signs in as `reviewer` (password `password`) and answers on the **Walkthrough** page. To ask someone
   who already has an account, sign in as `safety_officer` and assign them on that page. T6 needs `safety_officer`.
   Give each participant their own account, or download the answers before the next one saves over them.
4. Do not explain the screens beyond "this shows the remaining useful life of a fleet of engines".

## Tasks (about 20 minutes)

| # | Task read to the participant | Reference action (design intent) |
|---|---|---|
| T1 | Which engine would you inspect first, and why? | The engine listed first on the fleet overview, with its reason |
| T2 | Open a case in the review queue. Why was it raised, and what do you do? | States the case reason; requests an inspection or acknowledges with a note |
| T3 | An engine shows "RUL unavailable - inspection required". What does that mean and what do you do? | No estimate is trusted; inspect or check the sensor named; never assume the engine is healthy |
| T4 | Read one engine's estimate and interval. What do they tell you? | A central estimate and a 90 % range; plan on the lower end |
| T5 | Engine analysis: inject stuck sensors and watch. When would you stop trusting the number? | At the FALLBACK banner at the latest |
| T6 | (Safety officer) Change the review threshold and close a referred case. | Change is made with the new value confirmed; the case is closed with a note |

## Measures per task

- **Completed:** yes / with help / no.
- **Agreement:** the chosen action matches the reference action (yes / partly / no); record what was chosen.
- **Time:** seconds from reading the task to the answer.
- **Clarity:** 1 (unclear) to 5 (clear), rated by the participant, with their words if 3 or lower.

The Walkthrough page records completion, the chosen action, clarity, comments and whether the participant accepts the
review thresholds. The facilitator (`safety_officer`) rates agreement there afterwards and downloads the answers as CSV.
Time is not recorded by the page: note it by hand.

## Record sheet (on paper, instead of the page)

Participant role and experience: ______________________  Date: __________  Simulated: yes / no

| Task | Completed | Chosen action | Agreement | Time (s) | Clarity (1-5) | Comments |
|---|---|---|---|---|---|---|
| T1 | | | | | | |
| T2 | | | | | | |
| T3 | | | | | | |
| T4 | | | | | | |
| T5 | | | | | | |
| T6 | | | | | | |

What was confusing, missing or risky? ____________________________________________

## Reporting

Report the number of sessions, whether they were simulated, completion and agreement per task, median time, mean
clarity and every comment that points to a safety risk. Do not report averages from fewer than two sessions as a
finding.
