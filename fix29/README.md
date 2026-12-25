# ClaimsIQ Fix 29

Extract at the project root. Run python fix29/run_fix29.py offline with the ClaimsIQ environment activated. Allow about 2 GB free for a separate copy. Use --rebuild after changing the source database. The original warehouse, app code and previous benchmarks stay unchanged. Only this launcher enables the new table in the prompt and guard.

The offline check compares four manually written stay queries and one raw claim query to the original reference SQL. Q119 counts distinct claims per period of recorded admission dates. A multi-segment claim may appear in more than one period. The stay table groups by beneficiary and claim ID, using earliest admission and latest discharge. It does not merge separate claims into episodes. Q126 uses returning admissions, distinct from a predictive label on the previous stay.

Optional online regression: set GEMINI_API_KEY in the environment and run python fix29/run_fix29.py --gemini. The default model is gemini-3.5-flash-lite unless GEMINI_MODEL is set. This calls Gemini on 30 previously inspected questions and can consume quota. A retry may use an additional call. Logs resume by question ID. Move the prior run folder before repeating with a new prompt or database. Compare against 23/30 overall and 5/10 hard. These questions are now development examples. Evaluate on fresh questions before claiming generalisation.
