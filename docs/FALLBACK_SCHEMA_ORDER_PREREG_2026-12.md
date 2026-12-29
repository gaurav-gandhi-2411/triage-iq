# Fallback model: why 10 of 24 answers failed, and one fix to test

2026-12-29, D98.3. Written before the fix was coded or tested. The fallback (`TRIAGE_RATE_LIMIT_FALLBACK=1`, which uses gpt-oss-20b) stays off in production
whatever the result; turning it on is GG's decision.

## What failed

Baseline so far: 14 of 24 usable answers (kubernetes 7 of 15, vscode 7 of 9). The last 6 vscode issues are recorded before the fix is tested. Groq
rejected all 10 failures with `400 json_validate_failed`.

| Failure | Count | Pattern |
|---|---:|---|
| Answer ends early | 8 | All 8 lack exactly `triage_summary` and `declared_attribution`, the last two fields of the schema. The JSON closes right after the `suggested_next_steps` list. 6 kubernetes, 2 vscode. |
| Output limit of 2,048 tokens reached | 2 | `k8s-137556`, `k8s-143039`. Only about 300 to 760 characters had been written, so hidden reasoning probably used the rest (BELIEVED; Groq returns no token count with this error). |

ADR-0054 and ADR-0055 describe the same early ending on gpt-oss-120b in September 2026.

**Strict structured output is already on.** The service sends `"strict": true`. Groq's documentation (read 2026-12-29) lists gpt-oss-20b as supported and
says strict mode guarantees an answer that matches the schema. These 8 failures show that it does not always do so.

## The fix to test

For the fallback model only, move `suggested_next_steps` to the end of the schema that is sent. The model tends to stop after that list, so stopping there
would leave a complete answer. The fields, their rules and the parsing stay the same, the request to gpt-oss-120b does not change, and there is no extra
call, token or delay.

Not chosen:

- **A repair retry.** The first call uses about 6,200 tokens and a full retry about 6,500 more. The model's limit is 8,000 a minute, so the retry would
  usually be refused inside the 15 s budget.
- **Low reasoning effort.** It could help with the 2 overruns, but it changes the model's behaviour and is a second change. It is the next candidate if
  overruns remain.

## Test

- The same 30 issues, prompt, seed, temperature, token limit and code path as the baseline. Only the field order differs. One attempt per issue; a rate
  limit or outage is not an answer and is tried again later.
- About 195,000 tokens of gpt-oss-20b's own daily quota, through the shared ledger, over two daily windows. Nothing is sent to gpt-oss-120b.

**Primary measure:** usable answers out of 30, before and after, with Wilson 95% intervals and an exact McNemar test on the pairs.

**The fix works if both hold:** at least 27 of 30 answers are usable after the change, and the McNemar p-value is below 0.05. Otherwise it is reported as not
proven. No second variant is tried on these 30 issues without a new pre-registration.

**Also reported, no threshold:** failures by type, including any new type; the same per repo; time spent on failed answers; judge score (local
qwen3:8b) of the new answers against the baseline answers, on issues where both are usable.

**Known limit.** The 30 issues are the ones the failure was diagnosed on, so the result may be somewhat optimistic for new issues.
