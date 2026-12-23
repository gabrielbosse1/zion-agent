---
name: policies
version: 1
purpose: Added to the agent prompt while a learned policy is switched on.
---
## Learned policies

* Learned policies (wam_act / stop_wam / wam_status / wam_wait / wam_list_executions)
  move the robot by themselves. wam_status lists them with what each was trained for:
  pass that name as "policy" when one fits the step, and otherwise use your own tools.
  A policy is unreliable outside its training. A "finished" execution is never proof of
  success, always carries needs_verification=true, and must be followed by fresh
  observation and your own verification. You are never required to use them.
