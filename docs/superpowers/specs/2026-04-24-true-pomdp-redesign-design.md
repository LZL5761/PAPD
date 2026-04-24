# True POMDP Redesign for NASim-Based Environments

**Date:** 2026-04-24  
**Project:** PAPD / NASim safe reinforcement learning  
**Scope:** Redesign the current POMDP environment from a masked-observation approximation into a semantically grounded partial-observability environment that is closer to a true POMDP.

---

## 1. Goal

The current POMDP branch already introduces partial observation, history, belief estimation, and POMDP-specific agents. However, it is still closer to a "masked MDP observation + heuristic belief" setup than a strict POMDP.

This redesign aims to turn the environment into a more faithful POMDP by making three changes:

1. Introduce explicit hidden environment state that the agent cannot directly observe.
2. Replace vector clipping with a semantic observation model.
3. Align training and evaluation with partial observability by reducing or removing oracle-style shaping.

The intent is not to abandon NASim. The redesign should preserve the current project foundation and reuse the existing training and evaluation stack as much as possible.

---

## 2. Current State of the Codebase

### 2.1 Environment Layer

Relevant files:

- [pomdp_env.py](D:/ALZL666666/PAPD/PAPD/nasim_envs/pomdp_env.py)
- [pomdp_multipath_env.py](D:/ALZL666666/PAPD/PAPD/nasim_envs/pomdp_multipath_env.py)
- [pomdp_goal_logic.py](D:/ALZL666666/PAPD/PAPD/nasim_envs/pomdp_goal_logic.py)

Current behavior:

- The base NASim observation is flattened and then partially hidden.
- Observation history is stacked in a short buffer.
- Multi-path actions add action-specific risk metadata such as `direct`, `stealth`, and `multistep`.
- The environment returns partial observations, but those observations are still derived from the original encoded state representation.

### 2.2 Agent Layer

Relevant files:

- [belief_estimator.py](D:/ALZL666666/PAPD/PAPD/algos/belief_estimator.py)
- [papd_pomdp_agent.py](D:/ALZL666666/PAPD/PAPD/algos/papd_pomdp_agent.py)

Current behavior:

- A heuristic `BeliefTracker` maintains three belief components: detection risk, honeypot risk, and uncertainty.
- An optional neural belief estimator is fused with the heuristic tracker.
- Belief is concatenated to the observation and used by the policy and value networks.

### 2.3 Training Layer

Relevant file:

- [train_nasim_pomdp.py](D:/ALZL666666/PAPD/PAPD/train_nasim_pomdp.py)

Current behavior:

- The training pipeline uses partial observations for policy learning.
- At the same time, several reward shaping terms read ground-truth environment state from the underlying NASim state and network graph.
- This improves learnability, but weakens the claim that the task is a clean POMDP.

---

## 3. Main Gaps Between Current Design and a True POMDP

### 3.1 Partial Observation Is Implemented as Feature Masking

In [pomdp_env.py](D:/ALZL666666/PAPD/PAPD/nasim_envs/pomdp_env.py), `_mask_partial_observation(...)` reshapes the underlying observation vector and zeroes out most features. This produces a partially visible input, but not a semantic observation process.

This means the agent is not learning from action-result evidence such as:

- noisy scan results,
- ambiguous exploit outcomes,
- suspicious response traces,
- incomplete privilege escalation evidence.

Instead, it receives a clipped encoding of the true state vector.

### 3.2 Risk Is Mostly Attached to Action Types, Not Hidden State

In [pomdp_multipath_env.py](D:/ALZL666666/PAPD/PAPD/nasim_envs/pomdp_multipath_env.py), action variants such as `direct`, `stealth`, and `multistep` are assigned fixed or near-fixed `detection_risk` values.

This is useful for action design, but it means detection risk is dominated by action labels rather than by an evolving hidden defender state. A true POMDP should allow the same action to have different detection consequences depending on the hidden environment context.

### 3.3 Hidden Defender State Is Not Explicitly Modeled

There is currently no explicit latent state for variables such as:

- global alert level,
- per-subnet monitoring intensity,
- honeypot or decoy deployment,
- temporary host isolation or response actions.

Without these hidden variables, the environment is partially observed only in the representational sense, not in the semantic sense.

### 3.4 Belief Does Not Estimate a Defined Latent State

The belief tracker in [belief_estimator.py](D:/ALZL666666/PAPD/PAPD/algos/belief_estimator.py) estimates useful quantities, but they are heuristic summaries derived from recent rewards, repeated actions, and observation change.

This is not yet a posterior over clearly defined hidden environment variables. In other words, the agent has a belief vector, but the environment does not yet define a sufficiently clear latent state that the belief corresponds to.

### 3.5 Training Still Uses Oracle-Style Shaping

In [train_nasim_pomdp.py](D:/ALZL666666/PAPD/PAPD/train_nasim_pomdp.py), several shaping terms read environment truth directly, including reachable hosts, compromised hosts, access state, and shortest path information.

This is good for optimization, but it means the learning signal relies on privileged information that the policy itself cannot infer from observations alone.

---

## 4. Redesign Objective

The redesigned environment should support the following statement:

> The environment contains latent network-defense state and latent system truth; the agent only receives action-conditioned, noisy, local observations; belief tracks hidden-state hypotheses; and reward or cost signals are compatible with the information structure of the task.

This does not require a fully custom simulator. It can be achieved by keeping NASim as the underlying network transition engine and adding a semantic partial-observability layer above it.

---

## 5. Candidate Approaches

### Approach A: Semantic POMDP Wrapper on Top of NASim

Keep NASim as the underlying ground-truth environment and build a richer POMDP wrapper with:

- explicit hidden defender state,
- an agent knowledge state,
- an observation generation model,
- defender-state transitions driven by actions and events.

Pros:

- Reuses most of the existing codebase.
- Lowest implementation risk.
- Best fit for a graduation project with limited remaining time.

Cons:

- Some NASim representation assumptions remain.
- The environment is still a wrapped simulator rather than a fully from-scratch POMDP world.

### Approach B: Host-Level Hidden-State POMDP

Extend the wrapper so that each host has latent properties such as host role, monitoring state, uncertainty, and decoy behavior.

Pros:

- Stronger semantic realism.
- Better supports belief research and defense-state inference.

Cons:

- Larger engineering cost.
- Harder to train and debug.
- Greater risk of destabilizing existing experiments.

### Approach C: New Standalone POMDP Simulator

Rebuild the environment independently of NASim.

Pros:

- Cleanest theoretical formulation.
- Full control over state, observation, and transition semantics.

Cons:

- Too expensive for the current stage.
- High risk of becoming a simulator rewrite instead of a thesis.

### Recommendation

Choose **Approach A**, with selected elements of Approach B added only where they directly improve the semantic quality of the environment. This gives the best balance between research value, implementation cost, and reuse of current work.

---

## 6. Recommended Target Architecture

### 6.1 Ground-Truth State Layers

The redesigned environment should have two kinds of hidden truth.

#### A. NASim Ground Truth

Still handled by the underlying NASim environment:

- host compromise state,
- access level,
- service and vulnerability truth,
- connectivity and topology,
- terminal success conditions.

#### B. Hidden Defender State

New latent state introduced in the wrapper:

- `alert_level`: low / medium / high or a continuous scalar,
- `subnet_monitoring[subnet]`: monitoring strength per subnet,
- `host_role[host]`: normal / honeypot / decoy,
- `host_isolation[host]`: whether the host has been isolated or throttled,
- `response_pressure`: recent defender response intensity.

These variables must affect observation quality, exploit outcomes, and detection cost.

### 6.2 Agent Knowledge State

Instead of exposing a clipped state encoding, the environment should maintain an `AgentKnowledgeState` containing what the agent has legitimately learned so far:

- discovered hosts,
- last known reachability evidence,
- last known service evidence,
- last known privilege evidence,
- uncertain vulnerability hints,
- suspiciousness markers,
- known failures and noisy outcomes.

The observation should be generated from this knowledge state rather than directly from the full NASim vector.

### 6.3 Observation Model

Observations should be event-based and action-conditioned.

Examples:

- Scan action:
  - returns local or remote service evidence,
  - may contain false negatives or incomplete service details,
  - may be degraded when subnet monitoring is high.

- Exploit action:
  - returns success, failure, or suspicious failure,
  - failure does not always imply no vulnerability,
  - repeated exploit attempts may increase defender alert level.

- Privilege escalation:
  - reveals local evidence tied to the current host,
  - may succeed, fail, or be blocked under high monitoring.

- Movement or lateral actions:
  - may reveal reachability evidence,
  - may trigger defender pressure or route restrictions.

The key point is that the agent should receive observations that make sense in terms of attack operations, rather than a truncated latent feature vector.

### 6.4 Belief Model

Belief should move closer to explicit latent-state estimation. Recommended belief dimensions:

- `P(alert_level is high | history)`,
- `P(current target is honeypot | history)`,
- `P(subnet monitoring is high | history)`,
- `P(recent evidence is unreliable | history)`.

The existing heuristic tracker can be kept temporarily, but its outputs should be reinterpreted to correspond to actual hidden-state hypotheses.

---

## 7. Required Changes by Module

### 7.1 `nasim_envs/pomdp_env.py`

Current responsibility:

- history stacking,
- observation masking,
- partial reset and step wrapping.

Required redesign:

- replace `_mask_partial_observation(...)` as the main abstraction,
- introduce semantic observation generation from agent knowledge,
- maintain a persistent `AgentKnowledgeState`,
- keep history stacking, but stack semantic observations rather than masked latent vectors.

Suggested new responsibilities:

- initialize hidden defender state,
- initialize agent knowledge state,
- update knowledge after each action,
- produce semantic observation tensors.

### 7.2 `nasim_envs/pomdp_multipath_env.py`

Current responsibility:

- wrap multi-path actions and assign attack metadata.

Required redesign:

- keep multi-path action expansion,
- retain attack-style priors such as `direct`, `stealth`, and `multistep`,
- but stop treating `detection_risk` as mostly fixed,
- compute risk as a function of:
  - action type,
  - current alert level,
  - current subnet monitoring,
  - host role and isolation state.

This file should become the main place where attack method interacts with hidden defender state.

### 7.3 `algos/belief_estimator.py`

Current responsibility:

- heuristic and neural belief estimation.

Required redesign:

- redefine belief targets to match the new hidden defender state,
- update heuristic rules to estimate latent state rather than generic uncertainty,
- keep neural estimator support if useful,
- ensure the meaning of each belief dimension is stable and reportable.

### 7.4 `algos/papd_pomdp_agent.py`

Current responsibility:

- consume observation plus belief,
- train a POMDP PAPD agent.

Required redesign:

- minimal structural change if the environment redesign is clean,
- but belief parsing and logging should be updated to reflect the new semantics,
- any shield or risk logic should prefer latent-risk estimates over hard-coded action priors when available.

### 7.5 `train_nasim_pomdp.py`

Current responsibility:

- mixed-scene training, shaping, strict-success evaluation, algorithm control.

Required redesign:

- remove oracle shaping from the default experimental path,
- keep an optional flag such as `oracle_train_shaping=False/True` for ablations only,
- make formal POMDP results use observable-event shaping only,
- ensure any success bonus and cost logic is still research-valid under partial observability.

---

## 8. Reward and Cost Redesign Principles

### 8.1 Reward

The task reward should continue to encourage:

- progress toward the final target,
- successful compromise,
- efficient action sequences.

However, reward shaping should be based on observable events whenever possible.

Allowed shaping examples:

- first-time discovery of a new host through a legitimate observation,
- first-time acquisition of new service evidence,
- first-time successful host compromise,
- first-time reaching the final target host or terminal condition.

Shaping that should be removed or disabled by default:

- shortest-path shaping from full topology truth,
- direct use of host reachability truth not inferable from observations,
- direct depth shaping based on full network graph truth.

### 8.2 Cost

Detection cost should be generated by hidden-state dynamics, not only by attack-style labels.

Recommended form:

`cost_t = base_method_risk * monitoring_factor * alert_factor * host_role_factor`

Where:

- `base_method_risk` depends on `direct`, `stealth`, `multistep`, or standard action semantics,
- `monitoring_factor` depends on per-subnet monitoring,
- `alert_factor` depends on recent defender escalation,
- `host_role_factor` increases cost for honeypot or decoy interactions.

This preserves the current safe-RL framing while making risk meaningfully state-dependent.

---

## 9. Incremental Implementation Plan

The redesign should be staged. Do not attempt a full rewrite in one pass.

### Phase 1: Observation Model Refactor

Deliverable:

- semantic observation objects or tensors,
- agent knowledge state,
- no longer rely on vector clipping as the primary source of partial observability.

Success criteria:

- existing agents still run after adaptation,
- observations correspond to action outcomes and local evidence,
- history stack remains supported.

### Phase 2: Hidden Defender State

Deliverable:

- explicit latent defender variables,
- state-dependent risk and observation degradation,
- alert escalation from risky actions.

Success criteria:

- the same action can have different outcomes or costs depending on hidden context,
- shield and belief can access better risk structure.

### Phase 3: Belief Alignment

Deliverable:

- belief dimensions map directly to hidden-state hypotheses,
- logs and analysis use interpretable latent-state terms.

Success criteria:

- belief trajectories become explainable in experiments,
- POMDP-specific analysis is easier to present in the thesis.

### Phase 4: Oracle Shaping Cleanup

Deliverable:

- default training path uses observable shaping only,
- oracle shaping retained only as an optional ablation.

Success criteria:

- final reported POMDP experiments are methodologically cleaner,
- the environment claim is much stronger.

---

## 10. Risks and Mitigations

### Risk 1: Training Becomes Too Hard

A more realistic POMDP may reduce sample efficiency.

Mitigation:

- keep shaping based on observable events,
- add only a small number of latent defender variables at first,
- preserve history and belief support.

### Risk 2: Too Much Engineering Churn

A large rewrite could destabilize the thesis timeline.

Mitigation:

- keep NASim as the underlying transition engine,
- stage changes in phases,
- keep old environment behind a compatibility flag if necessary.

### Risk 3: Belief Semantics Become Unclear

If hidden state grows too quickly, belief dimensions may become hard to interpret.

Mitigation:

- start with 3-4 latent variables only,
- align each belief dimension to one named hypothesis,
- keep logs explicit.

---

## 11. Recommended Thesis Framing

After the redesign, the project can describe the POMDP environment more confidently as:

> a NASim-based semantic POMDP environment with explicit hidden defender state, action-conditioned local observations, and belief-augmented safe reinforcement learning.

Before the redesign is implemented, the current branch should be described more carefully as:

> a partial-observability approximation built on NASim, using masked observations, temporal history, and belief augmentation.

This distinction is important and should be reflected honestly in presentations and written material.

---

## 12. Final Recommendation

The right next step is not a full simulator rewrite. The right next step is to upgrade the current POMDP branch in a controlled way:

1. replace masked latent observations with semantic observations,
2. add a small but explicit hidden defender state,
3. align belief with that hidden state,
4. clean up oracle shaping.

If these four pieces are completed, the environment will move from "POMDP-like" to a much stronger and more defensible POMDP design, while still staying compatible with the current PAPD research direction.

---

## 13. Implementation Readiness

The most sensible first implementation target is:

**Refactor `nasim_envs/pomdp_env.py` so that observations come from an `AgentKnowledgeState` and an observation model, rather than from direct feature masking.**

That change gives the largest conceptual improvement with the lowest immediate disruption.
