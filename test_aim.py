
from voyager.adaptive_intervention import AdaptiveIntervention


aim = AdaptiveIntervention(
    tau=0.3,
    lambda_max=0.8,
    stable_window=3,
    ckpt_dir="ckpt_aim_unit_test",
)


# ------------------------------------------------------------
# 1. 正常稳定状态
# ------------------------------------------------------------

stable_policy = {
    "temperature": 0.4,
    "top_p": 0.95,
    "planning_depth": 3,
}

print("\n========== STABLE PHASE ==========")

for i in range(3):

    result = aim.intervene(
        metrics={
            "S_t": 0.9,
        },
        current_policy=stable_policy,
    )

    print(
        f"stable-{i+1}: "
        f"I_t={result['I_t']}, "
        f"lambda={result['lambda']}, "
        f"policy={result['policy_after']}"
    )


# ------------------------------------------------------------
# 2. 不稳定状态
# ------------------------------------------------------------

print("\n========== UNSTABLE PHASE ==========")

unstable_policy = {
    "temperature": 0.4,
    "top_p": 0.95,
    "planning_depth": 3,
}

result = aim.intervene(
    metrics={
        "S_t": 0.10,
    },
    current_policy=unstable_policy,
)

print(
    f"I_t={result['I_t']}"
)

print(
    f"lambda={result['lambda']}"
)

print(
    f"policy_before={result['policy_before']}"
)

print(
    f"safe_policy={result['safe_policy']}"
)

print(
    f"policy_after={result['policy_after']}"
)


# ------------------------------------------------------------
# 3. Assertions
# ------------------------------------------------------------

assert result["intervention_active"] is True

assert result["I_t"] == 1

assert result["lambda"] > 0

assert result["policy_after"] != result["policy_before"]

assert aim.intervention_count == 1


print("\n========== AIM TEST PASSED ==========")

print(
    "Intervention count:",
    aim.intervention_count,
)

print(
    "Summary:",
    aim.get_summary(),
)
