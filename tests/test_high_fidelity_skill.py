def test_high_fidelity_workflow_is_a_separate_on_demand_skill():
    from scilink.skills.loader import load_skill

    skill = load_skill("high_fidelity_prediction", domain="simulation_analysis")

    assert skill["meta"]["requires"] == ["low_fidelity_result"]
    planning = " ".join(skill["planning"].lower().split())
    assert "target need not occur in the training set" in planning
