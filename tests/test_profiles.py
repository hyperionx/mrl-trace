from mrl_trace import identification, multilayer, role_swap


def test_reduced_identification_uses_the_complete_driver():
    result = identification.fit_relaxations(
        runs=("545",), windows=(30.0, 226.0), robust=False)
    assert len(result["rows"]) == 6
    assert {row["convention"] for row in result["rows"]} == set(identification.CONVENTIONS)


def test_learning_drivers_accept_smoke_test_budgets():
    role = role_swap.run_role_swap(lanes=2, trials=2, stream="reduced")
    assert len(role["rows"]) == 40
    assert all("run" in row and "seed" not in row for row in role["rows"])

    deep = multilayer.run_multilayer(lanes=2, trials=2)
    assert len(deep["rows"]) == 6
    assert all("run" in row and "seed" not in row for row in deep["rows"])
