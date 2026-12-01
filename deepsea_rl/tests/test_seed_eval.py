from seed_eval import train_dqn


def test_train_dqn_runs():
    result = train_dqn(size=5, episodes=20, seed=0)
    assert result["size"] == 5
    assert -0.1 <= result["return"] <= 1.0


def test_same_seed_same_result():
    assert train_dqn(5, 50, seed=3)["return"] == train_dqn(5, 50, seed=3)["return"]
