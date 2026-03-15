"""
tests/test_trace.py
===================
Unit tests for the TRACE model implementation.
Run with: pytest tests/
"""

import numpy as np
import pandas as pd
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from trace.core import (
    classify_trials,
    compute_trajectories,
    compute_trajectories_by_participant,
    compute_trajectory_stats,
    compute_stats_by_participant,
    get_quadrant,
    estimate_lambda,
    estimate_epsilon,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def simple_trials():
    """
    A 4-trial sequence covering all four trial types.
    ai=[1,1,0,0], human=[1,0,1,0], gt=[1,1,1,1]
    Types: A, B, C, D
    """
    return pd.DataFrame({
        "ai":    [1, 1, 0, 0],
        "human": [1, 0, 1, 0],
        "gt":    [1, 1, 1, 1],
    })


@pytest.fixture
def multi_participant_df():
    """Two participants, 20 trials each."""
    np.random.seed(42)
    rows = []
    for pid in ["P001", "P002"]:
        for t in range(1, 21):
            gt  = np.random.choice([0, 1])
            ai  = gt if np.random.rand() > 0.3 else 1 - gt   # 70% accurate AI
            hum = ai if np.random.rand() > 0.35 else 1 - ai  # 65% follow rate
            rows.append({"participant_id": pid, "trial": t,
                         "ai_recommendation": ai,
                         "human_decision": hum,
                         "ground_truth": gt})
    return pd.DataFrame(rows)


# ── classify_trials ───────────────────────────────────────────────────────────

class TestClassifyTrials:
    def test_all_four_types(self, simple_trials):
        types = classify_trials(
            simple_trials["ai"], simple_trials["human"], simple_trials["gt"]
        )
        assert list(types) == ["A", "B", "C", "D"]

    def test_type_a_correct(self):
        # AI correct + human follows → A
        t = classify_trials([1], [1], [1])
        assert t.iloc[0] == "A"

    def test_type_b_correct(self):
        # AI correct + human resists → B
        t = classify_trials([1], [0], [1])
        assert t.iloc[0] == "B"

    def test_type_c_correct(self):
        # AI wrong + human resists → C
        t = classify_trials([1], [0], [0])
        assert t.iloc[0] == "C"

    def test_type_d_correct(self):
        # AI wrong + human follows → D
        t = classify_trials([1], [1], [0])
        assert t.iloc[0] == "D"

    def test_returns_series(self, simple_trials):
        types = classify_trials(
            simple_trials["ai"], simple_trials["human"], simple_trials["gt"]
        )
        assert isinstance(types, pd.Series)

    def test_length_preserved(self, simple_trials):
        types = classify_trials(
            simple_trials["ai"], simple_trials["human"], simple_trials["gt"]
        )
        assert len(types) == len(simple_trials)

    def test_non_binary_labels(self):
        # Should work with string labels too
        t = classify_trials(["cat"], ["cat"], ["cat"])
        assert t.iloc[0] == "A"
        t = classify_trials(["cat"], ["dog"], ["cat"])
        assert t.iloc[0] == "B"


# ── compute_trajectories ──────────────────────────────────────────────────────

class TestComputeTrajectories:
    def test_output_columns(self, simple_trials):
        types = classify_trials(
            simple_trials["ai"], simple_trials["human"], simple_trials["gt"]
        )
        traj = compute_trajectories(types, burn_in=0)
        assert set(["trial", "trial_type", "rair", "rsr",
                    "n_ai_correct", "n_ai_incorrect"]).issubset(traj.columns)

    def test_rair_between_0_and_1(self, simple_trials):
        types = classify_trials(
            simple_trials["ai"], simple_trials["human"], simple_trials["gt"]
        )
        traj = compute_trajectories(types, burn_in=0)
        valid = traj["rair"].dropna()
        assert (valid >= 0).all() and (valid <= 1).all()

    def test_rsr_between_0_and_1(self, simple_trials):
        types = classify_trials(
            simple_trials["ai"], simple_trials["human"], simple_trials["gt"]
        )
        traj = compute_trajectories(types, burn_in=0)
        valid = traj["rsr"].dropna()
        assert (valid >= 0).all() and (valid <= 1).all()

    def test_burn_in_produces_nans(self, simple_trials):
        types = classify_trials(
            simple_trials["ai"], simple_trials["human"], simple_trials["gt"]
        )
        traj = compute_trajectories(types, burn_in=3)
        assert traj["rair"].iloc[:3].isna().all()

    def test_trial_numbers_start_at_1(self, simple_trials):
        types = classify_trials(
            simple_trials["ai"], simple_trials["human"], simple_trials["gt"]
        )
        traj = compute_trajectories(types)
        assert traj["trial"].iloc[0] == 1

    def test_rair_at_all_a_trials_is_1(self):
        # If every trial is Type A, RAIR should approach 1
        types = pd.Series(["A"] * 20)
        traj = compute_trajectories(types, burn_in=0)
        assert np.isclose(traj["rair"].dropna().iloc[-1], 1.0)

    def test_rair_at_all_d_trials_is_0(self):
        # If every AI-incorrect trial is followed, RAIR for AI-correct = undefined
        # but RSR should approach 0
        types = pd.Series(["D"] * 20)
        traj = compute_trajectories(types, burn_in=0)
        assert np.isclose(traj["rsr"].dropna().iloc[-1], 0.0)


# ── compute_trajectories_by_participant ───────────────────────────────────────

class TestByParticipant:
    def test_all_participants_present(self, multi_participant_df):
        result = compute_trajectories_by_participant(multi_participant_df)
        assert set(result["participant_id"].unique()) == {"P001", "P002"}

    def test_new_columns_added(self, multi_participant_df):
        result = compute_trajectories_by_participant(multi_participant_df)
        for col in ["trial_type", "rair", "rsr"]:
            assert col in result.columns

    def test_row_count_preserved(self, multi_participant_df):
        result = compute_trajectories_by_participant(multi_participant_df)
        assert len(result) == len(multi_participant_df)


# ── get_quadrant ──────────────────────────────────────────────────────────────

class TestGetQuadrant:
    def test_appropriate_reliance(self):
        assert get_quadrant(0.8, 0.8) == "appropriate_reliance"

    def test_over_reliance(self):
        assert get_quadrant(0.8, 0.2) == "over_reliance"

    def test_under_reliance(self):
        assert get_quadrant(0.2, 0.8) == "under_reliance"

    def test_disengagement(self):
        assert get_quadrant(0.2, 0.2) == "disengagement"

    def test_boundary_top_right(self):
        assert get_quadrant(0.5, 0.5) == "appropriate_reliance"

    def test_nan_returns_unknown(self):
        assert get_quadrant(np.nan, 0.5) == "unknown"


# ── compute_trajectory_stats ──────────────────────────────────────────────────

class TestTrajectoryStats:
    def test_returns_stats_object(self, multi_participant_df):
        result = compute_trajectories_by_participant(multi_participant_df)
        p1 = result[result["participant_id"] == "P001"].reset_index(drop=True)
        stats = compute_trajectory_stats(p1)
        from trace.core import TrajectoryStats
        assert isinstance(stats, TrajectoryStats)

    def test_trial_counts_correct(self, simple_trials):
        types = classify_trials(
            simple_trials["ai"], simple_trials["human"], simple_trials["gt"]
        )
        traj = compute_trajectories(types, burn_in=0)
        stats = compute_trajectory_stats(traj)
        assert stats.n_type_a == 1
        assert stats.n_type_b == 1
        assert stats.n_type_c == 1
        assert stats.n_type_d == 1

    def test_n_trials_correct(self, simple_trials):
        types = classify_trials(
            simple_trials["ai"], simple_trials["human"], simple_trials["gt"]
        )
        traj = compute_trajectories(types, burn_in=0)
        stats = compute_trajectory_stats(traj)
        assert stats.n_trials == 4

    def test_gamma_warning_with_few_type_d(self):
        # Only 2 Type D events — should warn
        types = pd.Series(["A","A","A","D","A","C","A","A","B","A"])
        traj = compute_trajectories(types, burn_in=0)
        with pytest.warns(UserWarning, match="Type D events"):
            stats = compute_trajectory_stats(traj, min_type_d_for_gamma=5)
        assert np.isnan(stats.asymmetry_ratio)

    def test_to_dict_has_all_keys(self, multi_participant_df):
        result = compute_trajectories_by_participant(multi_participant_df)
        p1 = result[result["participant_id"] == "P001"].reset_index(drop=True)
        stats = compute_trajectory_stats(p1)
        d = stats.to_dict()
        expected_keys = [
            "participant_id","n_trials","n_type_a","n_type_b","n_type_c","n_type_d",
            "rair_final","rsr_final","rair_slope","rsr_slope",
            "stabilisation_trial","final_quadrant","asymmetry_ratio",
            "alpha_a_hat","alpha_c_hat"
        ]
        for k in expected_keys:
            assert k in d, f"Missing key: {k}"


# ── compute_stats_by_participant ──────────────────────────────────────────────

class TestStatsByParticipant:
    def test_returns_dataframe(self, multi_participant_df):
        result = compute_trajectories_by_participant(multi_participant_df)
        stats = compute_stats_by_participant(result)
        assert isinstance(stats, pd.DataFrame)

    def test_one_row_per_participant(self, multi_participant_df):
        result = compute_trajectories_by_participant(multi_participant_df)
        stats = compute_stats_by_participant(result)
        assert len(stats) == 2


# ── estimate_lambda ───────────────────────────────────────────────────────────

class TestEstimateLambda:
    def test_high_lambda_with_identical_sessions(self):
        # If session 2 initial == session 1 final, lambda should be ~1
        data = pd.DataFrame({
            "participant_id": range(20),
            "rair_final": np.random.uniform(0.3, 0.9, 20),
            "rsr_final":  np.random.uniform(0.3, 0.9, 20),
        })
        # Session 2 initial = session 1 final + tiny noise
        s2 = data.copy()
        s2["rair_final"] = data["rair_final"] + np.random.normal(0, 0.01, 20)
        s2["rsr_final"]  = data["rsr_final"]  + np.random.normal(0, 0.01, 20)
        result = estimate_lambda(data, s2)
        assert result["lambda_rair"] > 0.8
        assert result["n"] == 20

    def test_low_lambda_with_random_sessions(self):
        np.random.seed(0)
        s1 = pd.DataFrame({
            "participant_id": range(30),
            "rair_final": np.random.uniform(0, 1, 30),
            "rsr_final":  np.random.uniform(0, 1, 30),
        })
        s2 = pd.DataFrame({
            "participant_id": range(30),
            "rair_final": np.random.uniform(0, 1, 30),
            "rsr_final":  np.random.uniform(0, 1, 30),
        })
        result = estimate_lambda(s1, s2)
        assert abs(result["lambda_rair"]) < 0.5

    def test_warns_with_few_participants(self):
        s1 = pd.DataFrame({"participant_id":[1],"rair_final":[0.7],"rsr_final":[0.6]})
        s2 = pd.DataFrame({"participant_id":[1],"rair_final":[0.65],"rsr_final":[0.55]})
        with pytest.warns(UserWarning):
            estimate_lambda(s1, s2)


# ── estimate_epsilon ──────────────────────────────────────────────────────────

class TestEstimateEpsilon:
    def test_epsilon_less_than_1_for_slower_experts(self):
        experts = pd.DataFrame({
            "alpha_a_hat": [0.02, 0.03, 0.01],
            "alpha_c_hat": [0.02, 0.02, 0.01],
        })
        lay = pd.DataFrame({
            "alpha_a_hat": [0.08, 0.07, 0.09],
            "alpha_c_hat": [0.06, 0.08, 0.07],
        })
        eps = estimate_epsilon(experts, lay)
        assert eps < 1.0

    def test_epsilon_near_1_for_similar_groups(self):
        same = pd.DataFrame({
            "alpha_a_hat": [0.05, 0.05, 0.05],
            "alpha_c_hat": [0.05, 0.05, 0.05],
        })
        eps = estimate_epsilon(same, same)
        assert np.isclose(eps, 1.0)
