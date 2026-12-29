"""Guards on the K-fold brand-grouped BQML evaluation harness."""
import re

import pytest

from app.core.model_features import normalized_brand_key_sql
from app.services.bqml_training import build_training_select
from scripts.evaluate_model import (
    DEFAULT_HOLDOUT_MODULUS,
    MODEL_PREFIX,
    build_all_statements,
    build_boosted_tree_model_sql,
    build_drop_model_sql,
    build_fold_predictions_sql,
    build_linear_reg_model_sql,
    build_match_score_model_sql,
    compute_ranking_metrics,
    fold_model_names,
    split_predicate,
    summarize_oof_predictions,
)

PROJECT, DATASET, TABLE = 'p', 'd', 't'
SOURCE = f'{PROJECT}.{DATASET}.{TABLE}'


def test_train_and_holdout_predicates_are_complements():
    train = split_predicate(5, 0, holdout=False)
    holdout = split_predicate(5, 0, holdout=True)
    assert train.count('!=') == 1 and holdout.count('!=') == 0
    assert train.replace('!=', '=') == holdout


def test_split_is_deterministic_and_grouped_by_brand():
    pred = split_predicate(7, 3, holdout=True)
    assert 'FARM_FINGERPRINT' in pred
    assert 'RAND' not in pred
    assert f"ABS(MOD(FARM_FINGERPRINT({normalized_brand_key_sql('m')}), 7)) = 3" in pred
    assert 'm.fhrsid' not in pred


def test_eval_models_cannot_overwrite_production_and_skip_vertex():
    stmts = build_all_statements(PROJECT, DATASET, TABLE, DEFAULT_HOLDOUT_MODULUS)
    for name, sql, _ in stmts:
        assert 'restaurant_preference_model' not in sql, name
        assert 'model_registry' not in sql, name
    assert MODEL_PREFIX != 'restaurant_preference_model'


def test_drop_model_guard_refuses_production_names():
    assert 'DROP MODEL IF EXISTS' in build_drop_model_sql(PROJECT, DATASET, 'eval_holdout_f0_linear_reg')
    with pytest.raises(ValueError, match='Refusing to drop'):
        build_drop_model_sql(PROJECT, DATASET, 'restaurant_preference_model')
    with pytest.raises(ValueError, match='Refusing to drop'):
        build_drop_model_sql(PROJECT, DATASET, 'other_model')


def test_five_fold_statements_order_and_cleanup():
    stmts = build_all_statements(PROJECT, DATASET, TABLE, 5)
    names = [n for n, _, _ in stmts]
    assert names[0] == 'split_sizes'
    for b in range(5):
        t_idx = names.index(f'f{b}_train_boosted_tree')
        l_idx = names.index(f'f{b}_train_linear_reg')
        m_idx = names.index(f'f{b}_train_match_score')
        p_idx = names.index(f'f{b}_predictions')
        assert max(t_idx, l_idx, m_idx) < p_idx
        for kind in ('tree', 'linear', 'match'):
            drop_name = f"drop_{fold_model_names(b)[kind]}"
            assert p_idx < names.index(drop_name)
    assert 'f0_linear_weights' in names
    assert 'f0_feature_importance' in names
    # No CREATE statements outside train_*
    for name, sql, writes in stmts:
        if not writes:
            assert not re.search(r'\bCREATE\b', sql.upper()), name


def test_training_sql_matches_production_training_select():
    tr_pred = split_predicate(5, 2, holdout=False)
    tree_sql = build_boosted_tree_model_sql(PROJECT, DATASET, SOURCE, 'eval_holdout_f2_boosted_tree', tr_pred)
    lin_sql = build_linear_reg_model_sql(PROJECT, DATASET, SOURCE, 'eval_holdout_f2_linear_reg', tr_pred)
    assert build_training_select(PROJECT, DATASET, SOURCE, extra_predicate=tr_pred, model_family='boosted_tree').strip() in tree_sql
    assert build_training_select(PROJECT, DATASET, SOURCE, extra_predicate=tr_pred, model_family='linear_reg').strip() in lin_sql
    assert ') != 2' in tree_sql and ') = 2' not in tree_sql
    assert ') != 2' in lin_sql and ') = 2' not in lin_sql


def test_five_fold_predicates_never_leak_holdout_into_train():
    stmts = {n: s for n, s, _ in build_all_statements(PROJECT, DATASET, TABLE, 5)}
    for b in range(5):
        for kind in ('boosted_tree', 'linear_reg', 'match_score'):
            sql = stmts[f'f{b}_train_{kind}']
            assert f'!= {b}' in sql
            assert f') = {b}' not in sql
        pred_sql = stmts[f'f{b}_predictions']
        assert f') = {b}' in pred_sql
        assert f'!= {b}' in pred_sql  # train_mean only


def test_compute_ranking_metrics_guards_non_finite_and_handles_ties_unbiased():
    with pytest.raises(ValueError, match='Non-finite'):
        compute_ranking_metrics([5.0, float('nan')], [4.0, 3.0], k=2)
    with pytest.raises(ValueError, match='Non-finite'):
        compute_ranking_metrics([5.0, 4.0], [float('inf'), 3.0], k=2)
    with pytest.raises(ValueError, match='empty'):
        compute_ranking_metrics([], [], k=2)
    # Tied predictions yield exact expected hit rate regardless of input row order
    m_a = compute_ranking_metrics([6, 2, 5, 2], [4.0, 4.0, 4.0, 4.0], k=2)
    m_b = compute_ranking_metrics([2, 2, 6, 5], [4.0, 4.0, 4.0, 4.0], k=2)
    assert m_a == m_b
    assert m_a['hit2'] == pytest.approx(1.0)
    assert m_a['spearman'] == 0.0


def test_fold_predictions_scores_dedup_visited_stage2_on_holdout_split():
    sql = build_fold_predictions_sql(
        PROJECT, DATASET, SOURCE,
        'eval_holdout_f0_boosted_tree', 'eval_holdout_f0_linear_reg', 'eval_holdout_f0_match_score',
        split_predicate(5, 0, False), split_predicate(5, 0, True),
    )
    assert 'WHERE _brand_rn = 1' in sql
    assert "m.rating_source = 'visited'" in sql
    assert '0.5 * t.tree_pred + 0.5 * l.lin_pred' in sql
    assert 'QUALIFY' not in sql.upper()


def test_match_score_model_uses_only_match_score_on_dedup_visited_stage2():
    sql = build_match_score_model_sql(PROJECT, DATASET, SOURCE, 'eval_holdout_f0_match_score', '')
    assert 'COALESCE(dedup.match_score, 0.0) AS match_score' in sql
    assert "m.rating_source = 'visited'" in sql
    assert 'WHERE dedup._brand_rn = 1' in sql


def test_compute_ranking_metrics_uses_average_rank_spearman_and_top_k_stats():
    y_true = [6, 5, 5, 4, 4, 3, 3, 3, 2, 2]
    y_pred_perfect = [6.0, 5.1, 5.0, 4.1, 4.0, 3.2, 3.1, 3.0, 2.1, 2.0]
    m_perf = compute_ranking_metrics(y_true, y_pred_perfect, k=5)
    assert m_perf['ndcg5_exp'] == 1.0
    assert m_perf['ndcg5_top'] == 1.0
    assert m_perf['hit5'] == 3
    assert m_perf['top5_bad'] == 0
    # Strict floats vs tied integer labels give average-rank Spearman < 1.0 (0.9786),
    # while identical tie structure yields exactly 1.0.
    assert m_perf['spearman'] == pytest.approx(0.9786, abs=1e-3)
    m_tied = compute_ranking_metrics(y_true, y_true, k=5)
    assert m_tied['spearman'] == pytest.approx(1.0)
    # Constant predictions yield 0.0 Spearman (never NaN)
    m_const = compute_ranking_metrics(y_true, [3.5] * len(y_true), k=5)
    assert m_const['spearman'] == 0.0


def test_run_evaluation_cleans_up_on_error_and_rejects_bad_modulus(monkeypatch):
    from scripts.evaluate_model import run_evaluation

    with pytest.raises(ValueError, match='modulus'):
        run_evaluation(modulus=1, execute=False)

    executed = []

    class _FakeJob:
        def __init__(self, rows):
            self._rows = rows

        def result(self, timeout=None):
            return self._rows

    class _FakeClient:
        def query(self, sql):
            executed.append(sql)
            if 'eval_holdout_f0_linear_reg' in sql and 'CREATE OR REPLACE MODEL' in sql:
                raise RuntimeError('boom')
            return _FakeJob([])

    monkeypatch.setattr('scripts.evaluate_model.make_bq_client', lambda *a, **kw: _FakeClient())
    with pytest.raises(RuntimeError, match='boom'):
        run_evaluation(modulus=2, execute=True)
    assert any('DROP MODEL IF EXISTS' in q for q in executed)


def test_summarize_oof_predictions_compares_all_five_models_on_same_rows():
    rows = [
        {'user_rating': 6, 'pred_ens': 4.5, 'pred_tree': 4.7, 'pred_lin': 4.3, 'pred_match': 4.1, 'train_mean': 3.5},
        {'user_rating': 5, 'pred_ens': 4.2, 'pred_tree': 4.1, 'pred_lin': 4.3, 'pred_match': 4.0, 'train_mean': 3.5},
        {'user_rating': 3, 'pred_ens': 3.2, 'pred_tree': 3.3, 'pred_lin': 3.1, 'pred_match': 3.8, 'train_mean': 3.5},
        {'user_rating': 2, 'pred_ens': 2.8, 'pred_tree': 2.9, 'pred_lin': 2.7, 'pred_match': 3.0, 'train_mean': 3.5},
    ]
    summary = summarize_oof_predictions(rows, k=2)
    assert set(summary.keys()) == {'hybrid_ensemble', 'boosted_tree', 'linear_reg', 'match_score', 'mean_baseline'}
    assert all(m['n'] == 4 for m in summary.values())
    assert summary['hybrid_ensemble']['hit2'] == 2
    assert summary['hybrid_ensemble']['ndcg2_exp'] == 1.0
