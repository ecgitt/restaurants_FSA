"""Tests for Option 1's single definition of model features and Stage-2 SQL helpers."""
import re
import unittest

from app.core.model_features import (
    COMPACT_LINEAR_FEATURE_ALIASES,
    ENGINEERED_FEATURE_ALIASES,
    FEATURE_ALIASES,
    PILLAR_FEATURE_ALIASES,
    TREE_FEATURE_ALIASES,
    TREE_MASTER_COLUMNS,
    brand_dedup_order_sql,
    feature_select_list,
    feature_source_clause,
    is_stage1_gated_sql,
    linear_stage2_replication_sql,
    normalized_brand_key_sql,
    stage1_deterministic_score_sql,
    stage2_training_where_clause,
    tree_top_tier_replication_sql,
)
from app.core.pillar_schema import PILLAR_FIELDS


def _extract_aliases(select_sql: str) -> tuple[str, ...]:
    aliases = []
    for line in select_sql.splitlines():
        expr = line.strip().rstrip(',')
        aliases.append(expr.rsplit(' AS ', 1)[-1].rsplit('.', 1)[-1])
    return tuple(aliases)


class TestOption1FeatureLists(unittest.TestCase):

    def test_tree_select_emits_label_plus_13_clean_features(self):
        sql = feature_select_list(model_family='boosted_tree')
        self.assertEqual(len(TREE_FEATURE_ALIASES), 14)
        self.assertEqual(_extract_aliases(sql), TREE_FEATURE_ALIASES)
        self.assertEqual(FEATURE_ALIASES, TREE_FEATURE_ALIASES)
        self.assertEqual(TREE_MASTER_COLUMNS, ('user_rating', 'price_level', 'maps_rating'))

    def test_linear_select_emits_label_plus_5_compact_features(self):
        sql = feature_select_list(model_family='linear_reg')
        self.assertEqual(
            COMPACT_LINEAR_FEATURE_ALIASES,
            (
                'user_rating',
                'match_score',
                'maps_rating',
                'pillar_cooking_quality',
                'pillar_community_score',
                'pillar_anti_hype',
            ),
        )
        self.assertEqual(_extract_aliases(sql), COMPACT_LINEAR_FEATURE_ALIASES)
        self.assertTrue(set(COMPACT_LINEAR_FEATURE_ALIASES).issubset(set(TREE_FEATURE_ALIASES)))

    def test_invalid_model_family_raises(self):
        with self.assertRaises(ValueError):
            feature_select_list(model_family='ranker')

    def test_noisy_location_fsa_and_stage1_features_are_excluded(self):
        sql = feature_select_list(model_family='boosted_tree')
        for excluded in (
            'localauthorityname',
            'imd_rank',
            'ratingvalue',
            'is_awaiting_inspection',
            'business_status',
            'm.maps_reviews,',
            'AS maps_reviews',
            'branch_count_in_fsa',
            'pillar_is_sit_down',
            'pillar_establishment_type',
            'postcode',
            'lsoa',
            'msoa',
            'latitude',
            'longitude',
            'maps_types_array',
        ):
            self.assertNotIn(excluded, sql, excluded)

    def test_free_text_fields_stay_out(self):
        sql = feature_select_list()
        for field in PILLAR_FIELDS:
            if not field.is_feature:
                self.assertNotIn(f"AS {field.column}", sql, field.column)

    def test_null_safe_engineered_features_preserve_missing_maps(self):
        sql = feature_select_list()
        self.assertEqual(ENGINEERED_FEATURE_ALIASES, ('log_maps_reviews', 'enclave_vs_hype_ratio'))
        self.assertIn('IF(m.maps_reviews IS NULL, NULL, LOG10(', sql)
        self.assertIn('IF(m.maps_reviews IS NULL OR m.pillar_community_score IS NULL, NULL, SAFE_DIVIDE(', sql)
        self.assertIn('GREATEST(SAFE_CAST(m.maps_reviews AS FLOAT64), 30.0) + 50.0', sql)
        self.assertNotIn('COALESCE(SAFE_CAST(m.maps_reviews', sql)
        self.assertNotIn('COALESCE(m.pillar_community_score', sql)

    def test_missing_stays_missing_for_required_core_pillars(self):
        sql = feature_select_list()
        self.assertNotIn('IFNULL', sql)
        lines_by_alias = {
            line.strip().rstrip(',').rsplit(' AS ', 1)[-1]: line
            for line in sql.splitlines()
            if ' AS ' in line
        }
        pillar_map = {f.column: f for f in PILLAR_FIELDS if f.is_feature}
        for col in PILLAR_FEATURE_ALIASES:
            line = lines_by_alias[col]
            if pillar_map[col].required:
                self.assertNotIn('COALESCE', line, col)
            else:
                self.assertIn('COALESCE(', line, col)
                self.assertIn(', 3)', line, col)

    def test_uses_nested_paths_and_safe_cast(self):
        sql = feature_select_list()
        self.assertIn('$.1_value_and_volume.rating', sql)
        self.assertIn('$.7_plausible_discriminators.dining_pace_score', sql)
        self.assertIn('$.7_plausible_discriminators.cooking_quality_score', sql)
        self.assertIn('$.7_plausible_discriminators.anti_hype_score', sql)
        self.assertIsNone(re.search(r'(?<!SAFE_)CAST\(JSON_EXTRACT_SCALAR', sql))

    def test_aliases_are_unique_and_master_alias_is_configurable(self):
        self.assertEqual(len(FEATURE_ALIASES), len(set(FEATURE_ALIASES)))
        self.assertIn('x.maps_rating', feature_select_list(master='x'))


class TestStage1AndStage2SqlHelpers(unittest.TestCase):

    def test_normalized_brand_key_strips_non_alphanumeric(self):
        sql = normalized_brand_key_sql('m')
        self.assertIn('REGEXP_REPLACE(LOWER(TRIM(COALESCE(m.businessname', sql)
        self.assertIn("r'[^a-z0-9]'", sql)

    def test_stage1_gate_and_cap(self):
        sql = is_stage1_gated_sql('m', 'b')
        self.assertIn('COALESCE(m.in_scope, TRUE) IS FALSE', sql)
        self.assertIn('m.pillar_is_sit_down', sql)
        self.assertIn("!= 'RESTAURANT_DINING'", sql)
        self.assertIn('b.branch_count_in_fsa, 1) >= 5', sql)

        cap_sql = stage1_deterministic_score_sql('m')
        self.assertIn('LEAST(2.0, GREATEST(1.0', cap_sql)
        self.assertIn('m.match_score', cap_sql)

    def test_stage2_training_where_requires_profile_and_supports_visited_only(self):
        all_s2 = stage2_training_where_clause('m', 'b', visited_only=False)
        vis_s2 = stage2_training_where_clause('m', 'b', visited_only=True)
        for sql in (all_s2, vis_s2):
            self.assertIn('m.user_rating IS NOT NULL', sql)
            self.assertIn('m.in_scope IS TRUE', sql)
            self.assertIn('m.pillar_is_sit_down IS TRUE', sql)
            self.assertIn("m.pillar_establishment_type = 'RESTAURANT_DINING'", sql)
            self.assertIn('m.gemini_insights_structured IS NOT NULL', sql)
            self.assertIn('COALESCE(b.branch_count_in_fsa, 1) < 5', sql)
        self.assertNotIn("m.rating_source = 'visited'", all_s2)
        self.assertIn("m.rating_source = 'visited'", vis_s2)

    def test_brand_dedup_order_prefers_visited_then_active_then_newest_fhrsid(self):
        order_sql = brand_dedup_order_sql('m')
        self.assertLess(
            order_sql.index("m.rating_source = 'visited'"),
            order_sql.index("COALESCE(m.fsa_status, 'active') = 'active'"),
        )
        self.assertLess(
            order_sql.index("COALESCE(m.fsa_status, 'active') = 'active'"),
            order_sql.index('SAFE_CAST(m.fhrsid AS INT64) DESC NULLS LAST'),
        )

    def test_replication_helpers_match_option1_weights(self):
        tree_rep = tree_top_tier_replication_sql('dedup')
        self.assertIn('dedup.user_rating >= 5 THEN 3', tree_rep)
        self.assertIn('dedup.user_rating >= 4 THEN 2 ELSE 1', tree_rep)

        lin_rep = linear_stage2_replication_sql('dedup')
        self.assertIn("IF(dedup._rating_source = 'visited', 4, 1)", lin_rep)


class TestFormatTemplateEscaping(unittest.TestCase):

    def test_plain_and_template_braces_round_trip(self):
        self.assertIn("[{].*[}]", feature_select_list())
        self.assertIn("[{{].*[}}]", feature_select_list(for_format_template=True))
        self.assertEqual(feature_select_list(for_format_template=True).format(), feature_select_list())


class TestTrainServeParity(unittest.TestCase):

    def test_training_and_prediction_select_byte_identical_features(self):
        from app.services.bqml_training import build_training_select
        from app.services.ml_prediction import build_prediction_input_select

        training_tree = build_training_select('p', 'd', 'p.d.t', model_family='boosted_tree')
        training_linear = build_training_select('p', 'd', 'p.d.t', model_family='linear_reg')
        prediction = build_prediction_input_select('p', 'd', 'p.d.t', "'1'")

        self.assertIn(feature_select_list(model_family='boosted_tree'), training_tree)
        self.assertIn(feature_select_list(model_family='linear_reg'), training_linear)
        self.assertIn(feature_select_list(model_family='boosted_tree'), prediction)
        self.assertNotIn('QUALIFY', training_tree.upper())
        self.assertNotIn('QUALIFY', training_linear.upper())

    def test_branch_count_join_cannot_fan_out_and_demographics_join_removed(self):
        clause = feature_source_clause('p', 'd', 'p.d.t')
        self.assertNotIn('uk_postcode_demographics', clause)
        self.assertIn('COUNT(DISTINCT b_src.fhrsid) AS branch_count_in_fsa', clause)
        self.assertIn("COALESCE(b_src.fsa_status, 'active') = 'active'", clause)
        self.assertIn('GROUP BY brand_key', clause)
        self.assertNotIn('QUALIFY', clause.upper())

    def test_no_hand_written_extra_pillar_paths(self):
        from app.services.bqml_training import build_training_select
        from app.services.ml_prediction import build_prediction_input_select

        tree_sql = build_training_select('p', 'd', 'p.d.t', model_family='boosted_tree')
        lin_sql = build_training_select('p', 'd', 'p.d.t', model_family='linear_reg')
        pred_sql = build_prediction_input_select('p', 'd', 'p.d.t', "'1'")
        self.assertEqual(tree_sql.count('JSON_EXTRACT_SCALAR'), len(PILLAR_FEATURE_ALIASES))
        self.assertEqual(pred_sql.count('JSON_EXTRACT_SCALAR'), len(PILLAR_FEATURE_ALIASES))
        self.assertEqual(lin_sql.count('JSON_EXTRACT_SCALAR'), 4)  # match + cook + comm + anti_hype


if __name__ == '__main__':
    unittest.main()
