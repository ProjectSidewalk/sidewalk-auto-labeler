-- WRITE, Juneau TEST only (port 6432, sidewalk_test, schema sidewalk_juneau_ak). Cleared by Jon 2026-12-08.
-- Soft-deletes the 3,579 ungated AI Crosswalk labels (rampnet-crosswalk@ebad379b5f7c) sent 2026-11-17.
-- Reversible: UPDATE ... SET deleted = FALSE, deleted_by = NULL, deleted_at = NULL for the same filter.
-- Snapshot taken first: jr_labels.csv (3,579), jr_validations.csv (351), jr_comments.csv (139).
\set ON_ERROR_STOP on
BEGIN;
SET LOCAL search_path = sidewalk_juneau_ak, sidewalk_login, public;
DO $$
DECLARE n integer;
BEGIN
  UPDATE label l SET deleted = TRUE, deleted_at = now(),
         deleted_by = '2d8335ef-daff-4382-afe2-7e1eb6567fd9',  -- jonfroehlich's TEST-db user_id (prod id differs), who cleared it
         deleted_source = 'SidewalkAI'  -- required by label_deleted_provenance_check; no UI source fits a pipeline retirement
   FROM label_ai_info a
   WHERE a.label_id = l.label_id
     AND l.user_id = '51b0b927-3c8a-45b2-93de-bd878d1e5cf4'   -- SidewalkAI
     AND l.label_type::text = 'Crosswalk'
     AND a.model_id = 'rampnet-crosswalk@ebad379b5f7c'
     AND l.deleted = FALSE;
  GET DIAGNOSTICS n = ROW_COUNT;
  IF n <> 3579 THEN RAISE EXCEPTION 'expected 3579 rows, got % -- rolled back', n; END IF;
  RAISE NOTICE 'soft-deleted % rows', n;
END $$;
COMMIT;
\echo '== after'
SELECT (user_id = '51b0b927-3c8a-45b2-93de-bd878d1e5cf4') AS is_ai, label_type::text, deleted, count(*)
  FROM sidewalk_juneau_ak.label GROUP BY 1, 2, 3 ORDER BY 1, 2, 3;
