#!/bin/bash
# Read-only pull for scripts/nosidewalk_laurens.py snapshot (issue #208). Run on the
# production database host; one call, every query read-only, timestamps in UTC.
export PGOPTIONS='-c default_transaction_read_only=on -c timezone=UTC'
S=sidewalk_laurens_ia
EXP="'549187e0-82c9-4014-a48d-31f18083d575','18b26a38-24ab-402d-a64e-158fc0bb8a8a'"
q() { psql -X -d sidewalk_prod -p 5434 --csv -c "$1" 2>&1; }
qa() { psql -X -d sidewalk_prod -p 5434 -At -c "$1" 2>&1; }
echo '### meta'
q "SELECT now() AS db_now, current_setting('TimeZone') AS timezone, current_setting('transaction_read_only') AS transaction_read_only, version() AS version"
echo '### columns'
q "SELECT table_name, column_name, data_type FROM information_schema.columns WHERE table_schema='$S' AND table_name IN ('label','audit_task','pano_data','label_type') ORDER BY table_name, ordinal_position"
echo '### pg_typeof'
q "SELECT 'audit_task.task_end' AS col, pg_typeof(task_end)::text AS type FROM $S.audit_task LIMIT 1"
q "SELECT 'label.time_created' AS col, pg_typeof(time_created)::text AS type FROM $S.label LIMIT 1" | tail -n +2
echo '### audit_task'
q "SELECT audit_task_id, street_edge_id, user_id, completed, task_start, task_end FROM $S.audit_task ORDER BY audit_task_id"
HAS_LT=$(qa "SELECT count(*) FROM information_schema.columns WHERE table_schema='$S' AND table_name='label' AND column_name='label_type'")
HAS_UID=$(qa "SELECT count(*) FROM information_schema.columns WHERE table_schema='$S' AND table_name='label' AND column_name='user_id'")
if [ "$HAS_LT" = 1 ]; then LT="l.label_type::text"; LTJ=""; else LT="lt.label_type"; LTJ="JOIN $S.label_type lt ON lt.label_type_id = l.label_type_id"; fi
if [ "$HAS_UID" = 1 ]; then UID_="l.user_id::text"; UJ=""; else UID_="at.user_id::text"; UJ="JOIN $S.audit_task at ON at.audit_task_id = l.audit_task_id"; fi
echo '### expert_ns_labels'
q "SELECT l.label_id, $UID_ AS user_id, to_jsonb(l)->>'street_edge_id' AS street_edge_id, to_jsonb(l)->>'deleted' AS deleted, to_jsonb(l)->>'tutorial' AS tutorial, l.time_created FROM $S.label l $LTJ $UJ WHERE $LT = 'NoSidewalk' AND $UID_ IN ($EXP) ORDER BY l.label_id"
echo '### pano_data'
q "SELECT p.pano_id, to_jsonb(p)->>'lat' AS lat, to_jsonb(p)->>'lng' AS lng, to_jsonb(p)->>'source' AS source, to_jsonb(p)->>'capture_date' AS capture_date FROM $S.pano_data p ORDER BY p.pano_id"
echo '### end'
