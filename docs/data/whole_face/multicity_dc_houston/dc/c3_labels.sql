-- C3 (build plan): DC PS labels for G2, mirroring study.sql's sp_label (Planning reference/sidewalk-presence-sdot-study).
-- One read-only query on makelab1 production (sidewalk_prod, schema sidewalk_dc). label_uid = dc:<label_id>.
COPY (
SELECT label.label_id, label.street_edge_id, label.label_type, label.severity, label.tags, label.correct, label.user_id,
       label.time_created, label_point.centerline_offset_m, label_point.street_side::text AS ps_side,
       label_point.lat, label_point.lng,
       coalesce(user_stat.high_quality, false) AS high_quality,
       label.correct IS NOT FALSE AS not_invalidated
FROM sidewalk_dc.label
INNER JOIN sidewalk_dc.label_point ON label_point.label_id = label.label_id
LEFT JOIN sidewalk_dc.user_stat ON user_stat.user_id = label.user_id
WHERE NOT label.deleted AND NOT label.tutorial AND label_point.geom IS NOT NULL
  AND label_point.street_side IS NOT NULL
  AND label.label_type IN ('NoSidewalk', 'Obstacle', 'SurfaceProblem')
ORDER BY label.label_id
) TO STDOUT WITH CSV HEADER
