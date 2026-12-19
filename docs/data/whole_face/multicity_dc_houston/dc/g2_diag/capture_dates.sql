-- G2 diagnostic (Neon g2r1): pano capture date for every DC NoSidewalk label in the C3 extract's population.
COPY (
SELECT label.label_id, label.pano_id, pano_data.capture_date
FROM sidewalk_dc.label
INNER JOIN sidewalk_dc.label_point ON label_point.label_id = label.label_id
LEFT JOIN sidewalk_dc.pano_data ON pano_data.pano_id = label.pano_id
WHERE NOT label.deleted AND NOT label.tutorial AND label_point.geom IS NOT NULL
  AND label_point.street_side IS NOT NULL AND label.label_type = 'NoSidewalk'
ORDER BY label.label_id
) TO STDOUT WITH CSV HEADER
