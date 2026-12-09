"""The side rules of scripts/nosidewalk_sides.py (follow-up to #208 / #209).

Pins the heading rule's sign convention (left of the edge's digitized direction is 'left', as in
#201 and Project Sidewalk) and how hand sides resolve #209's unknown faces.
"""
import nosidewalk_sides as ns


def test_heading_side_sign():
    # lateral_sin > 0 means the camera-to-label ray points left of the edge's direction
    assert ns.heading_side({'lateral_sin': '0.3'}) == 'left'
    assert ns.heading_side({'lateral_sin': '-0.01'}) == 'right'


def test_side_marks_use_orientation_only():
    # A due-north street, camera facing north, label straight ahead: neither face's bearing (E, W)
    # is inside the +-55 deg context crop, the street-ahead line is at its centre, and facing the
    # digitized direction its left face (blue) is on screen-left.
    m = ns.side_marks(tangent=0.0, label_bearing=0.0, camera_heading=0.0)
    assert m['ctx'] == []
    assert m['ctx_along'] == {'x': 50.0, 'name': 'N', 'screen_left': 'left'}
    # Facing south down the same street the colours swap sides.
    assert ns.side_marks(0.0, 180.0, 180.0)['ctx_along']['screen_left'] == 'right'
    # Looking due west across it, the left (west) face is dead ahead.
    assert ns.side_marks(0.0, 270.0, 270.0)['ctx'] == [{'side': 'left', 'x': 50.0}]


def test_hand_truth_resolves_only_unknown_faces():
    faces = [{'face_uid': 'laurens:1:left', 'truth': 'unknown'},
             {'face_uid': 'laurens:1:right', 'truth': 'absent'},
             {'face_uid': 'laurens:2:left', 'truth': 'unknown'},
             {'face_uid': 'laurens:2:right', 'truth': 'absent'},
             {'face_uid': 'laurens:3:left', 'truth': 'present'}]
    labels = {'laurens:10': {'street_edge_id': '1'}, 'laurens:11': {'street_edge_id': '2'}}
    # label 10 is on street 1's left face; label 11 is on street 2's right face (already absent)
    out = ns.hand_truth(faces, labels, {'laurens:10': 'left', 'laurens:11': 'right'})
    assert out == {'laurens:1:left': 'absent', 'laurens:1:right': 'absent',
                   'laurens:2:left': 'present', 'laurens:2:right': 'absent',
                   'laurens:3:left': 'present'}


def test_hand_truth_ignores_unsure():
    faces = [{'face_uid': 'laurens:1:left', 'truth': 'unknown'}]
    out = ns.hand_truth(faces, {'laurens:10': {'street_edge_id': '1'}}, {'laurens:10': 'unsure'})
    assert out == {'laurens:1:left': 'present'}
