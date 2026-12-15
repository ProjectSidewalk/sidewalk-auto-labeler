"""Parity pins for the shared review-sheet module (#242).

Jon relies on click-to-hide, Undo / Ctrl+Z and re-click-to-clear on every card-based GT page.
test_review_sheet.py checks them as pure functions; this file pins the storage keys his saved
verdicts live under and checks that the page wires the features in. Kept in its own file so
branches that carry their own copy of test_review_sheet.py merge without conflicts.
"""
import re

import review_sheet as rs  # conftest puts scripts/ on the path
from test_review_sheet import MODULE_JS, run_node



def test_storage_keys_are_pinned(tmp_path):
    """Saved verdicts are found by key: a changed items hash or key shape silently starts every page Jon
    has part-rated empty (#242). These literals must never change; a new hash scheme needs a migration."""
    assert rs.items_sha(['a', 'b']) == '0473ef2dc0d324ab'
    assert rs.items_sha(['a', 'b'], bind='x') == '9aac8e328139283f'
    run_node(tmp_path, r'''
assert.equal(rs.rsStateKey('sh', '0473ef2dc0d324ab'), 'reviewsheet:sh:0473ef2dc0d324ab');
assert.equal(rs.rsUndoKey('sh', '0473ef2dc0d324ab'), 'reviewsheet-undo:sh:0473ef2dc0d324ab');
''')


def test_parity_features_are_wired():
    """#242: click-to-hide, Undo / Ctrl+Z and re-click-to-clear are tested as pure functions above; this
    checks the page actually calls them, so a refactor of rsMount cannot drop one unnoticed. It looks
    for the calls, not their exact text around them."""
    js = MODULE_JS.read_text(encoding='utf-8')
    mount = js[js.index('function rsMount('):]
    # A click rates with toggle on (re-click clears), in the grid and in the zoom view.
    assert len(re.findall(r'\brate\(\w+, b\.dataset\.verdict, true\)', mount)) >= 2
    rate = mount[mount.index('function rate('):]
    rate = rate[:rate.index('\n  }\n')]
    assert re.search(r"commit\(\{type: 'rate', id, verdict, toggle\b", rate)
    assert 'recordUndo(' in rate
    # Click-to-hide, in the grid and in the zoom view.
    assert len(re.findall(r'\brsClickHides\(state, \w+, hideOn\)', mount)) >= 2
    # Undo: recorded, popped and applied; the button and Ctrl+Z / Cmd+Z both reach it.
    for fn in ('rsUndoPush(', 'rsUndoPop(', 'rsUndoAction('):
        assert fn in mount, fn
    assert "$('rs-undo').addEventListener('click', doUndo)" in mount
    assert re.search(r"a\.type === 'undo'\) doUndo\(\)", mount)
