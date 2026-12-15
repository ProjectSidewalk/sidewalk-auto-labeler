"""Build a small review sheet for a headless-Chrome smoke test (#242)."""
import base64, io, sys
from pathlib import Path
from PIL import Image
sys.path.insert(0, sys.argv[1] + '/scripts')
import review_sheet as rs
def uri(color):
    b = io.BytesIO(); Image.new('RGB', (64, 32), color).save(b, 'JPEG'); return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()
cards = [{'id': f'c{i}', 'label': f'Card {i}', 'img': uri((40 * i, 80, 120)), 'alt': f'crop {i}', 'caption': f'caption {i}',
          'zoom_img': uri((200, 40 * i, 0)), 'zoom_img_clean': uri((0, 40 * i, 200))} for i in range(1, 5)]
doc = rs.build_card_sheet(sheet='smoke242', title='smoke', intro_html='<p>smoke</p>', question='crosswalk?',
                          verdicts=[('yes', 'Yes'), ('no', 'No'), ('unsure', 'Unsure')], cards=cards,
                          export_label='jonf', legacy_import={'key': 'cw274-rate-smoke', 'shape': 'cw274_v1'})
Path(sys.argv[2]).write_text(doc, encoding='utf-8', newline='\n')
print(len(doc), doc.count('data:image/jpeg'))
