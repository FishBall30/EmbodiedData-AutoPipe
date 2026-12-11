"""Add the requested source-image link without altering model/image results."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
path=ROOT/'reports/completion_pdf_panel.json'
before=sha(path);panel=json.loads(path.read_text(encoding='utf-8'))
image=next(c for c in panel['charts']if c['kind']=='image')
image_path=ROOT/image['image_path']
if sha(image_path)!=image['sha256']:raise ValueError('image bytes differ from actual output')
link={'title':'预指定 development 复核图（human pending）','url':'https://github.com/FishBall30/EmbodiedData-AutoPipe/blob/main/'+image['image_path']}
if link in panel['evidence']:raise ValueError('link already present; do not rerun')
panel['evidence'].append(link)
path.write_text(json.dumps(panel,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
record={'changed_at':datetime.now(timezone.utc).isoformat(),'script_sha256':sha(Path(__file__)),'before_sha256':before,'after_sha256':sha(path),
        'action':'Append parent-requested clickable image evidence link for compact PDF; no chart/image/model/metric changed.','image_sha256':sha(image_path),'link':link}
out=ROOT/'reports/runs/completion-publish-preflight/panel-link-amendment.json'
with out.open('x',encoding='utf-8')as stream:stream.write(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'status':'completed','panel_sha256':sha(path),'image_unchanged':True}))
