"""Student v12 versus v11e. Compare the full 30-minute run for each."""
from pathlib import Path
from .report_v10 import generate

if __name__=='__main__':
    root = Path('work/lab-next15')
    previous = Path('work/lab-next14')
    selected = (root/'selected').read_text().strip() if (root/'selected').exists() else 'v12c'
    prior = sorted(p for p in previous.glob('qa-v11e-*') if int((p/'seconds').read_text())==1800)
    generate(root,previous,'v11e',selected,'v12?',prior)
