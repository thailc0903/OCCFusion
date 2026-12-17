"""Compare Student v11 with the paired v10f benchmark."""
from pathlib import Path
from .report_v10 import generate

if __name__=='__main__':
    root = Path('work/lab-next14')
    previous = Path('work/lab-next13')
    selected = (root/'selected').read_text().strip() if (root/'selected').exists() else 'v11e'
    generate(root,previous,'v10f',selected,'v11?',sorted(previous.glob('qa-v10f-*')))
