"""Load spaCy on demand in the pinned OneRef release's masked-text branch."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent/'oneref'
COMMIT = '882ed1b46afcd3998960c1b1eeb46de00e9263c8'
PATH = 'models/OneRef_model.py'
START = '    def _get_text_token_and_masking_modeling(self, text_batch, device):\n'


def main():
    assert __debug__
    assert subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD']).decode().strip()==COMMIT
    original = subprocess.check_output(['git','-C',str(ROOT),'show',COMMIT+':'+PATH]).decode()
    substitutions = {
        'import spacy\nfrom spacy.tokens.token import Token\n':'',
        'nlp = spacy.load("en_core_web_md")  # middle, 42MB\n':'nlp = None\n',
        START:START+'        global nlp\n        if nlp is None:\n            import spacy\n            nlp = spacy.load("en_core_web_md")\n',
    }
    revised = original
    for key,value in substitutions.items():
        assert revised.count(key)==1,(key,revised.count(key))
        revised = revised.replace(key,value)
    path = ROOT/PATH
    assert path.read_text() in (original,revised)
    path.write_text(revised)


if __name__=='__main__':
    main()
