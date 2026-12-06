"""Validate generated slide structure and embedded source integrity."""
import base64
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[3]


class DeckParser(HTMLParser):
    def __init__(self):
        super().__init__();self.slides=0;self.images=[];self.scripts=0
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='section' and a.get('class')=='slide':self.slides+=1
        if tag=='img':self.images.append(a['src'])
        if tag=='script' and 'src' in a:self.scripts+=1


class MeetingDeckTests(unittest.TestCase):
    def test_generated_deck_embeds_exact_sources_and_has_no_remote_script(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'deck'
            subprocess.run([sys.executable,str(ROOT/'reports/moe/qwen_meeting_deck.py'),'--out',str(out)],check=True,capture_output=True)
            parser=DeckParser();parser.feed((out/'meeting.html').read_text())
            manifest=json.loads((out/'sources.json').read_text())
            self.assertEqual(parser.slides,manifest['slides'])
            self.assertEqual(parser.slides,11)
            self.assertEqual(parser.scripts,0)
            expected=[r['sha256'] for r in manifest['sources'] if r['path'].endswith('.png')]
            actual=[hashlib.sha256(base64.b64decode(image.split(',',1)[1])).hexdigest() for image in parser.images]
            self.assertEqual(actual,expected)
            failed=subprocess.run([sys.executable,str(ROOT/'reports/moe/qwen_meeting_deck.py'),'--out',str(out)],capture_output=True)
            self.assertNotEqual(failed.returncode,0)


if __name__=='__main__':unittest.main()
