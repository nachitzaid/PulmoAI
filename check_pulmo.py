"""Vérification de la démo sans écrire dans l’historique utilisateur."""
import tempfile
from pathlib import Path
import numpy as np
from streamlit.testing.v1 import AppTest

app = Path(__file__).resolve().parent/'cxr_app/app.py'
with tempfile.TemporaryDirectory() as folder:
    src = app.read_text(encoding='utf8').replace('os.path.dirname(os.path.abspath(__file__))',repr(str(app.parent)))
    src = src.replace('os.path.join(HERE, "logs")',repr(folder))
    a = AppTest.from_string(src,default_timeout=180).run()
    assert not a.exception and a.metric[2].value=='3'
    a.radio[0].set_value('Performance').run()
    assert not a.exception and len(a.dataframe[1].value)==9
    for name in a.selectbox[0].options:
        a.selectbox[0].select(name).run()
        assert not a.exception and len(a.get("vega_lite_chart")) >= 3
        print(name, next(c.value for c in a.caption if "Minimum de perte" in c.value))
    if len(a.selectbox)>1:
        for model, epochs in zip(a.selectbox[1].options, [[3,20],[5,8],[3,13]]):
            a.selectbox[1].select(model).run()
            assert not a.exception and a.dataframe[2].value['Époques'].tolist()==epochs
            assert len(a.get('vega_lite_chart')) >= 5
        assert a.dataframe[2].value['FP'].tolist()==[525,783]
    a.radio[0].set_value('Nouvelle analyse').run()
    a.selectbox[0].select(a.selectbox[0].options[1]).run()
    assert not a.exception and len(a.dataframe[0].value)==3
    scores=a.dataframe[0].value
    print(scores)
    for label in a.selectbox[1].options:
        a.selectbox[1].select(label).run()
        assert not a.exception and any(label in c.value for c in a.caption)
        assert any('linear-gradient(to right,rgb(0,0,127)' in m.value and
                   'rgb(127,0,0)' in m.value for m in a.markdown)
        title = {'Effusion':'Épanchement pleural','Atelectasis':'Atélectasie'}.get(label,label)
        assert any(f'Influence positive sur le score · {title}' in m.value for m in a.markdown)
    a.radio[0].set_value('Historique').run()
    assert not a.exception and len(a.dataframe[0].value)==1
    print('Navigation, performance, trois Grad-CAM, historique OK')
