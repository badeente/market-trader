"""AP9.2 parameter meanings in the real rendered form, no training or sockets."""
import pytest

pytest.importorskip('flask')
pytest.importorskip('flask_wtf')

from tests.test_control_drafts import setup_app
from tests.test_control_web import approved_parent, get


def test_form_explains_each_allowed_parameter(tmp_path, approved_parent):
    app, _, _ = setup_app(tmp_path, approved_parent)
    response = get(app.test_client())
    assert response.status_code == 200
    for meaning in (
        'Schrittweite der Gewichtsanpassung',
        'Regularisierung der Modellgewichte',
        'Obergrenze vollständiger Trainingsdurchläufe',
        'Trainingsbeispiele pro Optimierungsschritt',
        'Neuronen je Schicht',
    ):
        assert meaning in response.text
    assert 'id="parameter-help"' in response.text
    assert 'aria-describedby="value-help parameter-help"' in response.text
