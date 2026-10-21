import numpy as np
import pandas as pd

from tvac.fusion import physics_model


def test_predict_proba_has_a_column_for_every_class():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    y = np.where(x["a"] > 0, 2, 0)
    model = physics_model.PhysicsModel(n_seeds=1, n_jobs=1).fit(x, y)
    p = model.predict_proba(x, n_classes=3)
    assert p.shape == (200, 3)
    assert (p[:, 1] == 0).all()
    np.testing.assert_allclose(p.sum(1), 1)
    assert (p.argmax(1) == y).mean() > 0.95
