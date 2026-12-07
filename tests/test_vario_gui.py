"""Prueba de la pestaña Variograma (offscreen): «Estructuras» = 2 y «Aplicar y re-estimar» deja cfg y el
variograma con dos estructuras; luego manual con la 2.ª fijada.

QT_QPA_PLATFORM=offscreen python -m tests.test_vario_gui
"""
from PySide6 import QtCore, QtWidgets

from geoform.gui import run
from geoform.project import demo_project


def wait(win):
    loop = QtCore.QEventLoop()
    win._thread.done.connect(lambda *_: QtCore.QTimer.singleShot(200, loop.quit))
    loop.exec()


def apply(win):
    next(b for b in win.vario_tab.findChildren(QtWidgets.QPushButton) if b.text() == "Aplicar y re-estimar").click()
    wait(win)


def main():
    p = demo_project()
    p.cfg["cell"] = 15.0
    win = run(p, smoke=True)
    assert len(p.vario.structures) == 1 and "structures" not in p.cfg["variogram"]
    win.vario_tab.findChild(QtWidgets.QSpinBox, "VarioStructures").setValue(2)
    apply(win)
    vc = p.cfg["variogram"]
    assert (vc["mode"], vc["structures"], vc["sill2"], vc["range2"]) == ("auto", 2, None, None), vc
    assert len(p.vario.structures) == 2, p.vario.structures
    # el panel se rehízo con el variograma nuevo: sigue en 2; manual con la 2.ª fijada
    nst = win.vario_tab.findChild(QtWidgets.QSpinBox, "VarioStructures")
    assert nst.value() == 2
    mode = next(c for c in win.vario_tab.findChildren(QtWidgets.QComboBox) if c.findData("manual") >= 0)
    mode.setCurrentIndex(mode.findData("manual"))
    form = nst.parentWidget().layout()
    field = {form.labelForField(w).text(): w for w in nst.parentWidget().findChildren(QtWidgets.QDoubleSpinBox)
             if form.labelForField(w) is not None}
    assert field["Meseta parcial 2.ª"].isEnabled() and field["Alcance 2.ª"].isEnabled()
    field["Nugget"].setValue(0.03)
    field["Meseta (sill)"].setValue(0.17)
    field["Alcance mayor"].setValue(40)
    field["Meseta parcial 2.ª"].setValue(0.08)
    field["Alcance 2.ª"].setValue(160)
    apply(win)
    vc = p.cfg["variogram"]
    assert (vc["structures"], vc["sill2"], vc["range2"]) == (2, 0.08, 160.0), vc
    assert p.vario.structures == [(0.03, 0.17 - 0.03 - 0.08, 40.0), (0.0, 0.08, 160.0)], p.vario.structures
    # de vuelta a 1: los campos de la 2.ª se deshabilitan y cfg queda sin 2.ª estructura
    nst = win.vario_tab.findChild(QtWidgets.QSpinBox, "VarioStructures")
    nst.setValue(1)
    apply(win)
    vc = p.cfg["variogram"]
    assert (vc["structures"], vc["sill2"], vc["range2"]) == (1, None, None) and len(p.vario.structures) == 1, vc
    print(f"test_vario_gui: OK  {p.vario}")


if __name__ == "__main__":
    main()
