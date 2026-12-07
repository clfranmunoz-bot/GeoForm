"""Remates de la GUI: validación de «Afecta a» en el diálogo Parámetros y escena 3D sin avisos de VTK.

QT_QPA_PLATFORM=offscreen python -m tests.test_gui_remates
El aviso «Text is not set» solo aparece con la plataforma nativa (en offscreen no se dibujan los títulos):
para que la comprobación de VTK pruebe algo, córrelo también sin QT_QPA_PLATFORM.
"""
import logging
from unittest import mock

from PySide6 import QtWidgets

from geoform import gui
from geoform.project import demo_project


class _Log(logging.Handler):  # pyvista manda los errores de VTK al logging de Python
    def __init__(self):
        super().__init__()
        self.msgs = []

    def emit(self, record):
        self.msgs.append(record.getMessage())


def main():
    log = _Log()
    logging.getLogger().addHandler(log)
    win = gui.run(demo_project(), smoke=True)
    p = win.project
    win.render_all()  # cada redibujo rehace la grilla de la escena
    vtk = [m for m in log.msgs if "Text is not set" in m]
    assert not vtk, vtk[:2]

    # «Afecta a» mal escrito: aviso y se conserva el valor anterior; válido pero sin desplazar nada: aviso y se guarda
    f0 = p.cfg["faults"][0]
    prev = ["Sedimentario", "Basamento"]
    p.cfg["faults"] = [{**f0, "affects": prev}] + p.cfg["faults"][1:]
    d = gui.ParametersDialog(p, win)
    tip = d.faults.item(0, 6).toolTip()
    assert all(u in tip for u in p.units), tip
    d.faults.item(0, 6).setText("Sedimentario, Basamneto")
    with mock.patch.object(QtWidgets.QMessageBox, "warning") as w, \
            mock.patch.object(QtWidgets.QMessageBox, "information") as i:
        d.apply()
    assert w.call_count == 1 and "Basamneto" in w.call_args[0][2] and f0["name"] in w.call_args[0][2], w.call_args
    assert not i.called
    assert p.cfg["faults"][0]["affects"] == prev, p.cfg["faults"][0]
    d.faults.item(0, 6).setText("Basamento")
    with mock.patch.object(QtWidgets.QMessageBox, "warning") as w, \
            mock.patch.object(QtWidgets.QMessageBox, "information") as i:
        d.apply()
    assert not w.called and i.call_count == 1 and "no desplaza" in i.call_args[0][2], (w.call_args, i.call_args)
    assert p.cfg["faults"][0]["affects"] == ["Basamento"], p.cfg["faults"][0]
    d.faults.item(0, 6).setText("")  # vacío = todas: sin avisos y sin la clave
    with mock.patch.object(QtWidgets.QMessageBox, "warning") as w, \
            mock.patch.object(QtWidgets.QMessageBox, "information") as i:
        d.apply()
    assert not w.called and not i.called and "affects" not in p.cfg["faults"][0]
    print(f"test_gui_remates: OK  sin avisos de VTK en {len(log.msgs)} mensajes de log; «Afecta a» validado")


if __name__ == "__main__":
    main()
