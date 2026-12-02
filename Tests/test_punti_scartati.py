#!/usr/bin/env python
"""
Punti che CLASS non sa calcolare: si scartano, la catena NON si ferma.

    cd cobaya_corecon
    /home/valentina/anaconda3/envs/cmb_env/bin/python -m pytest -v Tests/test_punti_scartati.py

IL PUNTO VERO
  Tests/dati_segfault/punto_flexknot_3flex_ilic_rank1.json: gli argomenti esatti
  che CLASS ha ricevuto nel punto che ha ucciso la run flexknot_3flex_ilic sul
  cluster (21 nov 2026, segfault del processo 1).  Con HyRec la temperatura dei
  barioni esce NaN per z < 9.9 e CLASS va in segfault nelle perturbazioni
  (numjac); succede SEMPRE, anche in locale, con GCC 8.5, 12.2 e 13.3.

  Ogni caso gira in un PROCESSO SEPARATO: un segfault fa fallire il test,
  non uccide pytest.  La tabella x_e del punto si inietta al posto di quella
  del modello sostituendo _fit_class_strings; la cosmologia e' quella del punto.

COSA SI VERIFICA
  S1  HyRec + tabella del crash: nessun segfault, logpost = -inf, un punto
      scartato, il motivo nel log nomina Tb;
  S2  sabotaggio: stesso caso con il controllo spento -> SEGFAULT (il test
      sa vedere il crash: S1 non passa per caso);
  S3  punto normale con HyRec: nessuno scarto, e tau_reio e logpost IDENTICI
      a quelli senza controllo (il controllo non cambia i risultati);
  S4  recfast: il controllo non si fa (nessun compute fino alla termodinamica)
      e la tabella del crash si calcola senza problemi;
  S5  fondo di ricombinazione anomalo anche alla riprova: punto scartato
      (prima fermava la run con LoggedError) e il punto DOPO si calcola;
  S6  costo del controllo con HyRec, misurato (stampato, non un requisito).
"""
import os
import subprocess
import sys
import textwrap

import pytest

RADICE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUNTO = os.path.join(RADICE, "Tests", "dati_segfault",
                     "punto_flexknot_3flex_ilic_rank1.json")

# Codice comune dei processi figli: modello cobaya con ReioTheory, cosmologia
# del punto del crash, e una likelihood che chiede i Cl (cosi' CLASS calcola
# le perturbazioni, dove avveniva il segfault).
PREAMBOLO = r'''
import json, sys, time
import numpy as np
sys.path.insert(0, RADICE)
import os; os.chdir(RADICE)
from cobaya.model import get_model
import Reiolike.reio_theory as rt

a = json.load(open(PUNTO))
STR_Z, STR_XE = a["reio_inter_z"], a["reio_inter_xe"]
Z = np.array([float(s) for s in STR_Z.split(",")])
XE = np.array([float(s) for s in STR_XE.split(",")])

def tabella_del_crash():
    rt.ReioTheory._fit_class_strings = (
        lambda self, z, x, protect=None: (Z, XE, STR_Z, STR_XE))

def controllo_spento():
    rt.ReioTheory._controlla_termodinamica = lambda self, p: None

def like_cl(_self=None):
    _self.provider.get_Cl(ell_factor=False)
    return 0.0

def modello(ricombinazione="hyrec", A_s_libero=False):
    extra = {"N_ncdm": 1, "deg_ncdm": 3, "m_ncdm": 0.02, "T_ncdm": 0.71611,
             "N_ur": 0.00441, "non_linear": "hmcode", "lensing": "yes"}
    if ricombinazione:
        extra["recombination"] = ricombinazione
    info = {
        "theory": {"Reiolike.ReioTheory": {"reio_model": "tanh_class", "z_max": 30.0,
                                           "extra_args": extra}},
        "likelihood": {"cl": {"external": like_cl,
                              "requires": {"Cl": {"tt": 2500, "te": 2500, "ee": 2500}}}},
        "params": {"A_s": ({"prior": {"min": 1e-9, "max": 4e-9}} if A_s_libero else a["A_s"]),
                   "n_s": a["n_s"], "omega_b": a["omega_b"],
                   "omega_cdm": a["omega_cdm"], "H0": a["H0"],
                   "reio_z_re": 7.5, "reio_delta_z": 0.5,
                   "tau_reio": {"latex": r"\tau"}},
    }
    return get_model(info)

def teoria(m):
    return m.theory["Reiolike.ReioTheory"]

def esito(m, punto=None):
    r = m.logposterior(punto or {})
    der = dict(zip(m.parameterization.derived_params(), r.derived)) if r.derived else {}
    print("LOGPOST %r" % r.logpost)
    print("TAU %r" % der.get("tau_reio"))
    print("SCARTATI %d" % getattr(teoria(m), "_n_punti_scartati", 0))
    return r
'''


def figlio(corpo, timeout=900):
    """Esegue PREAMBOLO + corpo in un processo nuovo; (returncode, output)."""
    codice = ("RADICE = %r\nPUNTO = %r\n" % (RADICE, PUNTO)
              + PREAMBOLO + textwrap.dedent(corpo))
    env = dict(os.environ, OMP_NUM_THREADS="2")
    p = subprocess.run([sys.executable, "-c", codice], capture_output=True,
                       text=True, timeout=timeout, env=env, cwd=RADICE)
    return p.returncode, p.stdout + p.stderr


def valore(output, chiave):
    for riga in output.splitlines():
        if riga.startswith(chiave + " "):
            return riga.split(" ", 1)[1]
    raise AssertionError("%s non trovato nell'output:\n%s" % (chiave, output[-3000:]))


def test_S1_hyrec_crash_diventa_punto_scartato():
    rc, out = figlio('''
        tabella_del_crash()
        m = modello("hyrec")
        esito(m)
    ''')
    assert rc == 0, "il processo e' morto (rc=%d):\n%s" % (rc, out[-3000:])
    assert valore(out, "LOGPOST") == "-inf"
    assert valore(out, "SCARTATI") == "1"
    assert "punto scartato" in out and "Tb" in out, out[-3000:]


def test_S2_sabotaggio_senza_controllo_segfault():
    rc, out = figlio('''
        tabella_del_crash()
        controllo_spento()
        m = modello("hyrec")
        esito(m)
    ''')
    assert rc != 0 and "LOGPOST" not in out, (
        "senza controllo il punto doveva far crashare CLASS (rc=%d):\n%s" % (rc, out[-2000:]))


def test_S3_punto_normale_risultati_identici():
    rc, out = figlio('''
        m = modello("hyrec")
        r1 = esito(m)
        controllo_spento()
        m2 = modello("hyrec")
        r2 = m2.logposterior({})
        d2 = dict(zip(m2.parameterization.derived_params(), r2.derived))
        print("LOGPOST_SENZA %r" % r2.logpost)
        print("TAU_SENZA %r" % d2["tau_reio"])
    ''')
    assert rc == 0, out[-3000:]
    assert valore(out, "SCARTATI") == "0"
    assert valore(out, "LOGPOST") == valore(out, "LOGPOST_SENZA")
    assert valore(out, "TAU") == valore(out, "TAU_SENZA")
    assert valore(out, "TAU") != "None"


def test_S4_recfast_nessun_controllo():
    rc, out = figlio('''
        tabella_del_crash()
        m = modello("recfast")
        livelli = []
        class Contatore:
            # classy.Class non permette di sostituire compute: si mette davanti
            # un oggetto che registra i livelli richiesti e passa tutto a CLASS
            def __init__(self, c): self._c = c
            def compute(self, level=["distortions"]):
                livelli.append(tuple(level))
                return self._c.compute(level=level)
            def __getattr__(self, nome): return getattr(self._c, nome)
        teoria(m).classy = Contatore(teoria(m).classy)
        esito(m)
        print("LIVELLI %r" % livelli)
    ''')
    assert rc == 0, out[-3000:]
    assert valore(out, "SCARTATI") == "0"
    assert valore(out, "LOGPOST") != "-inf"
    assert "thermodynamics" not in valore(out, "LIVELLI")


def test_S5_fondo_anomalo_scarta_e_prosegue():
    rc, out = figlio('''
        m = modello("recfast")
        t = teoria(m)
        vero = rt.ReioTheory._calcola_fondo
        rt.ReioTheory._calcola_fondo = lambda self, args: (float("nan"), float("nan"))
        esito(m)
        rt.ReioTheory._calcola_fondo = vero
        # punto DOPO, altra cosmologia (il fondo non e' in cache): si calcola
        m2 = modello("recfast")
        r = m2.logposterior({})
        print("LOGPOST_DOPO %r" % r.logpost)
    ''')
    assert rc == 0, out[-3000:]
    assert valore(out, "LOGPOST") == "-inf"
    assert valore(out, "SCARTATI") == "1"
    assert "fondo di ricombinazione" in out
    assert valore(out, "LOGPOST_DOPO") not in ("-inf", "nan")


def test_S6_costo_del_controllo():
    rc, out = figlio('''
        def tempo(m, n=3):
            # A_s diverso a ogni punto: niente cache, CLASS ricalcola tutto
            m.logposterior({"A_s": 2.0e-9})            # primo punto: fondo in cache
            t0 = time.time()
            for i in range(n):
                m.logposterior({"A_s": 2.0e-9 + (i + 1) * 1e-12})
            return (time.time() - t0) / n
        m = modello("hyrec", A_s_libero=True)
        con = tempo(m)
        controllo_spento()
        m2 = modello("hyrec", A_s_libero=True)
        senza = tempo(m2)
        print("TEMPO_CON %.3f" % con)
        print("TEMPO_SENZA %.3f" % senza)
    ''')
    assert rc == 0, out[-3000:]
    con, senza = float(valore(out, "TEMPO_CON")), float(valore(out, "TEMPO_SENZA"))
    print("\ncosto del controllo: %.3f s contro %.3f s per punto (+%.0f%%)"
          % (con, senza, 100 * (con / senza - 1)))
