# testy do drzewo.py, uruchamianie: python -m unittest -v test_drzewo
import os
import unittest

import numpy as np

import drzewo

# iris.csv
IRIS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "iris.csv")

# mały przykład do ręcznego sprawdzenia: 6 kwiatków, jedna cecha (długość płatka)
DANE_6 = np.array([[1.4], [1.5], [1.3], [4.5], [4.7], [5.1]])
ETYKIETY_6 = np.array([0, 0, 0, 1, 1, 2])


class TestDrzewa(unittest.TestCase):
    def test_gini_czystej_grupy_to_zero(self):
        # same jedynki, czyli sam jeden gatunek, więc bałaganu nie ma
        self.assertEqual(drzewo.nieczystosc(np.array([1, 1, 1, 1]), "gini"), 0)

    def test_gini_dwoch_klas_po_rowno(self):
        # udziały 0,5 i 0,5: 1 - (0,25 + 0,25) = 0,5
        self.assertAlmostEqual(drzewo.nieczystosc(np.array([0, 0, 1, 1]), "gini"), 0.5)

    def test_entropia_dwoch_klas_po_rowno_to_jeden(self):
        # dwie klasy po równo to dokładnie 1 bit
        self.assertAlmostEqual(drzewo.nieczystosc(np.array([0, 0, 1, 1]), "entropia"), 1.0)

    def test_najlepszy_podzial_w_przykladzie(self):
        # liczone ręcznie: pytanie "płatek <= 1,5" wychodzi najlepiej, i dla gini, i dla entropii
        for miara in ("gini", "entropia"):
            with self.subTest(miara=miara):
                self.assertEqual(drzewo.znajdz_podzial(DANE_6, ETYKIETY_6, miara), (0, 1.5))

    def test_struktura_drzewa_w_przykladzie(self):
        # drzewo, które wyszło na kartce dla tych 6 kwiatków
        oczekiwane = {
            "cecha": 0, "prog": 1.5,
            "lewo": {"klasa": 0},
            "prawo": {"cecha": 0, "prog": 4.7, "lewo": {"klasa": 1}, "prawo": {"klasa": 2}},
        }
        self.assertEqual(drzewo.zbuduj_drzewo(DANE_6, ETYKIETY_6, "gini"), oczekiwane)

    def test_przewidywanie_dla_kazdej_klasy(self):
        wynik = drzewo.zbuduj_drzewo(DANE_6, ETYKIETY_6, "gini")
        # jeden kwiatek z każdego zakresu: krótki, średni i bardzo długi płatek
        np.testing.assert_array_equal(drzewo.przewidz(wynik, np.array([[1.0], [4.6], [9.0]])), [0, 1, 2])

    def test_podzial_danych_70_do_30(self):
        dane = np.arange(100, dtype=float).reshape(100, 1)
        etykiety = np.zeros(100, dtype=int)
        dane_tren, _, dane_test, _ = drzewo.podziel(dane, etykiety, 42)
        self.assertEqual((len(dane_tren), len(dane_test)), (70, 30))
        # żaden wiersz nie może być jednocześnie w nauce i w teście
        self.assertEqual(set(dane_tren[:, 0]) & set(dane_test[:, 0]), set())

    @unittest.skipUnless(os.path.exists(IRIS), "brak pliku iris.csv obok testów")
    def test_iris_dokladnosc_dla_ziarna_42(self):
        dane, etykiety, _ = drzewo.wczytaj(IRIS)
        dane_tren, etykiety_tren, dane_test, etykiety_test = drzewo.podziel(dane, etykiety, 42)
        wynik = drzewo.zbuduj_drzewo(dane_tren, etykiety_tren, "gini", max_glebokosc=3)
        # 44 trafienia na 45 kwiatków testowych
        self.assertAlmostEqual(drzewo.dokladnosc(drzewo.przewidz(wynik, dane_test), etykiety_test), 44 / 45)


if __name__ == "__main__":
    unittest.main()