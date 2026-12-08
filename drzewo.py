# drzewo decyzyjne napisane od zera w numpy
# uczy się na kilku zbiorach, miarę podziału można wybrać: gini albo entropia
import time

import numpy as np


def nieczystosc(etykiety, miara):
    # miara to "gini" albo "entropia", im mniejsza liczba tym czystsza grupa
    # pusta grupa nie ma bałaganu, to też chroni przed dzieleniem przez zero
    if len(etykiety) == 0:
        return 0.0
    # ile jest każdej klasy podzielone przez liczbę wszystkich = udziały
    udzialy = np.bincount(etykiety) / len(etykiety)
    if miara == "gini":
        # 1 minus suma kwadratów udziałów
        return 1 - np.sum(udzialy ** 2)
    # entropia: minus suma p * log2(p), udziały równe 0 pomijamy bo log(0) nie istnieje
    udzialy = udzialy[udzialy > 0]
    # to + 0.0 jest po to, żeby przy czystej grupie nie wyszło -0.0
    return -np.sum(udzialy * np.log2(udzialy)) + 0.0


def znajdz_podzial(dane, etykiety, miara):
    # szukamy pytania "cecha <= prog", po którym grupy wychodzą najczystsze
    najlepsza_cecha = None
    najlepszy_prog = None
    # na start punktem odniesienia jest nieczystość całej grupy, pytanie musi być od niej lepsze
    najlepszy_wynik = nieczystosc(etykiety, miara)
    liczba_probek = len(etykiety)

    # sprawdzamy każdą cechę po kolei
    for cecha in range(dane.shape[1]):
        # a jako progi bierzemy wszystkie różne wartości tej cechy z danych
        for prog in np.unique(dane[:, cecha]):
            w_lewo = dane[:, cecha] <= prog
            w_prawo = ~w_lewo

            # jak wszystko poszło w jedną stronę to to nie jest podział
            if w_lewo.all() or w_prawo.all():
                continue

            # nieczystość obu grup, większa grupa liczy się bardziej
            nieczystosc_lewo = nieczystosc(etykiety[w_lewo], miara)
            nieczystosc_prawo = nieczystosc(etykiety[w_prawo], miara)
            wynik = (w_lewo.sum() * nieczystosc_lewo + w_prawo.sum() * nieczystosc_prawo) / liczba_probek

            # zapamiętujemy tylko jak jest lepiej niż dotąd (przy remisie zostaje pierwsze znalezione)
            if wynik < najlepszy_wynik:
                najlepsza_cecha = cecha
                najlepszy_prog = prog
                najlepszy_wynik = wynik

    # jak nic nie poprawiło wyniku to zwróci None, None
    return najlepsza_cecha, najlepszy_prog


def zbuduj_drzewo(dane, etykiety, miara, glebokosc=0, max_glebokosc=3):
    # rekurencja: ta funkcja woła sama siebie dla lewej i prawej części danych
    cecha, prog = znajdz_podzial(dane, etykiety, miara)

    # kiedy kończymy: za głęboko, brak podziału albo grupa już czysta
    if glebokosc >= max_glebokosc or cecha is None or nieczystosc(etykiety, miara) == 0:
        # liść, bierzemy klasę której jest najwięcej
        return {"klasa": np.bincount(etykiety).argmax()}

    w_lewo = dane[:, cecha] <= prog
    w_prawo = ~w_lewo

    # to samo robimy osobno dla lewej i prawej części
    # węzeł to słownik: pytanie (cecha i próg) i dwie gałęzie
    return {
        "cecha": cecha,
        "prog": prog,
        "lewo": zbuduj_drzewo(dane[w_lewo], etykiety[w_lewo], miara, glebokosc + 1, max_glebokosc),
        "prawo": zbuduj_drzewo(dane[w_prawo], etykiety[w_prawo], miara, glebokosc + 1, max_glebokosc),
    }


def przewidz_jedna(drzewo, probka):
    # idziemy od góry w dół aż trafimy na liść
    wezel = drzewo
    # tylko liść ma klucz "klasa", więc pętla działa dopóki jesteśmy w węźle z pytaniem
    while "klasa" not in wezel:
        # odpowiadamy na pytanie wartościami próbki: tak = w lewo, nie = w prawo
        if probka[wezel["cecha"]] <= wezel["prog"]:
            wezel = wezel["lewo"]
        else:
            wezel = wezel["prawo"]
    return wezel["klasa"]


def przewidz(drzewo, dane):
    # to samo co wyżej, tylko dla wszystkich wierszy naraz
    return np.array([przewidz_jedna(drzewo, probka) for probka in dane])


def wczytaj(plik):
    # ostatnia kolumna to klasa (tekst), wszystkie wcześniejsze to liczby, pierwszy wiersz to nagłówek
    tekst = np.loadtxt(plik, delimiter=",", skiprows=1, dtype=str)
    dane = tekst[:, :-1].astype(float)
    # nazwy klas zamieniamy na numery 0, 1, 2...
    klasy, etykiety = np.unique(tekst[:, -1], return_inverse=True)
    return dane, etykiety, klasy


def podziel(dane, etykiety, ziarno):
    # losowa kolejność, 70% do nauki i 30% do sprawdzenia
    # to samo ziarno daje zawsze ten sam podział, dzięki temu wyniki da się powtórzyć
    generator = np.random.default_rng(ziarno)
    kolejnosc = generator.permutation(len(dane))
    granica = int(0.7 * len(dane))
    trening = kolejnosc[:granica]
    test = kolejnosc[granica:]
    # dane i etykiety biorę po tych samych numerach, żeby się nie rozjechały
    return dane[trening], etykiety[trening], dane[test], etykiety[test]


def dokladnosc(przewidziane, prawdziwe):
    # porównanie daje prawda/fałsz dla każdego wiersza, średnia z tego to odsetek trafień
    return np.mean(przewidziane == prawdziwe)


def porownaj():
    # scikit-learn importujemy dopiero tutaj, bo jest tylko do porównania (samo drzewo używa tylko NumPy)
    from sklearn.tree import DecisionTreeClassifier

    ZBIORY = ["iris.csv", "wine.csv", "breast_cancer.csv"]
    MIARY = {"gini": "gini", "entropia": "entropy"}  # nazwa u nas -> nazwa w scikit-learn
    MAX_GLEBOKOSC = 3

    # część 1: jeden podział danych (ziarno 42), do tego mierzymy czas
    print("Jedna próba (ziarno 42), dokładność na zbiorze testowym")
    print(f"{'zbiór':<18}{'miara':<10}{'moje drzewo':>12}{'scikit-learn':>14}{'czas [s]':>10}")
    for plik in ZBIORY:
        dane, etykiety, klasy = wczytaj(plik)
        dane_tren, etykiety_tren, dane_test, etykiety_test = podziel(dane, etykiety, 42)

        for miara, nazwa_sklearn in MIARY.items():
            # moje drzewo: uczymy na treningowych, sprawdzamy na testowych
            start = time.time()
            drzewo = zbuduj_drzewo(dane_tren, etykiety_tren, miara, max_glebokosc=MAX_GLEBOKOSC)
            moj_wynik = dokladnosc(przewidz(drzewo, dane_test), etykiety_test)
            czas = time.time() - start

            # gotowe drzewo z biblioteki, te same dane i ta sama głębokość
            gotowe = DecisionTreeClassifier(criterion=nazwa_sklearn, max_depth=MAX_GLEBOKOSC, random_state=42)
            gotowe.fit(dane_tren, etykiety_tren)
            sklearn_wynik = dokladnosc(gotowe.predict(dane_test), etykiety_test)

            print(f"{plik:<18}{miara:<10}{moj_wynik:>12.3f}{sklearn_wynik:>14.3f}{czas:>10.1f}")

    # jedna próba to mało, więc to samo jeszcze raz, ale uśrednione po kilku różnych podziałach danych
    ZIARNA = range(1, 11)
    print(f"\nŚrednia z {len(ZIARNA)} różnych podziałów danych (ziarna 1-{ZIARNA[-1]})")
    print(f"{'zbiór':<18}{'miara':<10}{'moje drzewo':>12}{'scikit-learn':>14}")
    for plik in ZBIORY:
        dane, etykiety, klasy = wczytaj(plik)
        for miara, nazwa_sklearn in MIARY.items():
            # tu zbieramy wyniki z każdego podziału, potem z nich liczymy średnią
            moje = []
            gotowe_wyniki = []
            for ziarno in ZIARNA:
                dane_tren, etykiety_tren, dane_test, etykiety_test = podziel(dane, etykiety, ziarno)

                drzewo = zbuduj_drzewo(dane_tren, etykiety_tren, miara, max_glebokosc=MAX_GLEBOKOSC)
                moje.append(dokladnosc(przewidz(drzewo, dane_test), etykiety_test))

                gotowe = DecisionTreeClassifier(criterion=nazwa_sklearn, max_depth=MAX_GLEBOKOSC, random_state=42)
                gotowe.fit(dane_tren, etykiety_tren)
                gotowe_wyniki.append(dokladnosc(gotowe.predict(dane_test), etykiety_test))

            print(f"{plik:<18}{miara:<10}{np.mean(moje):>12.3f}{np.mean(gotowe_wyniki):>14.3f}")


# dzięki temu plik można importować w testach bez odpalania całego porównania
if __name__ == "__main__":
    porownaj()