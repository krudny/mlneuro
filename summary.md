# Co zostało zrobione

Projekt 1 ma teraz część 2 (modele i ocena) oraz część 3 (wyjaśnienia i confoundery). Wszystko jest na gałęzi `feat/models-and-xai`, bez commitów i pushy.

Najważniejsze na początek: **pipeline nie był jeszcze puszczony na prawdziwych danych**, bo brakuje `data/participants.tsv`. Testy i pełny przebieg (razem z notebookiem) przeszły na małych syntetycznych skanach. Nie ma więc żadnych wyników o spina bifida, jest tylko działający kod.

## Jak to działa

1. **Modele** (`models/nets.py`). Mała sieć 3D od zera (`small_cnn`) i trzy warianty ResNet-18 z wagami MedicalNet: trenowany w całości (`resnet18`), z zamrożonym wszystkim poza `layer4` i głową (`resnet18_ft`) oraz z dodaną uwagą przestrzenną (`attention_resnet18`, mrozi to samo).
2. **Trening** (`models/trainer.py`). Dla każdego foldu odkładamy 20% części treningowej na walidację, uczymy z augmentacją i przerywamy, gdy strata walidacyjna nie spada przez 7 epok. Potem model ocenia fold, którego nie widział.
3. **Ocena** (`evaluation/metrics.py`). Te same foldy dla CNN, dla regresji na objętościach tkanek i dla baseline'ów, które w ogóle nie patrzą na mózg (wiek, jakość SRR, metoda rekonstrukcji).
4. **Wyjaśnienia** (`xai/`). Grad-CAM 3D (i mapa uwagi), potem liczymy, jaka część mapy leży na której tkance z segmentacji i na brzegu maski.
5. **Confoundery** (`evaluation/confounders.py`). AUC osobno dla `mial` i `irtk`, dla młodszych i starszych płodów, dla statusu operacji, oraz metryki bez przechylonych skanów i bez `sub-006`.
6. **Ablacja maski.** `resnet18_ft` uczony drugi raz na obrazach przyciętych prostokątem zamiast dokładnej maski.

## Dlaczego to ma sens

- Podział jest po pacjentach, a segmentacja nie trafia do modelu, więc nie ma oczywistego wycieku etykiety.
- Zbiór walidacyjny do early stoppingu pochodzi z treningu, więc fold testowy niczego nie wybiera.
- Przy 62 pacjentach zamrożony, wstępnie wytrenowany backbone ma mniej parametrów do przeuczenia. Czy to pomoże tutaj, pokażą dopiero wyniki.
- Sam dobry AUC niczego nie dowodzi: wiek, SRR i metoda razem dają ok. 0.86 (`docs/data_notes.md`). CNN musi to wyraźnie przebić.
- Ablacja sprawdza, czy sieć nie czyta kształtu ręcznej maski.

## Uruchamianie, po kolei

Połóż `data/participants.tsv` w `data/`, potem:

```bash
uv sync --system-certs
```

```bash
uv run fmri all
```

```bash
uv run fmri train
```

```bash
uv run fmri ablate
```

```bash
uv run fmri evaluate
```

```bash
uv run fmri explain
```

```bash
uv run jupyter nbconvert --to notebook --execute notebooks/02_results_and_discussion.ipynb --output-dir reports
```

| Krok | Co robi | Czas (repeat 0, M4 Pro 48 GB) |
|---|---|---|
| `all` | etykiety, preprocessing, QC, foldy, cechy | ok. 1 min |
| `train` | cztery modele | `small_cnn`, `resnet18_ft`, `attention_resnet18`: do ok. 40 min każdy; `resnet18`: nawet 5 h |
| `ablate` | cache z prostokątem i trening `resnet18_ft` | do ok. 40 min |
| `evaluate` | tabele modeli i baseline'ów | sekundy |
| `explain` | mapy, udziały tkanek, confoundery | kilka minut |

Czasy treningu to szacunek z pojedynczych kroków na losowych danych, przy założeniu pełnych 30 epok. Early stopping zwykle skróci. `--all-repeats` mnoży czas razy trzy.

Przydatne: `uv run fmri train --model resnet18_ft` trenuje jeden model. Jeśli zależy Ci na czasie, `resnet18` puść na noc. Wagi zajmują łącznie ok. 2–3 GB w `reports/models/`.

## Podział na gałęzie `models` i `xai`

`xai` wychodzi z `models`.

**`feat/models`:**

- `src/.../models/`
- `src/.../evaluation/metrics.py`, `evaluation/baselines.py`
- `src/.../cli.py` **bez dwóch linii z `add_xai_commands`**
- `tests/models/`, `tests/evaluation/test_metrics.py`, `tests/conftest.py`, `tests/test_cli.py`
- `pyproject.toml`, `uv.lock` (dodany `huggingface_hub`)

**`feat/xai`:**

- `src/.../xai/`
- `src/.../evaluation/confounders.py`
- `src/.../data/preprocessing.py`, `data/cache.py` (segmentacja na siatce cache i podmiana maski)
- `src/.../viz.py`
- dwie linie w `cli.py`
- `tests/xai/`, `tests/evaluation/test_confounders.py`, `tests/data/test_preprocessing.py`
- `notebooks/02_results_and_discussion.ipynb`, `README.md`

`GOAL.md` i `summary.md` zostają poza gitem.

Gotowa sekwencja. Kod `xai` trzeba na chwilę schować, inaczej hooki zobaczą go przy commicie `models`.

```bash
P=src/fetal_mri_spina_bifida_xai
git switch -c feat/models
cp $P/cli.py /tmp/cli_full.py
sed -i '' '/add_xai_commands/d' $P/cli.py
git stash push -u -m xai -- $P/xai $P/evaluation/confounders.py $P/data/preprocessing.py $P/data/cache.py $P/viz.py tests/xai tests/evaluation/test_confounders.py tests/data/test_preprocessing.py notebooks/02_results_and_discussion.ipynb README.md
git add $P/models $P/evaluation/metrics.py $P/evaluation/baselines.py $P/cli.py tests/models tests/evaluation/test_metrics.py tests/conftest.py tests/test_cli.py pyproject.toml uv.lock
git commit -m "feat(models): classifiers, cross-validation training and evaluation"
```

```bash
P=src/fetal_mri_spina_bifida_xai
git switch -c feat/xai
git stash pop
cp /tmp/cli_full.py $P/cli.py
git add $P/xai $P/evaluation/confounders.py $P/data/preprocessing.py $P/data/cache.py $P/viz.py $P/cli.py tests/xai tests/evaluation/test_confounders.py tests/data/test_preprocessing.py notebooks/02_results_and_discussion.ipynb README.md
git commit -m "feat(xai): heatmaps, attribution, confounder checks and mask ablation"
```

`CLAUDE.md` chce osobnego commita na każdą sprawę, więc możesz to rozbić drobniej.

## Wyniki sprawdzeń

- `uv run pre-commit run --all-files` i osobno na nowych, nieśledzonych plikach: wszystko przechodzi.
- `uv run pytest --cov`: 321 testów przeszło, pokrycie 99,4%.
- Sekwencję podziału na gałęzie przećwiczyłem na kopii repo: hooki i testy przechodzą na obu gałęziach.

## Problemy i ograniczenia

- **TLS przy `uv`.** Zwykłe `uv sync` kończyło się błędem `UnknownIssuer`; z `--system-certs` działa. Pobranie wag MedicalNet z Hugging Face sprawdziłem, przeszło (są już w cache).
- **`resnet18` w całości jest wolny:** ok. 6 s na batch 2 i 12 s na batch 4 przy 128³. Pozostałe ResNety robią krok w ok. 1 s.
- **Grad-CAM dla ResNetów ma siatkę 8×8×8.** Po powiększeniu jest rozmyty i nie rozróżni małych struktur, np. pnia mózgu.
- **Pusta mapa Grad-CAM** się zdarza. Wtedy udziały tkanek to `NaN` i nie wchodzą do średnich.
- **Udział tkanki zależy od jej rozmiaru.** Duża tkanka zbiera dużo nawet z równomiernej mapy, więc nie czytaj tych liczb bez tego kontekstu.
- **Brak przedziałów ufności.** `docs/STATUS.md` je sugeruje, `GOAL.md` ich nie wymagał. Tak samo nie ma regresowania wieku i SRR.
- **Trening na MPS** może nie być powtarzalny co do bitu; na CPU jest (jest na to test).
- **`docs/STATUS.md` i `CLAUDE.md`** nadal opisują części 2 i 3 jako niezrobione. Nie ruszałem ich.
- Dyskusja w notebooku ma miejsce na wnioski. Trzeba je dopisać po prawdziwym przebiegu.

Wszystko to są rekomendacje do przejrzenia, a wyniki projektu będą eksploracyjne, nie kliniczne.
