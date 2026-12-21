# Модель внутреннего диалога при травматическом опыте (МАС, ЛР №1–4)

Учебная многоагентная модель. Это вычислительная абстракция, а не диагностическая, медицинская или психотерапевтическая система. Параметры инженерные, не клинические.

## Требования

Для запуска модели: Python 3.10 или новее, только стандартная библиотека.
Для эксперимента лаб. 2 и сборки документов: numpy, scipy, pandas, matplotlib, python-docx, Pillow, Graphviz.

## Запуск модели

    python -m innerdialogue run --profile ruminative --scenario moderate_risk --seed 1 --mechanism auction --verbose
    python -m innerdialogue compare --seeds 10 --budget 3.0
    python -m innerdialogue series --profile weak_context --scenario safe_pattern --episodes 5 --mechanism cnp
    python -m innerdialogue demo --profile ruminative --scenario moderate_risk --seed 1 --out demo.html
    python -m innerdialogue series3 --profile ruminative --scenario moderate_risk --seed 1 --episodes 6 --condition all
    python -m innerdialogue demo3 --profile ruminative --scenario moderate_risk --seed 1 --out demo_lab3.html

Механизмы (--mechanism): dispatch (диспетчеризация), auction (аукцион Викри), cnp (контрактная сеть).
Профили: baseline, ruminative, weak_context, unstable. Сценарии: safe_pattern, moderate_risk, high_risk.
Команда demo создаёт HTML-страницу: один эпизод под тремя механизмами рядом.
Лаб. 3: условия (--condition) base, rep, norms, nego, all; series3 печатает серию эпизодов, demo3 создаёт HTML-страницу с пятью условиями рядом.

## Тесты

    python -m unittest discover -s tests -v        # 121 тест (34 из лаб. 1, 27 из лаб. 2, 29 из лаб. 3, 31 из лаб. 4)

## Воспроизведение эксперимента лабораторной №2

    python experiments/run_lab2.py                 # 54 000 эпизодов, около 2 минут; пишет results/lab2_episodes.csv
    python experiments/analyze_lab2.py             # таблицы и статистика по протоколу experiments/PROTOCOL.md
    python experiments/analyze_profiles.py         # разбор по профилям (поисковый)
    python experiments/ablation_wallet.py          # проверка объяснения, выполнена после основного прогона
    python experiments/diag_cnp.py                 # диагностика контрактной сети
    python experiments/make_figures.py             # графики
    python docs/lab2/build_lab2.py                 # отчёт (DOCX) из шаблона и результатов

## Воспроизведение эксперимента лабораторной №3

    python experiments/run_lab3.py                 # 102 600 эпизодов, около 2 минут; пишет results/lab3_episodes.csv
    python experiments/analyze_lab3.py             # таблицы и статистика по протоколу experiments/PROTOCOL_LAB3.md
    python experiments/make_figures_lab3.py        # графики
    python docs/lab3/build_lab3.py                 # отчёт (DOCX) из шаблона и результатов

Результаты воспроизводятся при тех же зёрнах (проверено повторным запуском; не совпадает только измеряемое процессорное время).

## Лабораторная №4 (диверсанты, отказы проверки, защиты)

    python experiments/lab4.py                                  # матрица: results/lab4.json и results/lab4_table.md
    python -m innerdialogue demo4 --results results/lab4.json --out demo_lab4.html

Результаты, выводы и границы — в STATUS.md, раздел «Лабораторная №4».

## Структура

    innerdialogue/      код: messages, world, profiles, agents, engine, mechanisms, lab3, attacks, defenses, demo, demo3, demo4, __main__
    tests/              test_mas.py (лаб. 1), test_mechanisms.py (лаб. 2), test_lab3.py (лаб. 3), test_lab4.py и test_lab4_experiment.py (лаб. 4)
    experiments/        протокол эксперимента, скрипты прогона, анализа, графиков
    results/            данные эпизодов (CSV), таблицы анализа, графики, журналы
    evidence/           выводы тестов и запусков
    docs/               docs/lab2 и docs/lab3 — отчёты и схемы лаб. 2 и 3
