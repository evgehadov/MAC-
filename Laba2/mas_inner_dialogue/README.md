# Модель внутреннего диалога при травматическом опыте (МАС, ЛР №1 и №2)

Учебная многоагентная модель. Это вычислительная абстракция, а не диагностическая, медицинская или психотерапевтическая система. Параметры инженерные, не клинические.

## Требования

Для запуска модели: Python 3.10 или новее, только стандартная библиотека.
Для эксперимента лаб. 2 и сборки документов: numpy, scipy, pandas, matplotlib, python-docx, Pillow, Graphviz.

## Запуск модели

    python -m innerdialogue run --profile ruminative --scenario moderate_risk --seed 1 --mechanism auction --verbose
    python -m innerdialogue compare --seeds 10 --budget 3.0
    python -m innerdialogue series --profile weak_context --scenario safe_pattern --episodes 5 --mechanism cnp
    python -m innerdialogue demo --profile ruminative --scenario moderate_risk --seed 1 --out demo.html

Механизмы (--mechanism): dispatch (диспетчеризация), auction (аукцион Викри), cnp (контрактная сеть).
Профили: baseline, ruminative, weak_context, unstable. Сценарии: safe_pattern, moderate_risk, high_risk.
Команда demo создаёт HTML-страницу: один эпизод под тремя механизмами рядом.

## Тесты

    python -m unittest discover -s tests -v        # 61 тест (34 из лаб. 1, 27 из лаб. 2)

## Воспроизведение эксперимента лабораторной №2

    python experiments/run_lab2.py                 # 54 000 эпизодов, около 2 минут; пишет results/lab2_episodes.csv
    python experiments/analyze_lab2.py             # таблицы и статистика по протоколу experiments/PROTOCOL.md
    python experiments/analyze_profiles.py         # разбор по профилям (поисковый)
    python experiments/ablation_wallet.py          # проверка объяснения, выполнена после основного прогона
    python experiments/diag_cnp.py                 # диагностика контрактной сети
    python experiments/make_figures.py             # графики
    python docs/lab2/build_lab2.py                 # отчёт (DOCX) из шаблона и результатов

Результаты воспроизводятся при тех же зёрнах (проверено повторным запуском; не совпадает только измеряемое процессорное время).

## Структура

    innerdialogue/      код: messages, world, profiles, agents, engine, mechanisms, demo, __main__
    tests/              test_mas.py (лаб. 1), test_mechanisms.py (лаб. 2)
    experiments/        протокол эксперимента, скрипты прогона, анализа, графиков
    results/            данные эпизодов (CSV), таблицы анализа, графики, журналы
    evidence/           выводы тестов и запусков
    docs/               разделы отчёта лаб. 1, диаграммы лаб. 1; docs/lab2 — отчёт и схемы лаб. 2
