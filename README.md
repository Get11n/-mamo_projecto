# Прогноз продаж на три месяца

Мы прогнозируем продажи 1 656 товаров на декабрь 2021, январь и февраль 2022 года. Итоговый файл `submission.csv` содержит прогноз версии v2 (`improved`). Для него мы усредняем первый ансамбль и гармоническую регрессию. Код модели находится в `forecast.py`.

## Что положить в папку проекта

Нужны Python 3.12 и исходные файлы конкурса. Распакуйте их в папку `data` рядом с `run.py`. Должны получиться пути `data/train.csv` и `data/test.csv`. Файлы с готовыми прогнозами для запуска не нужны. Исходные данные в Git не добавляем.

## Запуск в Windows

Открываем PowerShell в папке с `run.py` и выполняем команды по очереди.

```powershell
git clone https://github.com/Get11n/-mamo_projecto.git
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

Если окружение уже готово, достаточно последней команды.

## Запуск в Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py
```

Результат появится рядом с `run.py`. В нём 4 968 строк и два столбца, `id` и `prediction`. Каждый запуск заново обучает модель и перезаписывает `submission.csv`. Для проверки воспроизводимости можно указать пустую папку вывода, например `python run.py --output-dir fresh`.

## Проверка на истории

С флагом `--validate` скрипт отдельно пересчитывает метрики на семи датах. Для получения итогового CSV этот шаг можно пропустить.

```powershell
.\.venv\Scripts\python.exe run.py --validate
```

В Linux используем `.venv/bin/python run.py --validate`. Таблица с метриками сохраняется в `results/metrics.csv`, прогнозы на прошлых месяцах в `results/validation_YYYY-MM.csv`. Описание подхода и результаты приведены в `REPORT.md`.

## Блокнот

В `SKU_forecast_v2.ipynb` те же вычисления разбиты по шагам. Для работы в VS Code установите ipykernel в среду проекта, выберите её в Select Kernel и выполните Run All. В блокноте проверка на истории выполняется до сборки итогового файла. Иллюстрации зафиксированы по исходным данным и результатам проверки. Для запуска через `run.py` Jupyter не нужен.

