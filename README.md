# Ligand-based дизайн: предиктивная модель активности
Проектная деятельность СНО НИЯУ МИФИ
Таблица для того, чтобы отслеживать активность: https://docs.google.com/spreadsheets/d/1qLNoeubCFvYyJ_7GTCXLU9o1kCiip3jgTxjwJ7ndlTs/edit?usp=sharing

## Geometric Pair GNN

В лаунчере ClearML выберите `geometric_pair_gnn` и дескриптор `identity`.
Модель обучается на `std_smiles` и `pIC50` из существующих разбиений EGFR.
Команда короткого локального прогона из корня проекта использует окружение с `requirements.txt`.

```powershell
python script/train_geometric_pair_gnn.py --smoke --epochs 2 --seed 67 --out artifacts/geometric_pair_gnn_smoke
```

Для обучения на полном наборе запустите команду без `--smoke` и укажите новый
каталог для результатов. `predictions.csv` содержит исходный индекс строки
датасета, ChEMBL ID, фактическое и предсказанное pIC50 и статус оценки.
`metrics.json` содержит метрики и идентификаторы исключений. В коротком
прогоне строки вне выборки перечислены в `not_sampled.csv`. В `model.joblib`
сохраняется обученный пайплайн.

По умолчанию `ReduceLROnPlateau` отслеживает MAE на validation и уменьшает
learning rate вдвое при плато. В ClearML доступны параметры `lr_plateau_patience`
(8), `lr_plateau_min_delta` (0,002 pIC50), `lr_plateau_factor` (0,5) и
`lr_plateau_min_lr` (0,00001). Значение `None` для `lr_plateau_patience`
отключает scheduler. График `Learning rate` в ClearML показывает LR, с которым
Adam обучался на каждой эпохе. Локальный прогон сохраняет эту историю в
`metrics.json`.

## Inference в ClearML

```powershell
python script/inference_clearml.py
```

Для локального запуска задайте `SELECTION["model_id"]` в скрипте.
В клоне задачи ClearML задайте `Inference/model_id`. ID берётся из Model Registry
или из Output Models задачи обучения. Загружайте joblib только из доверенных
записей. Inference использует общий с обучением `load_data()` и сохраняет
`metrics.json` и `predictions.csv` в ClearML Artifacts. Временные файлы отчётов
удаляются после загрузки.

### Импорт GraphEGFR

Возьмите `state_dict/*.pt`, соответствующую конфигурацию обучения JSON и
оба исходных CSV фингерпринтов из
[репозитория GraphEGFR](https://github.com/manbaritone/GraphEGFR) и
[опубликованного архива](https://zenodo.org/records/11122146). Скрипт использует
`MTL_HER1_ALL_MT.pt` из `data/weights/graphegfr`. Рядом должны лежать
`MTL_HER1_ALL_MT.json`, `MTL_HER1_ALL_MThash.csv` и
`MTL_HER1_ALL_MTnonhash.csv`. Порядок столбцов CSV сохраняется в предикторе.
Текущий `OUTPUT_INDEX = 0` соответствует HER1 (EGFR WT).

Регистрация и inference GraphEGFR проверены с PyTorch 2.7.1 и Python 3.12.
Для подготовки признаков используются RDKit с Avalon, Open Babel с Python
bindings, JPype и Java. Для Java 8 на Windows проверен JPype 1.5.2.
По умолчанию скрипт ищет оригинальный CDK JAR в
`data/weights/graphegfr/cdk-2.3.jar`. Для другого пути задайте
`GRAPHEGFR_CDK_JAR` в окружении регистрации и inference.

```powershell
python script/register_graphegfr.py
```

Скрипт прогоняет сохранённый предиктор на трёх строках SMILES, загружает его
в ClearML и печатает Model ID для общей команды inference. Текущий общий
датасет смешивает варианты EGFR, что следует учитывать при оценке
конкретного выхода GraphEGFR.

Что должна делать модель:
СТРУКТУРА МОЛЕКУЛЫ  →  [ МОДЕЛЬ ]  →  ЧИСЛО (сила ингибирования EGFR)
Сначала пишется парсер main.py, где каждая строка выводит все параметры для белка egfr, что эквивалентно  https://www.ebi.ac.uk/chembl/api/data/activity.json?target_chembl_id=CHEMBL203&standard_type=IC50&limit=100&offset=0
Затем в файле audit.raw.py формируется отчет по полученным данным с процентным соотношением из main.py


Версия датасета chembl 37

После того, как был запущен парсер assay (экспериментов, в которых испытывались молекулярные структуры в качестве ингибиторов для белка egfr у организма Homo sapiens) 02b_fetch_assay_confidence.py
у нас будут все данные с экспериментами, которые были получены с помощью этого парсера
Итого: у нас 2 парсера - первый парсер (activities, main.py), собирает все данные молекул и IC50, второй парсер собирает все данные об эксперименте

После этого мы соединяем в файле 03_clean_activities.py - «фильтрация и расчёт pIC50», (зачем нужно считать pIC50, а не IC50), который превращает сырую выгрузку (26 600 записей обо всём, что попалось) в данные, пригодные для обучения модели. Лог показывает, что скрипт делает по порядку. pIC50 = 9 − log10(IC50 в нМ) - нужно для того, чтобы минимизировать сильный разброс значений IC50
Какие фильтры используются в этих python-файлах

standard_relation == '='	неточные значения (>, <)	6 881
standard_units == 'nM'	записи в других единицах	73
assay_type == 'B'	не-биохимические тесты	1 265
confidence_score >= 8	ненадёжные assay	0 (не сработал — все assay и так надёжные)
standard_value > 0	физически бессмысленные нули	1
canonical_smiles not NaN	записи без структуры	17

Файл 04_standardize_smiles.py - 
Bemis-Murcko scaffold - структурный каркас молекулы — кольца и линкеры без боковых заместителей, вычисляется алгоритмом RDKit
InChIKey - короткий, фиксированной длины (27 символов) хэш-идентификатор молекулы, производный от более длинного InChI (IUPAC International Chemical Identifier)
inchi_key = Chem.MolToInchiKey(parent)
Молекулярная масса (MolWt) - сумма атомных масс всех атомов в молекуле (с учётом изотопного состава по умолчанию — природного распределения изотопов, если не указано иное явно)
mw = Descriptors.MolWt(parent)

Все данные выгружены без неточных значений, пустых строк и повторений в файл egfr_activities_std.xlsx
egfr_qsar_dataset_all.parquet — 12 566 строк 
Это основной агрегированный QSAR-датасет.
Он содержит данные по:
WT EGFR; мутантным вариантам EGFR; вариантам с неопределённой мутацией.

Главная идея: одна строка = одна уникальная пара

data/processed/egfr_qsar_dataset_wt.parquet - это подмножество файла, который мы рассматривали вверху. 
contradictions.csv — 424 строки (std_pIC50 > 1.0)


________________________________________________________
Затем идет разделение дата-сета на три основные категории (QSAR-датасета) train / val / test по Bemis–Murcko scaffold.

