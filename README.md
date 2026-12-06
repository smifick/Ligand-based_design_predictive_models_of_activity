# Ligand-based дизайн: предиктивная модель активности
Проектная деятельность СНО НИЯУ МИФИ
Таблица для того, чтобы отслеживать активность: https://docs.google.com/spreadsheets/d/1qLNoeubCFvYyJ_7GTCXLU9o1kCiip3jgTxjwJ7ndlTs/edit?usp=sharing

## Дескриптор `egfr_fingerprint` для pIC50

В `SELECTION` файла [`script/train.py`](script/train.py) укажите следующие параметры.

```python
SELECTION = {
    "model": "catboost",
    "descriptor": "egfr_fingerprint",
    "seed": 67,
}
```

```powershell
python script/train.py
python -m unittest -v model.feature.test_egfr_fingerprint model.feature.test_atp_geometry
```

Обучение использует существующий столбец `split`. Параметры модели и дескриптора
можно менять в секциях `Model` и `Descriptor` задачи ClearML. Например, для 3D
задайте `include_3d = true`, `conformer_seed = 42` и `num_conformers = 5`
в секции `Descriptor`.

| Блок | Столбцы | Настройка |
| --- | ---: | --- |
| 2D | 2 367 | Всегда включён |
| Геометрия конформеров | +44 | `include_3d` |
| Внешняя блокировка | +22 | `include_external_blocking` |
| Носитель | +15 | `include_carrier` |
| Киназный комплекс | +40 | `include_kinase_complex` |

Размеры с 3D и с 3D плюс киназный комплекс составляют 2 411 и 2 451.
Порядок столбцов соответствует таблице. Имена возвращает
`pipeline.named_steps["descriptor"].get_feature_names_out()`.

### Расчёт по SMILES

- Первые 2 048 бит совпадают с базовым `morgan` при одинаковых `radius`, `use_features`,
  `include_chirality` и `use_bond_types`. Параметр `n_bits` равен 2 048.
  Следующие 252 бита соответствуют отдельной парной фабрике Gobbi.
  `model.feature.egfr_fingerprint.pharm2d_bit_descriptions()` возвращает словарь
  от индекса `i` к описанию RDKit для столбца `egfr_pharm2d_i` (индекс во всём векторе
  равен `2048 + i`). Границы семи интервалов доступны через `PHARM2D_FACTORY.GetBins()`.
  [Gobbi_Pharm2D](https://github.com/rdkit/rdkit/blob/master/rdkit/Chem/Pharm2D/Gobbi_Pharm2D.py) ·
  [SigFactory](https://rdkit.org/docs/source/rdkit.Chem.Pharm2D.SigFactory.html)
- За Pharm2D следуют восемь счётчиков Gobbi по уникальным наборам атомов внутри семейства,
  12 свойств RDKit, пять SMARTS-флагов и 42 столбца парной топологии.
  SMARTS для акриламида включает ациклические α,β-ненасыщенные амиды,
  включая замещённые. Шаблон сульфонилфторида требует связи серы с углеродом.
- Якорями служат все уникальные атомы из семейств `Donor` и `Acceptor` в RDKit
  `BaseFeatures.fdef`. Гидрофобные фрагменты берутся из `Hydrophobe` и
  `LumpedHydrophobe`. Ионизируемые группы берутся из `PosIonizable` и `NegIonizable`,
  с добавлением остальных атомов с формальным зарядом. Пара двух якорей неупорядочена
  и требует двух разных атомов. Ароматическое кольцо может содержать якорь.
- Графовое расстояние между группами равно минимуму по парам их атомов. Общий атом
  даёт ноль. При равных кратчайших путях берётся путь с наименьшим числом связей,
  совпавших с `Lipinski.RotatableBondSmarts`. Атомы разных несвязанных фрагментов
  не образуют пары. Реакционные точки закреплены за β-углеродом акриламида и серой
  сульфонилфторида.
- 3D использует ETKDGv3 с явными водородами, `conformer_seed` (42) и
  `num_conformers` (5). Расстояния и углы агрегируются по всем подходящим парам
  во всех полученных конформерах. Центры групп и колец являются средними координатами
  их атомов. Угол с нормалью кольца лежит в диапазоне 0–90°. Для акриламида ось
  направлена от α- к β-углероду, для сульфонилфторида от S к F. Эти углы лежат
  в диапазоне 0–180°. SASA в Å² суммируется по атомам совпадения с учётом
  экранирования остальными атомами и явными H. FreeSASA получает ван-дер-ваальсовы
  радиусы RDKit. Последние три числа являются медианами массовых моментов инерции
  (Да·Å²). Неудачное встраивание и SMILES из нескольких несвязанных фрагментов
  дают 44 значения `NaN`. [RDKit FreeSASA](https://www.rdkit.org/docs/source/rdkit.Chem.rdFreeSASA.html)
- Вычисленное отсутствие даёт 0, пустая статистика или неизвестная геометрия даёт
  `NaN`. CatBoost использует `nan_mode: Min` без импутации. Для невалидного
  SMILES режим `on_error` задаёт исключение (`raise`), нулевую строку (`zero`)
  или строку из `NaN` (`drop`).

### Импорт аннотаций комплекса

`complex_annotations_path` указывает на UTF-8 JSON. Его ключи `molecules` должны
совпадать со строками из `molecule_id_col`, например `inchi_key` из датасета.
При пустом `molecule_id_col` ключом служит канонический изомерический SMILES RDKit.
Поддерживается одна запись на молекулу и один набор условий или одна поза на блок.
Для каждого числового значения укажите происхождение в `sources` с версией
инструмента или ссылкой на исходный расчёт. Пропущенный ключ, отсутствующая запись
и `null` дают `NaN`. После `fit` импортированные числовые данные сохраняются
в joblib вместе с пайплайном.

Ниже приведены синтетические значения, иллюстрирующие формат.

```json
{
  "schema_version": 1,
  "molecules": {
    "example-id": {
      "external_blocking": {
        "values": {"contacts_hbond": 2},
        "sources": {"contacts_hbond": "synthetic contact annotation"}
      },
      "carrier": {
        "carrier_id": "example-carrier-id",
        "values": {"buried_area_molecule_a2": 54.2},
        "sources": {"buried_area_molecule_a2": "synthetic interface annotation"}
      },
      "kinase_complex": {
        "structure": {
          "id": "example-structure",
          "chain": "A",
          "numbering": "mmCIF auth_seq_id, with insertion codes",
          "regions": {
            "met793_hinge": ["791", "792", "793"],
            "hydrophobic_pocket": ["788", "790"],
            "cys797_region": ["796", "797"],
            "allosteric_pocket": ["854", "855"]
          },
          "landmarks": {"Met793": "793", "Cys797": "797", "Lys745": "745", "Asp855": "855"}
        },
        "values": {"met793_distance_a": 2.9},
        "sources": {"met793_distance_a": "synthetic pose measurement"}
      },
      "capture_target": 0.25
    }
  }
}
```

Полные имена в `values` перечислены в
[`COMPLEX_FIELDS`](model/feature/egfr_complex.py). Внешние и носительские счётчики
используют префикс `contacts_` и восемь суффиксов `hbond`, `ionic`, `hydrophobic`,
`aromatic`, `cation_pi`, `vdw`, `water_mediated`, `steric_clash`.
Киназные счётчики используют те же суффиксы с префиксом соответствующей области.
Для `contacts_domain_i`–`contacts_domain_iv` и двух счётчиков водородных связей
используйте аннотацию остатков и атомов цепи EGFR в нумерации структуры.

Переносите рассчитанные типы контактов из Arpeggio или из аннотации конкретной позы.
Для моста через воду используйте отдельный расчёт, связывающий обе стороны через
конкретную воду. Для `buried_area_molecule_a2` и `buried_area_partner_a2` берите
соответствующие площади сторон из PDBePISA или другого расчёта BSA.
В блоке носителя сторона `molecule` является носителем, а `partner` — EGFR.
`shape_complementarity` берётся из расчёта согласованности формы, например Sc
для подходящего интерфейса. [Arpeggio](https://github.com/PDBeurope/arpeggio) ·
[PDBePISA](https://www.ebi.ac.uk/pdbe/pisa/) · [CCP4 Sc](https://www.ccp4.ac.uk/html/sc.html)

`target_egfr` и `target_signaling_protein` принимают 0 или 1. Поля
`binding_site_overlap` и `active_state_interference` принимают 0 или 1 по
структурной аннотации, а `binding_site_accessibility_change_a2` хранит разность
SASA участка в Å² (активное состояние минус неактивное). Для киназного комплекса
укажите ID и цепь фактической структуры, соответствие ориентиров и четыре списка
остатков в её нумерации. Геометрия контактов хранится в Å и градусах,
`hydrophobic_pocket_occupancy` является долей заполнения от 0 до 1,
`hydrophobic_pocket_buried_area_a2` хранит площадь в Å². В происхождении этих
полей укажите пару атомов для расстояния, вершину и векторы для угла,
метод определения объёма кармана или расчёта BSA. `capture_target` остаётся
отдельной меткой для захвата молекулы и отсутствует среди признаков pIC50.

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

