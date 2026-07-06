
import os
import yaml
import shutil

DATASETS_PATH = "D:\\practicum\data\\raw" 
# Путь, куда сохранится объединенный датасет
FINAL_DATASET_PATH = "D:\\practicum\\data\\raw\\final_dataset"

def init_needed_classes():
    number_of_classes = int(input("Введите количество классов, которое вы хотите иметь в итоговом датасете: "))
    names_and_ids = {}

    for x in range(number_of_classes):
        name = input("Введите имя класса объекта, которое должно быть в итоговом датасете: ")
        names_and_ids[name] = x
        print(f"В итоговый датасет добавлен класс под названием {name} с id: {x}")
    
    return names_and_ids

def search_all_datasets_in_path():
    folders = os.scandir(path=DATASETS_PATH)
    datasets_folders_pathes = []
    for folder in folders:
        if folder.is_dir():
            datasets_folders_pathes.append(os.path.join(DATASETS_PATH, folder.name))
    return datasets_folders_pathes

def search_yaml_file(folder_path):
    files = os.scandir(path=folder_path)
    yaml_path = None
    for file in files:
        if file.is_file() and (file.name.endswith('.yaml') or file.name.endswith('.yml')):
            yaml_path = file.path
            break
    return yaml_path

def search_info_in_yaml(yaml_path):
    with open(yaml_path, 'r', encoding='utf-8') as file:
        data = yaml.safe_load(file)
    
    names_list = data.get('names', [])
    
    # Если в yaml names это список ['BTR', 'TANK']
    if isinstance(names_list, list):
        names_with_indices = {index: name for index, name in enumerate(names_list)}
    # Если в yaml names это уже словарь {0: 'BTR', 1: 'TANK'}
    elif isinstance(names_list, dict):
        names_with_indices = {int(k): v for k, v in names_list.items()}
    else:
        names_with_indices = {}
        
    return names_with_indices

# Функция для обработки конкретной подпапки (train, test или valid)
# def process_subfolder(dataset_name, source_subfolder_path, target_subfolder_name, mapping):
#     """
#     dataset_name: имя папки старого датасета (нужно для уникального префикса файлов)
#     source_subfolder_path: полный путь к папке train/test/valid в старом датасете
#     target_subfolder_name: строка 'train', 'test' или 'valid'
#     mapping: словарь соответствия {старый_id: новый_id}
#     """
#     if not source_subfolder_path or not os.path.exists(source_subfolder_path):
#         return

#     src_images_dir = os.path.join(source_subfolder_path, "images")
#     src_labels_dir = os.path.join(source_subfolder_path, "labels")

#     # Если в подпапке нет картинок или разметки, выходим
#     if not os.path.exists(src_images_dir) or not os.path.exists(src_labels_dir):
#         return

#     # Создаем целевые папки в итоговом датасете
#     dst_images_dir = os.path.join(FINAL_DATASET_PATH, target_subfolder_name, "images")
#     dst_labels_dir = os.path.join(FINAL_DATASET_PATH, target_subfolder_name, "labels")
#     os.makedirs(dst_images_dir, exist_ok=True)
#     os.makedirs(dst_labels_dir, exist_ok=True)

#     # Идем по файлам разметки
#     for label_file in os.listdir(src_labels_dir):
#         if not label_file.endswith('.txt'):
#             continue

#         base_name = os.path.splitext(label_file)[0]
        
#         # Ищем картинку с тем же именем
#         img_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.PNG']
#         src_img_path = None
#         ext_found = None
#         for ext in img_extensions:
#             possible_img = os.path.join(src_images_dir, base_name + ext)
#             if os.path.exists(possible_img):
#                 src_img_path = possible_img
#                 ext_found = ext
#                 break

#         if not src_img_path:
#             continue # Если картинка не найдена, пропускаем этот файл разметки

#         # Читаем старый файл разметки и фильтруем/меняем ID классов
#         new_lines = []
#         with open(os.path.join(src_labels_dir, label_file), 'r', encoding='utf-8') as f:
#             for line in f:
#                 parts = line.strip().split()
#                 if not parts:
#                     continue
                
#                 old_class_id = int(parts[0])
                
#                 # Если старый класс есть в нашей карте замен и он не равен -1
#                 if old_class_id in mapping and mapping[old_class_id] != -1:
#                     new_class_id = mapping[old_class_id]
#                     parts[0] = str(new_class_id)
#                     new_lines.append(" ".join(parts) + "\n")

#         # Если после фильтрации в файле остался хотя бы один нужный объект
#         if new_lines:
#             # Создаем уникальное имя файла: имяДатасета_имяФайла
#             unique_name = f"{dataset_name}_{base_name}"
            
#             # Пути для сохранения
#             dst_img_final_path = os.path.join(dst_images_dir, unique_name + ext_found)
#             dst_lbl_final_path = os.path.join(dst_labels_dir, unique_name + ".txt")

#             # Копируем картинку
#             shutil.copy(src_img_path, dst_img_final_path)

#             # Записываем измененную разметку
#             with open(dst_lbl_final_path, 'w', encoding='utf-8') as f:
#                 f.writelines(new_lines)

def is_valid_bbox_line(parts):
    """
    Проверяет, что строка разметки соответствует формату YOLO-bbox:
    class_id x_center y_center width height (то есть 4 числа после класса).
    Если чисел не 4 (полигон, битая строка и т.п.) — строка невалидна.
    """
    if len(parts) != 5:  # 1 класс + 4 координаты
        return False
    try:
        # Проверяем, что все координаты — валидные float
        coords = list(map(float, parts[1:]))
    except ValueError:
        return False

    # Дополнительно можно проверить, что координаты в допустимом диапазоне [0, 1]
    if any(c < 0.0 or c > 1.0 for c in coords):
        return False

    return True


def validate_label_file(label_path):
    """
    Проверяет ВЕСЬ файл разметки целиком.
    Возвращает True, если все строки валидны, иначе False.
    """
    with open(label_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue  # пустые строки пропускаем, они не считаются ошибкой

            if not is_valid_bbox_line(parts):
                return False

    return True


def process_subfolder(dataset_name, source_subfolder_path, target_subfolder_name, mapping):
    if not source_subfolder_path or not os.path.exists(source_subfolder_path):
        return

    src_images_dir = os.path.join(source_subfolder_path, "images")
    src_labels_dir = os.path.join(source_subfolder_path, "labels")

    if not os.path.exists(src_images_dir) or not os.path.exists(src_labels_dir):
        return

    dst_images_dir = os.path.join(FINAL_DATASET_PATH, target_subfolder_name, "images")
    dst_labels_dir = os.path.join(FINAL_DATASET_PATH, target_subfolder_name, "labels")
    os.makedirs(dst_images_dir, exist_ok=True)
    os.makedirs(dst_labels_dir, exist_ok=True)

    skipped_invalid_format = 0  # счетчик пропущенных файлов из-за неверного формата

    for label_file in os.listdir(src_labels_dir):
        if not label_file.endswith('.txt'):
            continue

        base_name = os.path.splitext(label_file)[0]
        label_full_path = os.path.join(src_labels_dir, label_file)

        # === НОВАЯ ПРОВЕРКА: валидируем формат ДО любой другой обработки ===
        if not validate_label_file(label_full_path):
            skipped_invalid_format += 1
            continue  # не копируем ни картинку, ни разметку — файл целиком пропускается

        img_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.PNG']
        src_img_path = None
        ext_found = None
        for ext in img_extensions:
            possible_img = os.path.join(src_images_dir, base_name + ext)
            if os.path.exists(possible_img):
                src_img_path = possible_img
                ext_found = ext
                break

        if not src_img_path:
            continue

        new_lines = []
        with open(label_full_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue

                old_class_id = int(parts[0])

                if old_class_id in mapping and mapping[old_class_id] != -1:
                    new_class_id = mapping[old_class_id]
                    parts[0] = str(new_class_id)
                    new_lines.append(" ".join(parts) + "\n")

        if new_lines:
            unique_name = f"{dataset_name}_{base_name}"
            dst_img_final_path = os.path.join(dst_images_dir, unique_name + ext_found)
            dst_lbl_final_path = os.path.join(dst_labels_dir, unique_name + ".txt")

            shutil.copy(src_img_path, dst_img_final_path)

            with open(dst_lbl_final_path, 'w', encoding='utf-8') as f:
                f.writelines(new_lines)

    if skipped_invalid_format > 0:
        print(f"  [!] В папке {target_subfolder_name} пропущено {skipped_invalid_format} "
              f"файлов из-за неверного формата разметки (не 4 координаты после класса)")

def change_info():
    # Получаем желаемые классы от пользователя
    names_and_ids = init_needed_classes() 

    # Находим все папки датасетов
    datasets = search_all_datasets_in_path() 

    for dataset_path in datasets:
        dataset_name = os.path.basename(dataset_path) # Получаем чистое имя папки
        yaml_path = search_yaml_file(dataset_path) 
        
        if not yaml_path:
            print(f"Предупреждение: В папке {dataset_path} не найден .yaml файл. Пропускаем.")
            continue

        classes_in_yaml = search_info_in_yaml(yaml_path) 

        print(f"\n" + "="*50)
        print(f"Разбор датасета: {dataset_name}")
        print(f"В нем представлены такие классы: {classes_in_yaml}")
        print("Задайте соответствие. Если класс НЕ НУЖЕН в итоговом датасете, введите -1")
        print(f"Доступные целевые ID: {list(names_and_ids.values())} для классов {list(names_and_ids.keys())}")
        print("="*50)
        
        # Собираем карту замен для ТЕКУЩЕГО датасета
        current_dataset_mapping = {}
        
        for class_id, class_name in classes_in_yaml.items():
            change_class_number = int(input(f"Куда отнести класс [{class_id}:{class_name}]? Введите итоговый ID (или -1): "))
            current_dataset_mapping[class_id] = change_class_number

        # Теперь запускаем сканирование подпапок train, test, valid внутри разбираемого датасета
        # и переносим данные в соответствии с собранным current_dataset_mapping
        for subfolder_name in ["train", "test", "valid"]:
            source_subfolder = os.path.join(dataset_path, subfolder_name)
            process_subfolder(dataset_name, source_subfolder, subfolder_name, current_dataset_mapping)
            
        print(f"Данные из датасета {dataset_name} успешно обработаны и скопированы!")

    # Финальный штрих: создаем итоговый dataset.yaml для новой модели YOLO
    final_yaml_path = os.path.join(FINAL_DATASET_PATH, "dataset.yaml")
    final_yaml_data = {
        'path': FINAL_DATASET_PATH,
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'names': {v: k for k, v in names_and_ids.items()} # Разворачиваем обратно в {0: 'tank', 1: 'human'}
    }
    
    with open(final_yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(final_yaml_data, f, default_flow_style=False, allow_unicode=True)
        
    print(f"\n[УСПЕХ] Все датасеты объединены! Итоговый файл конфигурации создан по пути: {final_yaml_path}")

# Запуск скрипта
if __name__ == "__main__":
    change_info()