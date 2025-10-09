<img width="1280" height="640" alt="Social preview" src="https://github.com/user-attachments/assets/6b9f973a-d798-4397-8084-a90eb16d4763" />

## Архитектура проекта 
```
📦 3_CONSUMER-QUALITY-CONTROL-OF-SEEDS
┣ 📜 AccountManager.py       # Управление пользователями и доступом
┣ 📜 main.py                 # Главный модуль запуска и координации
┣ 📦 numpy-2.2.6-…whl        # Локальный пакет NumPy
┣ 📦 orjson-3.11.3-…whl      # Локальный пакет orjson
┣ 📜 requirements.txt        # Список зависимостей
┣ 📜 README.md               # Документация проекта
┣ 🎨 styles.css              # Стили визуальных компонентов
┗ 🖼️ wree.jpg                # Изображение 
```

## 🛠️ Технологический стек
### Backend
• Python 3.8+

• Flask

• TensorFlow/Keras

• NumPy

•Pillow (PIL)
### Frontend
• PyQt6 6.4+

• CSS3

• HTML5
### Machine Learning
• PyTorch 2.0+

• Segment Anything Model

• Архитектура Transformer

### Дополнительно

• Telebot (для Telegram интеграции)

• Boto3 (для AWS интеграции)

• Accelerate (для оптимизации ML)

## 🚀 Установка

### 1. Клонирование репозитория
```
git clone https://github.com/tasbafra/3_Consumer-quality-control-of-seeds-using-AI_AgroPiggies.git
cd 3_Consumer-quality-control-of-seeds-using-AI_AgroPiggies
```
### 2. Установка зависимостей Python
```
pip install -r requirements.txt
```

### 3. Загрузка модели Segment Anything Model

#### 1. Скачайте файл модели по ссылке:
```
https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```
#### 2. Поместите скачанный файл `sam_vit_b_01ec64.pth` в корневую папку проекта

### 4. Запуск приложения

```
python ./main.py
```

### 📈 Производительность

- **Точность модели:** ~84% на тестовом наборе данных
- **Среднее время inference:** <11 секунд
- **Поддерживаемые форматы изображений:** JPG, PNG
