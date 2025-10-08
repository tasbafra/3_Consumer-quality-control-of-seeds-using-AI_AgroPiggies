import sqlite3
import hashlib
import secrets
import os
from typing import Optional, Dict, Tuple

class AccountManager:
    def __init__(self, db_path: str = "accounts.db"):
        self.db_path = db_path
        self.current_account = None
        self._init_db()
        
        # Глобальные переменные для текущей сессии
        self.cloud_access_key = None
        self.cloud_secret_key = None
        self.telegram_id = None

    def _init_db(self):
        """Инициализация базы данных"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Таблица для аккаунтов
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS accounts (
                username TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL,
                cloud_access_key TEXT NOT NULL,
                cloud_secret_key TEXT NOT NULL,
                telegram_id TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Таблица для хранения хэша администраторского пароля
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS admin_settings (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                admin_password_hash TEXT NOT NULL
            )
        ''')
        
        # Инициализация администраторского пароля если его нет
        cursor.execute("SELECT * FROM admin_settings WHERE id = 1")
        if not cursor.fetchone():
            # Пароль по умолчанию: "admin123"
            default_admin_hash = self._hash_password("admin123")
            cursor.execute(
                "INSERT INTO admin_settings (id, admin_password_hash) VALUES (1, ?)",
                (default_admin_hash,)
            )
        
        conn.commit()
        conn.close()

    def _hash_password(self, password: str) -> str:
        """Хэширование пароля с солью"""
        salt = secrets.token_hex(16)
        return salt + hashlib.pbkdf2_hmac(
            'sha256', 
            password.encode('utf-8'), 
            salt.encode('utf-8'), 
            100000
        ).hex()

    def _verify_password(self, password: str, password_hash: str) -> bool:
        """Проверка пароля"""
        salt = password_hash[:32]
        stored_hash = password_hash[32:]
        computed_hash = hashlib.pbkdf2_hmac(
            'sha256',
            password.encode('utf-8'),
            salt.encode('utf-8'),
            100000
        ).hex()
        return computed_hash == stored_hash

    def _verify_admin_password(self, admin_password: str) -> bool:
        """Проверка администраторского пароля"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT admin_password_hash FROM admin_settings WHERE id = 1")
        result = cursor.fetchone()
        conn.close()
        
        if result:
            return self._verify_password(admin_password, result[0])
        return False

    def create_account(self, username: str, password: str, admin_password: str, 
                      cloud_access_key: str = "", cloud_secret_key: str = "", 
                      telegram_id: str = "") -> Tuple[bool, str]:
        """
        Создание нового аккаунта
        
        Args:
            username: Имя пользователя
            password: Пароль пользователя
            admin_password: Специальный ключ администратора
            cloud_access_key: Ключ доступа к облаку
            cloud_secret_key: Секретный ключ облака
            telegram_id: ID Telegram
            
        Returns:
            Tuple[bool, str]: (Успех, Сообщение)
        """
        # Проверка администраторского пароля
        if not self._verify_admin_password(admin_password):
            return False, "Неверный администраторский пароль"
        
        # Проверка существования пользователя
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT username FROM accounts WHERE username = ?", (username,))
        if cursor.fetchone():
            conn.close()
            return False, "Пользователь уже существует"
        
        # Создание аккаунта
        try:
            password_hash = self._hash_password(password)
            cursor.execute(
                '''INSERT INTO accounts 
                (username, password_hash, cloud_access_key, cloud_secret_key, telegram_id) 
                VALUES (?, ?, ?, ?, ?)''',
                (username, password_hash, cloud_access_key, cloud_secret_key, telegram_id)
            )
            conn.commit()
            conn.close()
            return True, "Аккаунт успешно создан"
        except Exception as e:
            conn.close()
            return False, f"Ошибка при создании аккаунта: {str(e)}"

    def login(self, username: str, password: str) -> Tuple[bool, str]:
        """
        Вход в аккаунт
        
        Args:
            username: Имя пользователя
            password: Пароль
            
        Returns:
            Tuple[bool, str]: (Успех, Сообщение)
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            '''SELECT password_hash, cloud_access_key, cloud_secret_key, telegram_id 
            FROM accounts WHERE username = ?''',
            (username,)
        )
        result = cursor.fetchone()
        conn.close()
        
        if not result:
            return False, "Пользователь не найден"
        
        password_hash, cloud_access_key, cloud_secret_key, telegram_id = result
        
        if not self._verify_password(password, password_hash):
            return False, "Неверный пароль"
        
        # Установка глобальных переменных
        self.current_account = username
        self.cloud_access_key = cloud_access_key
        self.cloud_secret_key = cloud_secret_key
        self.telegram_id = telegram_id
        
        return True, "Вход выполнен успешно"

    def logout(self):
        """Выход из аккаунта"""
        self.current_account = None
        self.cloud_access_key = None
        self.cloud_secret_key = None
        self.telegram_id = None

    def get_account_data(self) -> Optional[Dict[str, str]]:
        """
        Получение данных текущего аккаунта
        
        Returns:
            Dict с ключами: cloud_access_key, cloud_secret_key, telegram_id
            или None если пользователь не авторизован
        """
        if not self.current_account:
            return None
            
        return {
            'cloud_access_key': self.cloud_access_key,
            'cloud_secret_key': self.cloud_secret_key,
            'telegram_id': self.telegram_id,
            'username': self.current_account
        }

    def change_admin_password(self, old_admin_password: str, new_admin_password: str) -> Tuple[bool, str]:
        """
        Смена администраторского пароля
        
        Args:
            old_admin_password: Старый администраторский пароль
            new_admin_password: Новый администраторский пароль
            
        Returns:
            Tuple[bool, str]: (Успех, Сообщение)
        """
        if not self._verify_admin_password(old_admin_password):
            return False, "Неверный старый администраторский пароль"
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        new_admin_hash = self._hash_password(new_admin_password)
        cursor.execute(
            "UPDATE admin_settings SET admin_password_hash = ? WHERE id = 1",
            (new_admin_hash,)
        )
        conn.commit()
        conn.close()
        
        return True, "Администраторский пароль успешно изменен"

    def update_account_data(self, cloud_access_key: str = None, 
                          cloud_secret_key: str = None, 
                          telegram_id: str = None) -> Tuple[bool, str]:
        """
        Обновление данных аккаунта
        
        Args:
            cloud_access_key: Новый ключ доступа к облаку
            cloud_secret_key: Новый секретный ключ облака
            telegram_id: Новый ID Telegram
            
        Returns:
            Tuple[bool, str]: (Успех, Сообщение)
        """
        if not self.current_account:
            return False, "Пользователь не авторизован"
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            # Обновляем только переданные поля
            update_fields = []
            params = []
            
            if cloud_access_key is not None:
                update_fields.append("cloud_access_key = ?")
                params.append(cloud_access_key)
                self.cloud_access_key = cloud_access_key
                
            if cloud_secret_key is not None:
                update_fields.append("cloud_secret_key = ?")
                params.append(cloud_secret_key)
                self.cloud_secret_key = cloud_secret_key
                
            if telegram_id is not None:
                update_fields.append("telegram_id = ?")
                params.append(telegram_id)
                self.telegram_id = telegram_id
                
            if update_fields:
                params.append(self.current_account)
                query = f"UPDATE accounts SET {', '.join(update_fields)} WHERE username = ?"
                cursor.execute(query, params)
                conn.commit()
            
            conn.close()
            return True, "Данные аккаунта обновлены"
            
        except Exception as e:
            conn.close()
            return False, f"Ошибка при обновлении данных: {str(e)}"
