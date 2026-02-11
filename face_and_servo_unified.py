#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CYCLOPUS - Единый сервер для распознавания лиц, управления сервоприводами и светодиодной индикации
Добавлено: 
  - Светодиодная индикация состояния (пины 16/GPIO23 - красный, 18/GPIO24 - зелёный)
  - Удаление людей из обучающей выборки
  - Потокобезопасная работа с моделью
"""

import cv2
import numpy as np
import os
import time
import threading
import random
from datetime import datetime
from flask import Flask, Response, jsonify, request, stream_with_context
from picamera2 import Picamera2
import subprocess
import speech_recognition as sr
from queue import Queue, Empty
import json
import re
import tempfile
import sys
import signal
import RPi.GPIO as GPIO  # Добавлено для управления светодиодами

# ==================== НАСТРОЙКА СВЕТОДИОДОВ ====================
LED_RED = 23    # Физический пин 16 (GPIO23)
LED_GREEN = 24  # Физический пин 18 (GPIO24)

def setup_leds():
    """Инициализация светодиодов"""
    try:
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        GPIO.setup(LED_RED, GPIO.OUT)
        GPIO.setup(LED_GREEN, GPIO.OUT)
        GPIO.output(LED_RED, GPIO.LOW)
        GPIO.output(LED_GREEN, GPIO.LOW)
        log_message("info", "Светодиоды инициализированы: Красный=GPIO23 (pin16), Зелёный=GPIO24 (pin18)")
    except Exception as e:
        log_message("error", f"Ошибка инициализации светодиодов: {e}")

def led_on(pin):
    """Включить светодиод"""
    try:
        GPIO.output(pin, GPIO.HIGH)
    except:
        pass

def led_off(pin):
    """Выключить светодиод"""
    try:
        GPIO.output(pin, GPIO.LOW)
    except:
        pass

def led_blink(pin, times=1, delay=0.3):
    """Мигание светодиодом в отдельном потоке"""
    def _blink():
        for _ in range(times):
            try:
                GPIO.output(pin, GPIO.HIGH)
                time.sleep(delay)
                GPIO.output(pin, GPIO.LOW)
                time.sleep(delay)
            except:
                break
    threading.Thread(target=_blink, daemon=True).start()

def led_pulse(pin, duration=2.0):
    """Пульсация светодиода (эффект "дыхания")"""
    def _pulse():
        start = time.time()
        while time.time() - start < duration:
            try:
                cycle = 0.02  # Период пульсации
                t = (time.time() - start) % cycle / cycle
                brightness = (1 - abs(t * 2 - 1))  # Треугольная волна
                
                # Имитация ШИМ через быстрое переключение
                on_time = 0.005 * brightness
                off_time = 0.005 * (1 - brightness)
                
                GPIO.output(pin, GPIO.HIGH)
                time.sleep(on_time)
                GPIO.output(pin, GPIO.LOW)
                time.sleep(off_time)
            except:
                break
    threading.Thread(target=_pulse, daemon=True).start()

def led_ready():
    """Система готова: горит зелёный"""
    led_off(LED_RED)
    led_on(LED_GREEN)

def led_error():
    """Индикация ошибки: 3 вспышки красного"""
    led_blink(LED_RED, times=3, delay=0.2)

def led_training_active():
    """Режим захвата фото: горит красный"""
    led_on(LED_RED)
    led_off(LED_GREEN)

def led_training_complete():
    """Обучение завершено: 2 вспышки зелёного + возврат в режим готовности"""
    led_off(LED_RED)
    led_blink(LED_GREEN, times=2, delay=0.25)
    time.sleep(0.5)
    if recognizer and len(names_dict) > 0:
        led_ready()

def cleanup_gpio():
    """Очистка GPIO при завершении работы"""
    log_message("info", "Очистка GPIO...")
    try:
        led_off(LED_RED)
        led_off(LED_GREEN)
        GPIO.cleanup()
        log_message("info", "GPIO очищен")
    except:
        pass

# Регистрация обработчика завершения
atexit = __import__('atexit')
atexit.register(cleanup_gpio)

# ==================== ГЛОБАЛЬНЫЕ ПЕРЕМЕННЫЕ ====================
app = Flask(__name__)
log_queue = Queue(maxsize=100)

# Блокировки для потокобезопасности
face_lock = threading.Lock()
servo_lock = threading.Lock()
auto_lock = threading.Lock()
assistant_lock = threading.Lock()

# Настройки сервоприводов
SERVO_RANGES = {
    0: (0, 180),   # глаз (мигание)
    1: (30, 71),   # верхнее веко (закрытие)
    2: (109, 150), # нижнее веко (закрытие)
    3: (37, 131),  # глаз по X
    4: (36, 150),  # глаз по Y
    5: (50, 110),  # голова по Y
    6: (50, 130),  # челюсть (не используется)
    7: (99, 112),  # голова по X
    8: (50, 140),  # дополнительный (не используется)
}

# НЕЙТРАЛЬНЫЕ ПОЗИЦИИ
NEUTRAL_POSITIONS = {
    0: 180,  # глаз открыт
    1: 30,   # верхнее веко открыто
    2: 150,  # нижнее веко открыто
    3: 84,   # глаз по X — центр
    4: 93,   # глаз по Y — центр
    5: 80,   # голова по Y — центр
    6: 90,   # челюсть — нейтраль
    7: 105,  # голова по X — центр
    8: 95,   # дополнительный — нейтраль
}

# Глобальные состояния
assistant_active = False
assistant_listening = False
last_face_center = None
current_angles = [90] * 9
servos = None
pca = None

# Аудио
current_volume = 50
mic_muted = False
mic_volume_before_mute = 70

# Распознавание лиц
face_cascade = None
recognizer = None
names_dict = {}


# ==================== ИНИЦИАЛИЗАЦИЯ ====================
def init_camera():
    """Инициализация камеры с разрешением 1280×720 и оптимизацией производительности"""
    global picam2, face_cascade, recognizer, names_dict
    try:
        picam2 = Picamera2()
        
        # Настройка разрешения 1280×720 с ограничением частоты кадров
        config = picam2.create_preview_configuration(
            main={"format": 'XRGB8888', "size": (1280, 720)},
            controls={"FrameRate": 15}  # Ограничение до 15 кадров/сек для стабильности
        )
        
        picam2.configure(config)
        picam2.start()
        log_message("info", "Камера инициализирована с разрешением 1280×720 @ 15 FPS")
    except Exception as e:
        log_message("error", f"Ошибка инициализации камеры: {e}")
        sys.exit(1)

    # Загрузка каскада из текущей директории
    face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    if face_cascade.empty():
        log_message("error", "❌ Не удалось загрузить haarcascade_frontalface_default.xml")
        log_message("info", "Совет: выполните в терминале:")
        log_message("info", "wget https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml")
        face_cascade = None
    else:
        log_message("info", "Каскад Хаара загружен из текущей директории")

    # Загрузка модели распознавания
    load_face_model()
    
    # Индикация готовности системы
    if recognizer and len(names_dict) > 0:
        led_ready()
    else:
        led_off(LED_GREEN)  # Модель не обучена — зелёный погашен

def load_face_model():
    """Загрузка модели распознавания лиц"""
    global recognizer, names_dict
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    names_dict = {}
    if os.path.exists("face_model.yml") and os.path.exists("names.npy"):
        try:
            recognizer.read("face_model.yml")
            names_dict = np.load("names.npy", allow_pickle=True).item()
            log_message("info", f"Модель распознавания загружена. Людей: {len(names_dict)}")
            led_ready()  # ✅ Система готова
        except Exception as e:
            log_message("error", f"Ошибка загрузки модели: {e}")
            led_off(LED_GREEN)
    else:
        log_message("warn", "Модель распознавания не найдена. Обучите модель через вкладку 'Обучение'.")
        led_off(LED_GREEN)

def init_servos():
    """Инициализация сервоприводов через PCA9685"""
    global pca, servos
    try:
        import board
        import busio
        from adafruit_pca9685 import PCA9685
        from adafruit_motor import servo
        
        i2c = busio.I2C(board.SCL, board.SDA)
        pca = PCA9685(i2c)
        pca.frequency = 50
        
        servos = []
        for i in range(9):
            s = servo.Servo(pca.channels[i])
            s.actuation_range = 180
            s.set_pulse_width_range(500, 2500)
            servos.append(s)
            s.angle = NEUTRAL_POSITIONS[i]  # Инициализация в нейтральном положении
        
        log_message("info", "Сервоприводы инициализированы в нейтральном положении")
    except Exception as e:
        log_message("error", f"Ошибка инициализации сервоприводов: {e}")
        log_message("info", "Совет: проверьте подключение PCA9685 и установку библиотек")
        sys.exit(1)

def init_audio():
    """Инициализация аудио"""
    global current_volume, mic_muted
    try:
        result = subprocess.run(['amixer', '-c', '3', 'get', 'Speaker'],
                              capture_output=True, text=True, timeout=2)
        for line in result.stdout.split('\n'):
            if '%' in line and 'Front Left:' in line:
                vol_match = re.search(r'\[(\d+)%\]', line)
                if vol_match:
                    current_volume = int(vol_match.group(1))
                    break
        
        mic_result = subprocess.run(['amixer', '-c', '3', 'get', 'Mic'],
                                  capture_output=True, text=True, timeout=2)
        mic_muted = 'off' in mic_result.stdout or '[0%' in mic_result.stdout
        
        log_message("info", f"Аудио инициализировано. Громкость: {current_volume}%, Микрофон: {'выкл' if mic_muted else 'вкл'}")
    except Exception as e:
        log_message("error", f"Ошибка инициализации аудио: {e}")

def log_message(level, message):
    """Добавление сообщения в лог"""
    timestamp = datetime.now().strftime('%H:%M:%S')
    entry = {
        "time": timestamp,
        "level": level.upper(),
        "message": str(message)
    }
    try:
        log_queue.put_nowait(entry)
    except:
        pass

    # Вывод в консоль с цветом
    color_map = {
        "INFO": "\033[94m",
        "WARN": "\033[93m",
        "ERROR": "\033[91m",
        "DEBUG": "\033[92m",
        "ENDC": "\033[0m"
    }
    color = color_map.get(level.upper(), "")
    endc = color_map["ENDC"]
    print(f"{color}[{timestamp}] [{level.upper()}] {message}{endc}")

# ==================== ФУНКЦИИ РАСПОЗНАВАНИЯ ЛИЦ ====================
def detect_faces(gray_frame):
    """Безопасное обнаружение лиц с блокировкой и проверкой каскада"""
    if face_cascade is None:
        return []
    with face_lock:
        try:
            return face_cascade.detectMultiScale(
                gray_frame,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
        except cv2.error as e:
            log_message("error", f"OpenCV detectMultiScale error: {e}")
            return []
        except Exception as e:
            log_message("error", f"Ошибка распознавания: {e}")
            return []

def generate_frames():
    """Генерация видеопотока с распознаванием лиц и оптимизацией производительности"""
    global last_face_center
    
    # Параметры оптимизации
    SCALE_FACTOR = 0.5  # Масштабирование для ускорения распознавания
    DETECTION_INTERVAL = 3  # Распознавание каждые N кадров
    frame_counter = 0
    
    while True:
        try:
            frame = picam2.capture_array()
            if frame is None or frame.size == 0:
                time.sleep(0.1)
                continue
            
            # Автоматическое определение размера кадра
            frame_height, frame_width = frame.shape[:2]
            
            # Поворот кадра на 180 градусов
            frame = cv2.rotate(frame, cv2.ROTATE_180)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detected_face = None
            
            # Распознавание лиц (только если каскад загружен)
            if face_cascade is not None:
                # Оптимизация 1: Масштабирование для ускорения обработки
                small_gray = cv2.resize(gray, (0, 0), fx=SCALE_FACTOR, fy=SCALE_FACTOR)
                
                # Оптимизация 2: Распознавание не на каждом кадре
                if frame_counter % DETECTION_INTERVAL == 0:
                    faces = detect_faces(small_gray)
                    
                    for (x_small, y_small, w_small, h_small) in faces:
                        # Масштабируем координаты обратно к оригинальному размеру
                        x = int(x_small / SCALE_FACTOR)
                        y = int(y_small / SCALE_FACTOR)
                        w = int(w_small / SCALE_FACTOR)
                        h = int(h_small / SCALE_FACTOR)
                        
                        # Распознавание
                        name = "Неизвестный"
                        confidence = 100
                        
                        if recognizer is not None and len(names_dict) > 0:
                            try:
                                face_roi = gray[y:y+h, x:x+w]
                                label_id, confidence = recognizer.predict(face_roi)
                                
                                if confidence < 70 and label_id in names_dict:
                                    name = names_dict[label_id]
                                    color = (0, 255, 0)
                                    cv2.putText(frame, f"{name} ({int(100 - confidence)}%)",
                                              (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                                    # Индикация успешного распознавания
                                    led_blink(LED_GREEN, times=2, delay=0.15)
                                else:
                                    name = "Неизвестный"
                                    color = (0, 165, 255)
                                    cv2.putText(frame, name,
                                              (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                                    # Индикация неизвестного лица
                                    led_blink(LED_RED, times=1, delay=0.2)
                            except Exception as e:
                                log_message("error", f"Ошибка распознавания: {e}")
                        else:
                            color = (255, 0, 0)
                        
                        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                        
                        # Запоминаем первое лицо для слежения
                        if detected_face is None:
                            x_center = x + w // 2
                            y_center = y + h // 2
                            detected_face = (x_center, y_center, frame_width, frame_height)
                            
                            # Сохраняем координаты для авто-поведения
                            with auto_lock:
                                last_face_center = detected_face
                
                frame_counter += 1
            
            # Кодирование в JPEG с оптимизацией качества
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if not ret:
                continue
            
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        except Exception as e:
            log_message("error", f"generate_frames error: {e}")
            time.sleep(0.1)

# ==================== УПРАВЛЕНИЕ СЕРВОПРИВОДАМИ ====================
def set_servo_angle(channel, angle):
    """Установка угла сервопривода с проверкой диапазона"""
    if servos is None or channel >= len(servos):
        log_message("error", f"Серво {channel} недоступен")
        return False
    
    # Проверка диапазона
    if channel in SERVO_RANGES:
        min_a, max_a = SERVO_RANGES[channel]
        angle = max(min_a, min(max_a, angle))
    
    try:
        with servo_lock:
            servos[channel].angle = angle
            current_angles[channel] = angle
        return True
    except Exception as e:
        log_message("error", f"Ошибка установки угла серво {channel}: {e}")
        return False

# ==================== АВТО-ПОВЕДЕНИЕ (моргание + слежение) ====================
def auto_behavior_loop():
    """Поток автоматического поведения: моргание и слежение за лицом"""
    global assistant_active, last_face_center, assistant_listening
    
    blink_state = "idle"
    blink_start_time = 0
    next_blink_time = time.time() + random.uniform(6, 18)
    
    # Текущие плавные углы
    current_servo3_angle = NEUTRAL_POSITIONS[3]
    current_servo4_angle = NEUTRAL_POSITIONS[4]
    current_servo5_angle = NEUTRAL_POSITIONS[5]
    current_servo7_angle = NEUTRAL_POSITIONS[7]
    
    while assistant_active:
        now = time.time()
        
        # === МОРГАНИЕ ===
        if blink_state == "idle" and now >= next_blink_time:
            blink_state = "closing"
            blink_start_time = now
            blink_closing_duration = random.uniform(0.25, 0.40)
        
        elif blink_state == "closing":
            elapsed = now - blink_start_time
            t = min(elapsed / blink_closing_duration, 1.0)
            progress = 1.0 - (1.0 - t) ** 2
            angle1 = 30 + (71 - 30) * progress
            angle2 = 150 + (109 - 150) * progress
            set_servo_angle(1, int(angle1))
            set_servo_angle(2, int(angle2))
            
            if t >= 1.0:
                blink_state = "holding_closed"
                blink_start_time = now
                blink_hold_duration = random.uniform(0.15, 0.3)
        
        elif blink_state == "holding_closed":
            set_servo_angle(1, 71)
            set_servo_angle(2, 109)
            if now - blink_start_time >= blink_hold_duration:
                blink_state = "opening"
                blink_start_time = now
                blink_opening_duration = random.uniform(0.25, 0.40)
        
        elif blink_state == "opening":
            elapsed = now - blink_start_time
            t = min(elapsed / blink_opening_duration, 1.0)
            progress = t ** 2
            angle1 = 71 - (71 - 30) * progress
            angle2 = 109 - (109 - 150) * progress
            set_servo_angle(1, int(angle1))
            set_servo_angle(2, int(angle2))
            
            if t >= 1.0:
                set_servo_angle(1, 30)
                set_servo_angle(2, 150)
                blink_state = "idle"
                next_blink_time = now + random.uniform(6, 18)
        
        # === СЛЕЖЕНИЕ ЗА ЛИЦОМ ===
        face = None
        with auto_lock:
            face = last_face_center
        
        if face:
            x_center, y_center, w_frame, h_frame = face
            norm_x = x_center / w_frame
            norm_y = y_center / h_frame
            
            # Плавное движение глаз с адаптацией под разрешение
            target_eye_x = SERVO_RANGES[3][0] + (1 - norm_x) * (SERVO_RANGES[3][1] - SERVO_RANGES[3][0])
            target_eye_y = SERVO_RANGES[4][0] + (1 - norm_y) * (SERVO_RANGES[4][1] - SERVO_RANGES[4][0])
            
            current_servo3_angle += (target_eye_x - current_servo3_angle) * 0.25
            current_servo4_angle += (target_eye_y - current_servo4_angle) * 0.25
            
            current_servo3_angle = max(SERVO_RANGES[3][0], min(SERVO_RANGES[3][1], current_servo3_angle))
            current_servo4_angle = max(SERVO_RANGES[4][0], min(SERVO_RANGES[4][1], current_servo4_angle))
            
            # Движение головы только при крайних положениях
            need_head_x = norm_x < 0.4 or norm_x > 0.6
            need_head_y = norm_y < 0.3 or norm_y > 0.7
            
            target_head_x = SERVO_RANGES[7][0] + norm_x * (SERVO_RANGES[7][1] - SERVO_RANGES[7][0]) if need_head_x else NEUTRAL_POSITIONS[7]
            target_head_y = SERVO_RANGES[5][0] + (1 - norm_y) * (SERVO_RANGES[5][1] - SERVO_RANGES[5][0]) if need_head_y else NEUTRAL_POSITIONS[5]
            
            current_servo7_angle += (target_head_x - current_servo7_angle) * 0.04
            current_servo5_angle += (target_head_y - current_servo5_angle) * 0.04
            
            current_servo7_angle = max(SERVO_RANGES[7][0], min(SERVO_RANGES[7][1], current_servo7_angle))
            current_servo5_angle = max(SERVO_RANGES[5][0], min(SERVO_RANGES[5][1], current_servo5_angle))
            
            # Применение углов
            set_servo_angle(3, int(current_servo3_angle))
            set_servo_angle(4, int(current_servo4_angle))
            set_servo_angle(7, int(current_servo7_angle))
            set_servo_angle(5, int(current_servo5_angle))
        else:
            # Возврат в нейтральное положение
            neutral_eye_x = (SERVO_RANGES[3][0] + SERVO_RANGES[3][1]) // 2
            neutral_eye_y = (SERVO_RANGES[4][0] + SERVO_RANGES[4][1]) // 2
            neutral_head_x = (SERVO_RANGES[7][0] + SERVO_RANGES[7][1]) // 2
            neutral_head_y = (SERVO_RANGES[5][0] + SERVO_RANGES[5][1]) // 2
            
            current_servo3_angle += (neutral_eye_x - current_servo3_angle) * 0.25
            current_servo4_angle += (neutral_eye_y - current_servo4_angle) * 0.25
            current_servo7_angle += (neutral_head_x - current_servo7_angle) * 0.04
            current_servo5_angle += (neutral_head_y - current_servo5_angle) * 0.04
            
            set_servo_angle(3, int(current_servo3_angle))
            set_servo_angle(4, int(current_servo4_angle))
            set_servo_angle(7, int(current_servo7_angle))
            set_servo_angle(5, int(current_servo5_angle))
        
        time.sleep(0.02)

# ==================== ГОЛОСОВОЙ АССИСТЕНТ ====================
def play_audio_response(filename):

    audio_path = os.path.join("audio", f"{filename}.wav")
    
    if os.path.exists(audio_path):
        try:
            subprocess.run(['aplay', '-q', audio_path], check=True, timeout=12)
            log_message("debug", f"🔊 Воспроизведено: {filename}.wav")
            return True
        except Exception as e:
            log_message("error", f"[WAV ERROR] {e}")
            return False
    else:
        log_message("error", f"[MISSING] Файл не найден: {audio_path}")
        if os.path.exists("audio"):
            wav_files = sorted([f for f in os.listdir("audio") if f.lower().endswith('.wav')])
            if wav_files:
                examples = ', '.join([f.replace('.wav', '') for f in wav_files[:5]])
                log_message("debug", f"Доступные файлы: {examples} ... (всего {len(wav_files)})")
        return False

def record_audio(duration=5, filename="/tmp/voice_input.wav"):
    """Запись аудио с микрофона"""
    cmd = ['arecord', '-D', 'hw:3,0', '-f', 'S16_LE', '-r', '16000', '-c', '1',
           '-d', str(duration), '-t', 'wav', '-q', filename]
    try:
        subprocess.run(cmd, check=True, timeout=duration + 2)
        return filename
    except subprocess.CalledProcessError as e:
        log_message("error", f"[RECORD ERROR] Не удалось записать аудио: {e}")
        return None
    except Exception as e:
        log_message("error", f"[RECORD EXCEPTION] {e}")
        return None

def get_weather():
    """Получение погоды через wttr.in с поддержкой HTTPS и fallback"""
    try:
        # Основной запрос через HTTPS с простым текстовым форматом
        result = subprocess.run(
            [
                "curl", "-s", "--max-time", "5",
                "-H", "User-Agent: Mozilla/5.0",
                "https://wttr.in/Moscow?format=4&lang=ru"
            ],
            capture_output=True,
            text=True,
            timeout=6,
            encoding='utf-8'
        )
        
        if result.returncode != 0:
            log_message("warn", f"curl error (code {result.returncode})")
            return _get_offline_weather()
        
        raw_text = result.stdout.strip()
        log_message("debug", f"Погода (сырой ответ): '{raw_text[:100]}'")
        
        # Проверка на ошибку/редирект в ответе
        if "301 Moved" in raw_text or "404 Not Found" in raw_text or "<html" in raw_text.lower():
            log_message("warn", "Получен HTML вместо текста погоды")
            return _get_offline_weather()
        
        if not raw_text or len(raw_text) < 5:
            log_message("warn", "Пустой или слишком короткий ответ от wttr.in")
            return _get_offline_weather()
        
        # Очистка от спецсимволов, оставляем только буквы, цифры, знаки и пробелы
        clean_text = re.sub(r'[^\w\sа-яА-ЯёЁ+\-°,\.]', ' ', raw_text)
        clean_text = re.sub(r'\s+', ' ', clean_text).strip()
        
        if len(clean_text) < 8:  # Слишком короткий результат
            log_message("warn", f"Очистка дала слишком короткий текст: '{clean_text}'")
            return _get_offline_weather()
        
        # Форматируем для синтеза речи
        clean_text = clean_text.replace('Moscow', 'Москва').replace('°C', 'градусов')
        return f"Сейчас {clean_text}."
        
    except subprocess.TimeoutExpired:
        log_message("warn", "Таймаут запроса погоды")
        return _get_offline_weather()
    except Exception as e:
        log_message("error", f"Ошибка получения погоды: {e}")
        return _get_offline_weather()

def _get_offline_weather():
    """Офлайн-резерв с реалистичной погодой по сезону"""
    import random
    from datetime import datetime
    
    month = datetime.now().month
    seasons = {
        12: [(-10, -5), ["морозно", "солнечно", "ясно"]],
        1:  [(-12, -7), ["морозно", "пасмурно", "снежно"]],
        2:  [(-8, -3),  ["холодно", "облачно", "снежно"]],
        3:  [(-2, 3),   ["прохладно", "дождливо", "ветрено"]],
        4:  [(3, 10),   ["прохладно", "солнечно", "ветрено"]],
        5:  [(10, 18),  ["тепло", "солнечно", "ясно"]],
        6:  [(16, 24),  ["тепло", "солнечно", "жарко"]],
        7:  [(18, 26),  ["жарко", "солнечно", "пасмурно"]],
        8:  [(16, 24),  ["тепло", "облачно", "дождливо"]],
        9:  [(10, 16),  ["прохладно", "пасмурно", "дождливо"]],
        10: [(4, 10),   ["холодно", "ветрено", "солнечно"]],
        11: [(-2, 4),   ["холодно", "пасмурно", "дождливо"]]
    }
    
    temp_range, conditions = seasons.get(month, [(5, 15), ["пасмурно", "солнечно"]])
    temp = random.randint(*temp_range)
    condition = random.choice(conditions)
    
    return f"Сегодня {temp} градусов, {condition}."

def synthesize_tts(text, voice="artemiy"):
    """Генерация речи через RHVoice с защитой от некорректных входных данных"""
    # Защита от None и пустых строк
    if not text or not isinstance(text, str) or not text.strip():
        log_message("warn", f"[TTS] Получен пустой или некорректный текст: {repr(text)}")
        return None
    
    text = text.strip()
    
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name
        try:
            # Синтез речи
            result = subprocess.run(
                ["RHVoice-test", "-p", voice, "-o", wav_path],
                input=text,
                text=True,
                capture_output=True,
                timeout=12
            )
            if result.returncode != 0:
                log_message("error", f"[TTS] RHVoice error ({result.returncode}): {result.stderr}")
                return None
            
            # Воспроизведение
            subprocess.run(["aplay", "-q", wav_path], check=True, timeout=15)
            return wav_path
        except subprocess.TimeoutExpired:
            log_message("warn", "[TTS] Таймаут синтеза или воспроизведения")
            return None
        except Exception as e:
            log_message("error", f"[TTS] Исключение: {e}")
            return None
        finally:
            # Безопасное удаление временного файла
            try:
                if os.path.exists(wav_path):
                    os.unlink(wav_path)
            except Exception as e:
                log_message("error", f"[TTS] Ошибка удаления временного файла: {e}")

def assistant_loop():
    """Основной цикл голосового ассистента БЕЗ ключевой фразы 'Петя'"""
    global assistant_active, assistant_listening
    
    play_audio_response("ассистент_активен")
    time.sleep(1.5)
    play_audio_response("калибровка завершена_сознание стабилизировано")
    
    while assistant_active:
        # Индикация ожидания команды (пульсация зелёного)
        led_pulse(LED_GREEN, duration=5.0)
        
        # Запись аудио для команды
        audio_file = record_audio(duration=5)
        if not audio_file or not os.path.exists(audio_file):
            continue
        
        try:
            speech_recognizer = sr.Recognizer()
            with sr.AudioFile(audio_file) as source:
                audio = speech_recognizer.record(source)
                command_text = speech_recognizer.recognize_google(audio, language="ru-RU")
                log_message("debug", f" Распознана команда: '{command_text}'")
        except sr.UnknownValueError:
            log_message("warn", "Речь не распознана.")
            if os.path.exists(audio_file):
                os.remove(audio_file)
            continue
        except sr.RequestError as e:
            log_message("error", f"Ошибка Google API: {e}")
            if os.path.exists(audio_file):
                os.remove(audio_file)
            continue
        except Exception as e:
            log_message("error", f"Ошибка распознавания команды: {e}")
            if os.path.exists(audio_file):
                os.remove(audio_file)
            continue
        
        if os.path.exists(audio_file):
            os.remove(audio_file)
        
        if not command_text or not command_text.strip():
            log_message("warn", "Пустая команда")
            continue
        
        cmd = command_text.lower().strip()
        should_exit = False
        
        # === ПРИЩУРИВАНИЕ ГЛАЗА ПРИ ЛЮБОЙ РАСПОЗНАННОЙ КОМАНДЕ ===
        set_servo_angle(0, 60)  # Прищуриваем глаз (серво 0)
        time.sleep(0.25)
        set_servo_angle(0, 180)  # Возвращаем глаз в открытое состояние
        
        # Обработка команд (ТОЛЬКО ИМЕНА ФАЙЛОВ!)
        if any(w in cmd for w in ["привет", "здравствуй", "хай", "здравствуйте", "приветствую"]):
            play_audio_response("привет_я_циклопус_рад_тебя_видеть")
        
        elif "погод" in cmd or "температура" in cmd or "градус" in cmd:
            weather = get_weather()
            synthesize_tts(weather)
        
        elif "глаза вверх" in cmd:
            set_servo_angle(4, 70)
            play_audio_response("глаза_вверх")
        
        elif "стоп" in cmd or "выход" in cmd or "пока" in cmd or "закончить" in cmd or "остановись" in cmd:
            should_exit = True
            play_audio_response("завершение_сессии_всего_доброго")
        
        elif "спасибо" in cmd or "благодарю" in cmd:
            play_audio_response("конечно")
        
        elif "как дела" in cmd or "как ты" in cmd:
            play_audio_response("вижу_вас_чётко")
        
        elif "анекдот" in cmd or "шутка" in cmd or "рассмеши" in cmd or "смешно" in cmd:
            # Случайный выбор из доступных шуток
            available_jokes = [
                    "прикол_логи",
                    "прикол_а_вообще_говоря",
                    "прикол_не_прячься",
                    "Прикол_Про_Raspberry_Pi"
            ]
            # Фильтруем существующие файлы
            available_jokes = [
                joke for joke in available_jokes 
                if os.path.exists(os.path.join("audio", f"{joke}.wav"))
            ]
            if available_jokes:
                selected = random.choice(available_jokes)
                log_message("info", f" Выбрана шутка: {selected}")
                play_audio_response(selected)
                # Эмоциональная реакция
                set_servo_angle(0, 60)
                time.sleep(0.3)
                set_servo_angle(0, 180)
            else:
                play_audio_response("Пум-пум-пуууум")
                #synthesize_tts("У меня закончились шутки. Расскажи мне анекдот!")
        
        else:
            play_audio_response("я_не_могу_это_выполнить")
            log_message("info", f"Неизвестная команда: '{cmd}'")
        
        if should_exit:
            break
    
    with assistant_lock:
        assistant_active = False
    
    # Возврат серв в нейтральное положение при завершении
    set_servo_angle(3, 84)  # глаз по X — центр
    set_servo_angle(4, 93)  # глаз по Y — центр
    set_servo_angle(5, 80)  # голова по Y — центр
    set_servo_angle(7, 105) # голова по X — центр
    set_servo_angle(0, 180) # ГЛАЗ ОТКРЫТ
    set_servo_angle(1, 71)  # ВЕРХНЕЕ ВЕКО ЗАКРЫТО
    set_servo_angle(2, 109) # НИЖНЕЕ ВЕКО ЗАКРЫТО
    
    log_message("info", "Ассистент остановлен. Веки закрыты.")

# ==================== ЭНДПОИНТЫ ====================
@app.route('/video_feed')
def video_feed():
    """Видеопоток"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/log_stream')
def log_stream():
    """Поток логов через Server-Sent Events"""
    def generate():
        while True:
            try:
                log_entry = log_queue.get(timeout=1)
                yield f"data: {json.dumps(log_entry)}\n\n"
            except Empty:
                yield "data: {\"keepalive\": true}\n\n"
            except GeneratorExit:
                break
    
    return Response(generate(),
                    mimetype='text/event-stream',
                    headers={
                        'Cache-Control': 'no-cache',
                        'Connection': 'keep-alive',
                        'X-Accel-Buffering': 'no'
                    })

@app.route('/set_angle', methods=['POST'])
def set_angle():
    """Установка угла сервопривода"""
    try:
        data = request.get_json(force=True)
        channel = int(data['channel'])
        angle = int(data['angle'])
        
        if channel not in SERVO_RANGES:
            return jsonify({"status": "error", "msg": f"Недопустимый канал {channel}"}), 400
        
        min_a, max_a = SERVO_RANGES[channel]
        if not (min_a <= angle <= max_a):
            return jsonify({"status": "error", "msg": f"Угол вне диапазона [{min_a}, {max_a}]"}), 400
        
        success = set_servo_angle(channel, angle)
        if success:
            return jsonify({"status": "ok", "channel": channel, "angle": angle})
        else:
            return jsonify({"status": "error", "msg": "Ошибка установки угла"}), 500
    except Exception as e:
        log_message("error", f"set_angle error: {e}")
        return jsonify({"status": "error", "msg": str(e)}), 500

@app.route('/set_pair', methods=['POST'])
def set_pair():
    """Установка противофазных серв 1 и 2"""
    try:
        data = request.get_json(force=True)
        value = int(data['value'])
        x = int(value * 41 / 100)
        angle1 = 30 + x
        angle2 = 150 - x
        set_servo_angle(1, angle1)
        set_servo_angle(2, angle2)
        return jsonify({"status": "ok", "angles": [angle1, angle2]})
    except Exception as e:
        log_message("error", f"set_pair error: {e}")
        return jsonify({"status": "error", "msg": str(e)}), 500

@app.route('/get_audio_status', methods=['GET'])
def get_audio_status():
    """Получение статуса аудио"""
    try:
        vol_out = subprocess.run(['amixer', '-c', '3', 'get', 'Speaker'],
                               capture_output=True, text=True, timeout=2).stdout
        vol_match = re.search(r'\[(\d+)%\]', vol_out)
        volume = int(vol_match.group(1)) if vol_match else current_volume
        
        mic_out = subprocess.run(['amixer', '-c', '3', 'get', 'Mic'],
                               capture_output=True, text=True, timeout=2).stdout
        mic_muted_local = 'off' in mic_out or '[0%' in mic_out
        
        return jsonify({
            "status": "ok",
            "volume": volume,
            "mic_muted": mic_muted_local
        })
    except Exception as e:
        log_message("error", f"get_audio_status error: {e}")
        return jsonify({"status": "error", "msg": str(e)}), 500

@app.route('/set_volume', methods=['POST'])
def set_volume_endpoint():
    """Установка громкости"""
    try:
        data = request.get_json(force=True)
        volume = int(data['volume'])
        volume = max(0, min(100, volume))
        subprocess.run(['amixer', '-c', '3', 'set', 'Speaker', f'{volume}%'],
                     check=True, timeout=2)
        global current_volume
        current_volume = volume
        return jsonify({"status": "ok", "volume": volume})
    except Exception as e:
        log_message("error", f"set_volume error: {e}")
        return jsonify({"status": "error", "msg": str(e)}), 500

@app.route('/toggle_mic', methods=['POST'])
def toggle_mic_endpoint():
    """Переключение микрофона"""
    global mic_muted, mic_volume_before_mute
    try:
        data = request.get_json(force=True)
        mute = bool(data.get('mute', not mic_muted))
        
        if not mute:
            mic_out = subprocess.run(['amixer', '-c', '3', 'get', 'Mic'],
                                   capture_output=True, text=True, timeout=2).stdout
            vol_match = re.search(r'\[(\d+)%\]', mic_out)
            if vol_match:
                mic_volume_before_mute = int(vol_match.group(1))
            else:
                mic_volume_before_mute = 70
        
        target_volume = 0 if mute else mic_volume_before_mute
        subprocess.run(
            ['amixer', '-c', '3', 'set', 'Mic', f'{target_volume}%'],
            check=True, timeout=2
        )
        mic_muted = mute
        
        return jsonify({
            "status": "ok",
            "mic_muted": mic_muted
        })
    except Exception as e:
        log_message("error", f"toggle_mic error: {e}")
        return jsonify({"status": "error", "msg": str(e)}), 500

@app.route('/toggle_assistant_mode', methods=['POST'])
def toggle_assistant_mode():
    """Переключение режима ассистента с аудио-обратной связью"""
    global assistant_active
    try:
        with assistant_lock:
            was_active = assistant_active
            assistant_active = not assistant_active
            
            if assistant_active:
                # Включение режима — открываем веки и запускаем ассистента
                set_servo_angle(0, 180)  # Глаз открыт
                set_servo_angle(1, 30)   # ВЕРХНЕЕ ВЕКО ОТКРЫТО
                set_servo_angle(2, 150)  # НИЖНЕЕ ВЕКО ОТКРЫТО
                
                # Запуск в отдельных потоках
                threading.Thread(target=auto_behavior_loop, daemon=True).start()
                threading.Thread(target=assistant_loop, daemon=True).start()
                
                # Аудио-приветствие (ИСПОЛЬЗУЕМ ИМЯ ФАЙЛА, НЕ ФРАЗУ!)
                def play_welcome():
                    time.sleep(0.5)
                    play_audio_response("привет_я_циклопус_готов_к_работе")
                
                threading.Thread(target=play_welcome, daemon=True).start()
                
                log_message("info", "✅ Режим ассистента ВКЛЮЧЕН (ожидание команды без 'Петя')")
                return jsonify({"status": "ok", "mode": "on"})
            else:
                # Остановка режима — закрываем веки
                if was_active:
                    # Аудио прощания (ИМЯ ФАЙЛА!)
                    threading.Thread(
                        target=lambda: play_audio_response("завершение_сессии_всего_доброго"),
                        daemon=True
                    ).start()
                    time.sleep(0.4)
                
                # Возврат серв в нейтральное положение + закрытие век
                set_servo_angle(3, 84)
                set_servo_angle(4, 93)
                set_servo_angle(5, 80)
                set_servo_angle(7, 105)
                set_servo_angle(0, 180) # Глаз открыт
                set_servo_angle(1, 71)  # ВЕРХНЕЕ ВЕКО ЗАКРЫТО
                set_servo_angle(2, 109) # НИЖНЕЕ ВЕКО ЗАКРЫТО
                
                log_message("info", "Режим ассистента ВЫКЛЮЧЕН. Веки закрыты.")
                return jsonify({"status": "ok", "mode": "off"})
    except Exception as e:
        log_message("error", f"toggle_assistant_mode error: {e}")
        return jsonify({"status": "error", "msg": str(e)}), 500

@app.route('/capture_face', methods=['POST'])
def capture_face():
    """Сохраняет текущее распознанное лицо в обучающую выборку"""
    try:
        if face_cascade is None:
            return jsonify({"status": "error", "msg": "Каскад Хаара не загружен. Распознавание невозможно."}), 400
        
        data = request.get_json(force=True)
        person_name = data.get('name', '').strip()
        if not person_name:
            return jsonify({"status": "error", "msg": "Имя не указано"}), 400
        
        # Индикация режима захвата
        led_training_active()
        
        frame = picam2.capture_array()
        frame = cv2.rotate(frame, cv2.ROTATE_180)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray)
        
        if len(faces) != 1:
            return jsonify({
                "status": "error",
                "msg": f"Лицо не найдено или найдено {len(faces)}" if faces else "Лицо не найдено"
            }), 400
        
        x, y, w, h = faces[0]
        face_roi = frame[y:y+h, x:x+w]
        
        save_dir = os.path.join("faces", person_name)
        os.makedirs(save_dir, exist_ok=True)
        
        counter = len([f for f in os.listdir(save_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]) + 1
        filename = os.path.join(save_dir, f"{counter}.jpg")
        cv2.imwrite(filename, face_roi)
        
        log_message("info", f"Сохранено лицо: {filename}")
        
        # Возврат в исходное состояние через 1 сек
        threading.Timer(1.0, lambda: led_ready() if recognizer else led_off(LED_GREEN)).start()
        
        return jsonify({"status": "ok", "saved": filename, "count": counter})
    except Exception as e:
        log_message("error", f"capture_face error: {e}")
        return jsonify({"status": "error", "msg": str(e)}), 500

@app.route('/train_model', methods=['POST'])
def train_model():
    """Запускает обучение модели на собранных данных"""
    try:
        log_message("info", "Начинаю обучение модели...")
        led_blink(LED_RED, times=5, delay=0.1)  # Индикация начала обучения
        
        if not os.path.exists("faces") or not os.listdir("faces"):
            return jsonify({"status": "error", "msg": "Папка 'faces' пуста или не существует"}), 400
        
        faces = []
        labels = []
        names = {}
        label_id = 0
        
        for person_name in os.listdir("faces"):
            person_path = os.path.join("faces", person_name)
            if not os.path.isdir(person_path):
                continue
            
            names[label_id] = person_name
            log_message("info", f"Обработка: {person_name}")
            img_count = 0
            
            for img_name in os.listdir(person_path):
                if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                
                img_path = os.path.join(person_path, img_name)
                img = cv2.imread(img_path)
                if img is None:
                    log_message("warn", f"Не удалось загрузить: {img_path}")
                    continue
                
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                local_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
                if local_cascade.empty():
                    log_message("error", "Не удалось загрузить каскад для обучения")
                    continue
                
                face_rects = local_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
                if len(face_rects) == 1:
                    x, y, w, h = face_rects[0]
                    face_roi = gray[y:y+h, x:x+w]
                    faces.append(face_roi)
                    labels.append(label_id)
                    img_count += 1
            
            log_message("info", f" -> собрано {img_count} лиц")
            label_id += 1
        
        if len(faces) == 0:
            return jsonify({"status": "error", "msg": "Нет данных для обучения"}), 400
        
        log_message("info", f"Собрано {len(faces)} лиц для {len(names)} человек")
        
        # Индикация процесса обучения (оба светодиода мигают)
        def blink_during_training():
            for _ in range(15):
                try:
                    GPIO.output(LED_RED, GPIO.HIGH)
                    GPIO.output(LED_GREEN, GPIO.HIGH)
                    time.sleep(0.1)
                    GPIO.output(LED_RED, GPIO.LOW)
                    GPIO.output(LED_GREEN, GPIO.LOW)
                    time.sleep(0.1)
                except:
                    break
        
        threading.Thread(target=blink_during_training, daemon=True).start()
        
        recognizer_local = cv2.face.LBPHFaceRecognizer_create()
        recognizer_local.train(faces, np.array(labels))
        recognizer_local.save("face_model.yml")
        np.save("names.npy", names)
        
        # Перезагрузка модели
        load_face_model()
        
        log_message("info", "Модель успешно обучена!")
        led_training_complete()  # ✅ Индикация успешного завершения
        
        return jsonify({
            "status": "ok",
            "msg": "Модель обучена",
            "persons": list(names.values()),
            "total_faces": len(faces)
        })
    except Exception as e:
        log_message("error", f"train_model error: {e}")
        import traceback
        log_message("error", traceback.format_exc())
        led_error()  # 🔴 Индикация ошибки
        return jsonify({"status": "error", "msg": str(e)}), 500

@app.route('/get_training_status', methods=['GET'])
def get_training_status():
    """Возвращает информацию о текущих данных для обучения"""
    try:
        status = {}
        total_faces = 0
        
        if os.path.exists("faces"):
            for person_name in os.listdir("faces"):
                person_path = os.path.join("faces", person_name)
                if os.path.isdir(person_path):
                    count = len([f for f in os.listdir(person_path)
                               if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                    status[person_name] = count
                    total_faces += count
        
        model_exists = os.path.exists("face_model.yml") and os.path.exists("names.npy")
        
        return jsonify({
            "status": "ok",
            "persons": status,
            "total_faces": total_faces,
            "model_exists": model_exists
        })
    except Exception as e:
        log_message("error", f"get_training_status error: {e}")
        return jsonify({"status": "error", "msg": str(e)}), 500

# ==================== НОВЫЕ ЭНДПОИНТЫ ДЛЯ УДАЛЕНИЯ ЛИЦ ====================
@app.route('/delete_person', methods=['POST'])
def delete_person():
    """Удаление человека из обучающей выборки"""
    try:
        data = request.get_json(force=True)
        person_name = data.get('name', '').strip()
        if not person_name:
            return jsonify({"status": "error", "msg": "Имя не указано"}), 400
        
        person_path = os.path.join("faces", person_name)
        if not os.path.exists(person_path):
            return jsonify({"status": "error", "msg": f"Человек '{person_name}' не найден"}), 404
        
        # Потокобезопасное удаление
        with face_lock:
            import shutil
            shutil.rmtree(person_path)
            log_message("info", f"Удалён человек: {person_name}")
            
            # Перезагрузка модели
            load_face_model()
        
        # Индикация удаления
        led_blink(LED_RED, times=2, delay=0.2)
        
        return jsonify({
            "status": "ok",
            "msg": f"Человек '{person_name}' удалён",
            "name": person_name
        })
    except Exception as e:
        log_message("error", f"delete_person error: {e}")
        led_error()
        return jsonify({"status": "error", "msg": str(e)}), 500

@app.route('/delete_all_faces', methods=['POST'])
def delete_all_faces():
    """Полная очистка обучающей выборки"""
    try:
        faces_dir = "faces"
        if os.path.exists(faces_dir):
            import shutil
            shutil.rmtree(faces_dir)
            os.makedirs(faces_dir)
            log_message("warn", "ВСЕ лица удалены из обучающей выборки")
        
        # Сброс модели
        global recognizer, names_dict
        with face_lock:
            recognizer = None
            names_dict = {}
        
        # Индикация полной очистки
        led_blink(LED_RED, times=5, delay=0.15)
        time.sleep(1.0)
        led_off(LED_GREEN)  # Модель не обучена
        
        # Сброс позиций глаз при полной очистке
        set_servo_angle(3, 84)
        set_servo_angle(4, 93)
        
        return jsonify({"status": "ok", "msg": "Все лица удалены"})
    except Exception as e:
        log_message("error", f"delete_all_faces error: {e}")
        led_error()
        return jsonify({"status": "error", "msg": str(e)}), 500

# ==================== КОРРЕКТНОЕ ЗАВЕРШЕНИЕ СЕРВОПРИВОДОВ ====================
def signal_handler(sig, frame):
    """Обработчик сигнала завершения"""
    log_message("info", "Завершение работы...")
    
    # Установка серв в положение "сна" — веки закрыты, глаз открыт
    if servos:
        log_message("info", "Установка сервоприводов в положение покоя...")
        try:
            servos[0].angle = 180  # Глаз открыт
            servos[1].angle = 71   # Верхнее веко закрыто
            servos[2].angle = 109  # Нижнее веко закрыто
            servos[3].angle = 84   # Глаз по X — центр
            servos[4].angle = 93   # Глаз по Y — центр
            servos[5].angle = 80   # Голова по Y — центр
            servos[7].angle = 105  # Голова по X — центр
            log_message("info", "Веки закрыты для завершения работы")
        except Exception as e:
            log_message("error", f"Ошибка установки серв при завершении: {e}")
        time.sleep(1.0)  # Дать время на перемещение
    
    # Остановка камеры
    if 'picam2' in globals() and picam2:
        picam2.stop()
    
    # Очистка GPIO
    cleanup_gpio()
    
    log_message("info", "Работа завершена. До свидания!")
    sys.exit(0)

# ==================== ГЛАВНАЯ СТРАНИЦА ====================
@app.route('/')
def index():
    html_content = r'''<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CYCLOPUS</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            background: #f5f5f5;
            margin: 0;
            padding: 10px;
        }
        .container {
            max-width: 1600px;
            margin: 0 auto;
        }
        h1 {
            text-align: center;
            color: #333;
            margin: 0 0 15px 0;
            font-size: 28px;
        }
        /* Основной макет: видео слева, панель справа */
        .main-layout {
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 15px;
        }
        /* Видеопоток */
        .video-section {
            background: white;
            padding: 12px;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
        #video {
            width: 100%;
            border: 2px solid #333;
            border-radius: 6px;
            display: block;
        }
        /* Правая панель с вкладками */
        .right-panel {
            background: white;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            display: flex;
            flex-direction: column;
            gap: 10px;
            max-height: calc(100vh - 120px);  /* Увеличена высота */
			overflow-y: auto;
            height: 100%;
        }
        /* Кнопка ассистента */
        #mode-btn {
            padding: 15px 20px;
            width: 100%;
            font-size: 16px;
            font-weight: bold;
            background: #28a745;
            color: white;
            border: none;
            border-radius: 4px;
            cursor: pointer;
            transition: all 0.3s;
        }
        #mode-btn.active {
            background: #dc3545;
        }
        /* Вкладки */
        .tabs {
            display: flex;
            gap: 2px;
            background: #f0f0f0;
            border-radius: 4px 4px 0 0;
            overflow: hidden;
        }
        .tab-btn {
            padding: 10px 12px;
            background: #e0e0e0;
            border: none;
            border: none;
            cursor: pointer;
            font-weight: bold;
            font-size: 13px;
            flex: 1;
            transition: all 0.3s;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .tab-btn.active {
            background: #007acc;
            color: white;
        }
        /* Содержимое вкладок */
        .tab-content {
            display: none;
            padding: 15px;
            flex: 1;
            overflow-y: auto;
        }
        .tab-content.active {
            display: block;
        }
        h2 {
            color: #333;
            margin: 0 0 10px 0;
            font-size: 18px;
            border-bottom: 2px solid #007acc;
            padding-bottom: 6px;
        }
        /* Логи */
		.log-section {
			margin-top: 15px;
		}
		#log {
			height: 600px;  /* Увеличена высота до уровня видеопотока */
			overflow-y: auto;
			white-space: pre-wrap;
			line-height: 1.4;
			background: white;
			border: 1px solid #ccc;
			padding: 10px;
			border-radius: 4px;
			font-family: monospace;
			font-size: 12px;
			margin-top: 10px;
		}
		.log-entry {
			margin: 4px 0;
			padding: 2px 0;
		}
		.log-info { color: #007acc; }
		.log-warn { color: #d79b00; }
		.log-error { color: #e51400; }
		.log-debug { color: #008000; }
		.time {
			opacity: 0.7;
			margin-right: 8px;
			font-weight: bold;
		}
        /* Обучение */
        .training-panel {
            display: flex;
            flex-direction: column;
            gap: 10px;
        }
        .training-info label {
            display: block;
            margin-bottom: 6px;
            font-weight: bold;
            font-size: 13px;
        }
        #person_name {
            width: 100%;
            padding: 8px;
            font-size: 14px;
            border: 2px solid #ccc;
            border-radius: 4px;
        }
        .train-btn {
            width: 100%;
            padding: 10px;
            font-size: 14px;
            font-weight: bold;
            border: none;
            border-radius: 4px;
            cursor: pointer;
            margin: 4px 0;
            transition: all 0.3s;
        }
        .btn-capture {
            background: #007acc;
            color: white;
        }
        .btn-train {
            background: #28a745;
            color: white;
        }
        .btn-delete {
            background: #dc3545;
            color: white;
            padding: 5px 10px;
            font-size: 12px;
            border-radius: 4px;
            border: none;
            cursor: pointer;
            transition: all 0.2s;
        }
        .btn-delete:hover {
            background: #c82333;
            transform: scale(1.05);
        }
        .btn-delete-all {
            background: #6c757d;
            color: white;
            width: 100%;
            padding: 10px;
            margin-top: 5px;
        }
        .btn-delete-all:hover {
            background: #5a6268;
        }
        .person-entry {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 6px 10px;
            background: #f8f9fa;
            border-radius: 4px;
            margin-bottom: 6px;
            border-left: 3px solid #007acc;
            font-size: 13px;
        }
        #training_status {
            margin-top: 15px;
            padding: 10px;
            background: #f8f9fa;
            border-radius: 4px;
            font-size: 13px;
            line-height: 1.5;
        }
        #training_status strong {
            color: #333;
        }
        /* Управление сервоприводами */
        .servo-grid {
            display: grid;
            grid-template-columns: 1fr;
            gap: 12px;
        }
        .servo {
            background: #f8f9fa;
            padding: 10px;
            border-radius: 6px;
            border: 1px solid #ddd;
        }
        .servo label {
            display: block;
            margin-bottom: 6px;
            font-weight: bold;
            font-size: 13px;
            color: #333;
        }
        .control {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        input[type=range] {
            flex: 1;
            height: 28px;
        }
        .info {
            width: 60px;
            font-size: 13px;
            color: #555;
            text-align: right;
            font-weight: bold;
        }
        /* Аудио */
        .audio-controls {
            display: flex;
            flex-direction: column;
            gap: 15px;
        }
        .audio-control {
            background: #f8f9fa;
            padding: 12px;
            border-radius: 6px;
            border: 1px solid #ddd;
        }
        .audio-control label {
            display: block;
            margin-bottom: 8px;
            font-weight: bold;
            font-size: 14px;
            color: #333;
        }
        .mic-control button {
            width: 100%;
            padding: 10px;
            font-size: 14px;
            font-weight: bold;
            background: #007acc;
            color: white;
            border: none;
            border-radius: 4px;
            cursor: pointer;
            transition: all 0.3s;
        }
        .mic-control button.muted {
            background: #dc3545;
        }
        .mic-control button:hover {
            opacity: 0.9;
        }
        /* Скролл для правой панели */
        .right-panel {
            max-height: calc(100vh - 100px);
            overflow-y: auto;
        }
        /* Адаптивность */
        @media (max-width: 1100px) {
            .main-layout {
                grid-template-columns: 1fr;
            }
            .right-panel {
                max-height: none;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>CYCLOPUS</h1>
        
        <!-- Основной макет -->
        <div class="main-layout">
            <!-- Видеопоток слева -->
            <div class="video-section">
                <h2>Видеопоток</h2>
                <img id="video" src="/video_feed" alt="Video Feed">
            </div>
            
            <!-- Правая панель с вкладками -->
            <div class="right-panel">
                <button id="mode-btn" onclick="toggleMode()">▶ Начать работу ассистента</button>
                
                <!-- Вкладки -->
                <div class="tabs">
                    <button class="tab-btn active" onclick="openTab('logs')"> Логи</button>
                    <button class="tab-btn" onclick="openTab('training')"> Обучение</button>
                    <button class="tab-btn" onclick="openTab('servos')">⚙️ Серво</button>
                    <button class="tab-btn" onclick="openTab('audio')">🔊 Аудио</button>
                </div>
                
                <!-- Логи -->
                <div id="logs" class="tab-content active">
                    <h2>Логи системы</h2>
                    <div id="log"></div>
                </div>
                
                <!-- Обучение -->
                <div id="training" class="tab-content">
                    <h2>Обучение</h2>
                    <div class="training-panel">
                        <div class="training-info">
                            <label>Имя:</label>
                            <input type="text" id="person_name" placeholder="Введите имя"
                                   onkeypress="if(event.key==='Enter') captureFace()">
                        </div>
                        <button class="train-btn btn-capture" onclick="captureFace()"> Сохранить</button>
                        <button class="train-btn btn-train" onclick="trainModel()"> Обучить</button>
                        <button class="train-btn btn-delete-all" onclick="deleteAllFaces()">️ Очистить всё</button>
                        <div id="training_status">
                            <strong>Статус:</strong><br><br>
                            Загрузка...
                        </div>
                    </div>
                </div>
                
                <!-- Сервоприводы -->
                <div id="servos" class="tab-content">
                    <h2>⚙️ Сервоприводы</h2>
                    <div class="servo-grid">
                        <div class="servo">
                            <label>Серво 0</label>
                            <div class="control">
                                <input type="range" min="0" max="180" value="90" id="slider0" oninput="setAngle(0)">
                                <span class="info" id="angle0">90°</span>
                            </div>
                        </div>
                        <div class="servo">
                            <label>Серво 1+2</label>
                            <div class="control">
                                <input type="range" min="0" max="100" value="50" id="slider_pair" oninput="setPair(this.value)">
                                <span class="info" id="info_pair">50° / 130°</span>
                            </div>
                        </div>
                        <div class="servo">
                            <label>Серво 3</label>
                            <div class="control">
                                <input type="range" min="37" max="131" value="84" id="slider3" oninput="setAngle(3)">
                                <span class="info" id="angle3">84°</span>
                            </div>
                        </div>
                        <div class="servo">
                            <label>Серво 4</label>
                            <div class="control">
                                <input type="range" min="36" max="150" value="93" id="slider4" oninput="setAngle(4)">
                                <span class="info" id="angle4">93°</span>
                            </div>
                        </div>
                        <div class="servo">
                            <label>Серво 5</label>
                            <div class="control">
                                <input type="range" min="50" max="110" value="80" id="slider5" oninput="setAngle(5)">
                                <span class="info" id="angle5">80°</span>
                            </div>
                        </div>
                        <div class="servo">
                            <label>Серво 6</label>
                            <div class="control">
                                <input type="range" min="50" max="130" value="90" id="slider6" oninput="setAngle(6)">
                                <span class="info" id="angle6">90°</span>
                            </div>
                        </div>
                        <div class="servo">
                            <label>Серво 7</label>
                            <div class="control">
                                <input type="range" min="99" max="112" value="105" id="slider7" oninput="setAngle(7)">
                                <span class="info" id="angle7">105°</span>
                            </div>
                        </div>
                        <div class="servo">
                            <label>Серво 8</label>
                            <div class="control">
                                <input type="range" min="50" max="140" value="95" id="slider8" oninput="setAngle(8)">
                                <span class="info" id="angle8">95°</span>
                            </div>
                        </div>
                    </div>
                </div>
                
                <!-- Аудио -->
                <div id="audio" class="tab-content">
                    <h2>🔊 Аудио</h2>
                    <div class="audio-controls">
                        <div class="audio-control">
                            <label>🔈 Громкость</label>
                            <div class="control">
                                <input type="range" min="0" max="100" value="50" id="volume_slider" oninput="setVolume(this.value)">
                                <span class="info" id="volume_value">50%</span>
                            </div>
                        </div>
                        <div class="audio-control mic-control">
                            <label>Микрофон</label>
                            <button id="mic_toggle" onclick="toggleMic()">Выключить</button>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        function openTab(tabName) {
            document.querySelectorAll('.tab-content').forEach(tab => tab.classList.remove('active'));
            document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
            document.getElementById(tabName).classList.add('active');
            event.target.classList.add('active');
            if (tabName === 'training') updateTrainingStatus();
        }
        
        const logDiv = document.getElementById('log');
        const eventSource = new EventSource('/log_stream');
        
        eventSource.onmessage = function(e) {
            if (!e.data || e.data.trim() === '') return;
            try {
                const entry = JSON.parse(e.data);
                if (entry.error || entry.keepalive) return;
                if (!entry.level || !entry.message) return;
                const div = document.createElement('div');
                div.className = 'log-entry log-' + entry.level.toLowerCase();
                div.innerHTML = '<span class="time">[' + entry.time + '] </span>' +
                    '<b>[' + entry.level + '] </b> ' +
                    entry.message.replace(/</g, '&lt;').replace(/>/g, '&gt;');
                logDiv.appendChild(div);
                logDiv.scrollTop = logDiv.scrollHeight;
            } catch (err) {}
        };
        
        eventSource.onerror = function(err) {
            console.error("EventSource error:", err);
            setTimeout(() => { eventSource.close(); window.location.reload(); }, 5000);
        };
        
        async function toggleMode() {
            const btn = document.getElementById('mode-btn');
            const res = await fetch('/toggle_assistant_mode', { method: 'POST' });
            const data = await res.json();
            
            if (data.status === 'ok') {
                if (data.mode === 'on') {
                    btn.classList.add('active');
                    btn.textContent = '⏹ Остановить ассистента';
                } else {
                    btn.classList.remove('active');
                    btn.textContent = '▶ Начать работу ассистента';
                }
            } 
        }
        
        async function setAngle(channel) {
            const slider = document.getElementById('slider' + channel);
            const angle = parseInt(slider.value);
            document.getElementById('angle' + channel).textContent = angle + '°';
            await fetch('/set_angle', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({channel: channel, angle: angle})
            });
        }
        
        async function setPair(value) {
            const res = await fetch('/set_pair', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({value: parseInt(value)})
            });
            const data = await res.json();
            if (data.angles) {
                document.getElementById('info_pair').textContent = data.angles[0] + '° / ' + data.angles[1] + '°';
            }
        }
        
        async function initAudio() {
            try {
                const res = await fetch('/get_audio_status');
                const data = await res.json();
                if (data.volume !== undefined) {
                    document.getElementById('volume_slider').value = data.volume;
                    document.getElementById('volume_value').textContent = data.volume + '%';
                }
                updateMicButton(data.mic_muted);
            } catch (err) {
                console.error("Init audio error:", err);
            }
        }
        
        function updateMicButton(muted) {
            const btn = document.getElementById('mic_toggle');
            btn.textContent = muted ? 'Включить' : 'Выключить';
            btn.classList.toggle('muted', muted);
        }
        
        async function setVolume(value) {
            document.getElementById('volume_value').textContent = value + '%';
            await fetch('/set_volume', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({volume: parseInt(value)})
            });
        }
        
        async function toggleMic() {
            const btn = document.getElementById('mic_toggle');
            const currentlyMuted = btn.textContent === 'Включить';
            const newMuted = !currentlyMuted;
            try {
                const res = await fetch('/toggle_mic', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({mute: newMuted})
                });
                const data = await res.json();
                if (data.status === 'ok') {
                    updateMicButton(newMuted);
                } else {
                    alert('Ошибка при переключении микрофона');
                }
            } catch (err) {
                console.error("Toggle mic error:", err);
                alert('Не удалось переключить микрофон');
            }
        }
        
        async function captureFace() {
            const name = document.getElementById('person_name').value.trim();
            if (!name) {
                alert('Введите имя!');
                return;
            }
            try {
                const res = await fetch('/capture_face', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({name: name})
                });
                const data = await res.json();
                if (data.status === 'ok') {
                    alert('✅ Лицо сохранено!\nФайл: ' + data.saved + '\nВсего: ' + data.count + ' фото');
                    updateTrainingStatus();
                } else {
                    alert('❌ Ошибка: ' + data.msg);
                }
            } catch (err) {
                console.error("Capture error:", err);
                alert('Ошибка при сохранении лица');
            }
        }
        
        async function trainModel() {
            if (!confirm('Начать обучение модели? Это может занять несколько секунд.')) {
                return;
            }
            try {
                const res = await fetch('/train_model', {method: 'POST'});
                const data = await res.json();
                if (data.status === 'ok') {
                    alert('✅ Модель обучена!\nЛюдей: ' + data.persons.length + '\nЛиц всего: ' + data.total_faces);
                    updateTrainingStatus();
                } else {
                    alert('❌ Ошибка: ' + data.msg);
                }
            } catch (err) {
                console.error("Train error:", err);
                alert('Ошибка при обучении модели');
            }
        }
        
        async function deletePerson(name) {
            if (!confirm('Удалить все фото для "' + name + '"? Это действие нельзя отменить!')) return;
            
            try {
                const res = await fetch('/delete_person', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({name: name})
                });
                const data = await res.json();
                
                if (data.status === 'ok') {
                    alert('✅ ' + data.msg);
                    updateTrainingStatus();
                    if (data.name) {
                        fetch('/set_angle', {
                            method: 'POST',
                            headers: {'Content-Type': 'application/json'},
                            body: JSON.stringify({channel: 3, angle: 84})
                        });
                        fetch('/set_angle', {
                            method: 'POST',
                            headers: {'Content-Type': 'application/json'},
                            body: JSON.stringify({channel: 4, angle: 93})
                        });
                    }
                } else {
                    alert('❌ Ошибка: ' + data.msg);
                }
            } catch (err) {
                console.error("Delete error:", err);
                alert('Ошибка при удалении человека');
            }
        }
        
        async function deleteAllFaces() {
            if (!confirm('Очистить ВСЕ сохранённые лица? Все обученные данные будут потеряны!')) return;
            
            try {
                const currentlyActive = document.getElementById('mode-btn').classList.contains('active');
                if (currentlyActive) {
                    if (!confirm('Режим ассистента активен. Очистка может нарушить работу распознавания. Продолжить?')) return;
                }
                
                const res = await fetch('/delete_all_faces', {method: 'POST'});
                const data = await res.json();
                
                if (data.status === 'ok') {
                    alert('✅ ' + data.msg);
                    updateTrainingStatus();
                    fetch('/set_angle', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({channel: 3, angle: 84})
                    });
                    fetch('/set_angle', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({channel: 4, angle: 93})
                    });
                } else {
                    alert('❌ Ошибка: ' + data.msg);
                }
            } catch (err) {
                console.error("Delete all error:", err);
                alert('Ошибка при полной очистке');
            }
        }
        
        async function updateTrainingStatus() {
            try {
                const res = await fetch('/get_training_status');
                const data = await res.json();
                
                if (data.status !== 'ok') {
                    document.getElementById('training_status').innerHTML = '❌ Ошибка: ' + (data.msg || 'Неизвестная ошибка');
                    return;
                }
                
                let html = '<strong> Статус:</strong><br><br>';
                if (Object.keys(data.persons).length === 0) {
                    html += '<div style="padding: 10px; background: #fff3cd; border-radius: 4px; font-size: 12px;">📁 Нет сохранённых лиц</div>';
                } else {
                    for (const [name, count] of Object.entries(data.persons)) {
                        html += '<div class="person-entry">' +
                            '<div><strong>' + name + '</strong>: ' + count + '</div>' +
                            '<button class="btn-delete" onclick="deletePerson(\'' + name.replace(/'/g, "\\'") + '\')" title="Удалить">Удалить</button>' +
                            '</div>';
                    }
                }
                
                html += '<div style="margin-top: 15px; padding-top: 10px; border-top: 1px solid #eee; font-size: 12px;">' +
                    '<strong>Модель:</strong> ' + (data.model_exists ? '✅' : '❌') + '<br>' +
                    '<strong>Всего:</strong> ' + data.total_faces +
                    '</div>';
                
                document.getElementById('training_status').innerHTML = html;
            } catch (err) {
                console.error("Status update error:", err);
                document.getElementById('training_status').innerHTML = '❌ Ошибка загрузки статуса';
            }
        }
        
        document.addEventListener('DOMContentLoaded', () => {
            initAudio();
            updateTrainingStatus();
        });
    </script>
</body>
</html>'''
    
    return Response(html_content, mimetype='text/html; charset=utf-8')

# ==================== ЗАПУСК ====================
if __name__ == '__main__':
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    log_message("info", "=== ЗАПУСК CYCLOPUS ===")
    setup_leds()  # Инициализация светодиодов ПЕРВОЙ
    init_camera()
    init_servos()
    init_audio()
    
    os.makedirs("faces", exist_ok=True)
    os.makedirs("audio", exist_ok=True)
    
    log_message("info", "Сервер запущен на http://0.0.0.0:5000")
    print("✅ Сервер запущен!")
    print("Откройте в браузере: http://<IP_адрес_Raspberry_Pi>:5000")
    print("IP-адреса устройства:")
    os.system("hostname -I")
    
    # Тестовая последовательность светодиодов при старте
    led_blink(LED_RED, 1, 0.2)
    time.sleep(0.3)
    led_blink(LED_GREEN, 1, 0.2)
    time.sleep(0.5)
    
    app.run(host='0.0.0.0', port=5000, threaded=True, debug=False)
