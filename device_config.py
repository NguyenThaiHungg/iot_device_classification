"""Bảng phân nhóm thiết bị dùng chung cho preprocess.py và application/app.py."""

# Phân nhóm danh mục thiết bị (Device Categories)
DEVICE_CATEGORY_MAP = {
    # Camera
    "Dropcam": "Camera",
    "Nest Dropcam": "Camera",
    "Samsung SmartCam": "Camera",
    "Netatmo Welcome": "Camera",
    "TP-Link Day Night Cloud camera": "Camera",
    "Insteon Camera": "Camera",
    "Withings Smart Baby Monitor": "Camera",

    # Smart Plug & Switch
    "Belkin Wemo switch": "Smart Plug/Switch",
    "TP-Link Smart plug": "Smart Plug/Switch",
    "iHome": "Smart Plug/Switch",

    # Sensor & Alarm
    "Belkin wemo motion sensor": "Sensor/Alarm",
    "NEST Protect smoke alarm": "Sensor/Alarm",
    "Netatmo weather station": "Sensor/Alarm",

    # Health & Wellness
    "Withings Smart scale": "Health/Wellness",
    "Blipcare Blood Pressure meter": "Health/Wellness",
    "Withings Aura smart sleep sensor": "Health/Wellness",

    # Audio / Display
    "Amazon Echo": "Audio/Media",
    "Triby Speaker": "Audio/Media",
    "PIX-STAR Photo-frame": "Audio/Media",

    # Appliances / Hub
    "Light Bulbs LiFX Smart Bulb": "Smart Light",
    "HP Printer": "Printer",
    "Smart Things": "Hub",

    # Non-IoT Devices
    "Laptop": "Non-IoT",
    "MacBook": "Non-IoT",
    "Android Phone": "Non-IoT",
    "IPhone": "Non-IoT",
    "Samsung Galaxy Tab": "Non-IoT",
    "MacBook/Iphone": "Non-IoT",
}
