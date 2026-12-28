# Laser Nesting Pro (مرحلهٔ هسته)

## ساختار
- laser_nesting/image.py : ماسک، DPI، چرخش
- laser_nesting/nest.py : چیدمان با برخورد پیکسلی
- laser_nesting/output.py : کادر، خروجی PNG، ذخیرهٔ پروژه
- laser_nesting/ui/ : رابط PySide6 فارسی → main.py

## مراحل
1. هسته و تست (این نسخه)
2. رابط: کتابخانه، بوم، جابه‌جایی دستی، Undo/Redo، تنظیمات
3. بهبود الگوریتم و اولویت‌های چیدمان
4. ساخت EXE و نصب‌کننده روی ویندوز

## اجرا
    pip install -r requirements.txt
    python main.py
    build.bat   (ساخت EXE روی ویندوز)
    set SAMPLES=پوشه_PNG && python -m pytest
