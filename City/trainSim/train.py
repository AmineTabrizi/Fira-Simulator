# from ultralytics import YOLO

# model = YOLO("yolov8n.yaml")

# results = model.train(data="data.yaml",epochs=2,amp = False)
from ultralytics import YOLO
import multiprocessing  # ایمپورت کردن multiprocessing

# 2. تابع اصلی آموزش را تعریف می‌کنیم
def main_training_script():
    # کد شما که قبلاً اجرا می‌شد، حالا در اینجا قرار می‌گیرد
    model = YOLO("yolov8n.yaml")
    
    # با amp=False و تنظیم workers (اگر لازم بود)
    results = model.train(
        data="C:/Users/NIKAN/Desktop/Projects/Avis/Simulator/City/trainSim/data.yaml", 
        epochs=80, 
        amp=False
        # اگر مشکل حل نشد، workers=0 را اینجا اضافه کنید: workers=0
    )

# 3. محافظ اجرای اصلی (این بخش در ویندوز حیاتی است)
if __name__ == "__main__":
    # این خط برای محیط‌های کامپایل شده (مثل PyInstaller) مفید است و اضافه کردنش ضرری ندارد.
    multiprocessing.freeze_support()
    
    # فراخوانی تابع اصلی
    main_training_script()