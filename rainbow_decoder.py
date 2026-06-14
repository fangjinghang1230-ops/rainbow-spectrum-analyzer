"""
支持：摄像头实时分析 + 图片文件分析
大学物理：光栅衍射 d·sinθ = m·λ
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import time

class SpectrumAnalyzer:
    def __init__(self):
        self.roi = None
        self.start_x = None
        self.start_y = None
        self.selecting = False

        self.wav_min = 380
        self.wav_max = 780
        self.pixel_min = 0
        self.pixel_max = 640

        self.background = None
        self.current_wav = None
        self.current_int = None

    def capture_background(self, frame):
        """拍摄背景"""
        if self.roi:
            x1, y1, x2, y2 = self.roi
            h, w = frame.shape[:2]
            x1 = max(0, min(x1, w-1))
            x2 = max(x1+1, min(x2, w))
            y1 = max(0, min(y1, h-1))
            y2 = max(y1+1, min(y2, h))

            roi_img = frame[y1:y2, x1:x2]
            if len(roi_img.shape) == 3:
                gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
            else:
                gray = roi_img

            self.background = np.mean(gray, axis=0)
            print("[OK] 背景已采集")
        else:
            print("[Hint] 请先框选彩虹区域")

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start_x = x
            self.start_y = y
            self.selecting = True
        elif event == cv2.EVENT_LBUTTONUP:
            if self.selecting and self.start_x is not None:
                x1 = min(self.start_x, x)
                x2 = max(self.start_x, x)
                y1 = min(self.start_y, y)
                y2 = max(self.start_y, y)
                if x2 - x1 > 10:
                    self.roi = (x1, y1, x2, y2)
                    self.pixel_min = x1
                    self.pixel_max = x2
                    print(f"[OK] 框选: 像素 {x1}-{x2} -> 波长 {self.wav_min}-{self.wav_max} nm")
            self.selecting = False
            self.start_x = None

    def pixel_to_wavelength(self, x):
        if self.pixel_max == self.pixel_min:
            return self.wav_min
        ratio = (x - self.pixel_min) / (self.pixel_max - self.pixel_min)
        ratio = max(0, min(1, ratio))
        return self.wav_min + ratio * (self.wav_max - self.wav_min)

    def get_spectrum(self, frame):
        if self.roi is None:
            return None, None

        x1, y1, x2, y2 = self.roi
        h, w = frame.shape[:2]

        x1 = max(0, min(x1, w-1))
        x2 = max(x1+1, min(x2, w))
        y1 = max(0, min(y1, h-1))
        y2 = max(y1+1, min(y2, h))

        roi_img = frame[y1:y2, x1:x2]
        if len(roi_img.shape) == 3:
            gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = roi_img

        profile = np.mean(gray, axis=0).astype(float)

        if len(profile) >= 5:
            profile = np.convolve(profile, np.ones(5)/5, mode='same')

        if self.background is not None and len(self.background) == len(profile):
            profile = profile - self.background
            profile = np.maximum(profile, 0)

        wavelengths = []
        for p in range(len(profile)):
            wavelengths.append(self.pixel_to_wavelength(x1 + p))

        return np.array(wavelengths), profile

    def find_peaks(self, intensities, threshold=0.3):
        peaks = []
        for i in range(1, len(intensities)-1):
            if intensities[i] > intensities[i-1] and \
               intensities[i] > intensities[i+1] and \
               intensities[i] > threshold * np.max(intensities):
                peaks.append(i)
        return peaks

    def judge_light_type(self, wavelengths, intensities):
        if intensities is None or len(intensities) == 0:
            return "Unknown", 5000, []

        max_val = np.max(intensities)
        if max_val > 0:
            intensities_norm = intensities / max_val
        else:
            intensities_norm = intensities

        peaks = self.find_peaks(intensities_norm, threshold=0.3)
        peak_wavelengths = [wavelengths[p] for p in peaks]

        red_sum, blue_sum, red_cnt, blue_cnt = 0, 0, 0, 0
        for i in range(len(wavelengths)):
            w = wavelengths[i]
            if 620 <= w <= 680:
                red_sum += intensities_norm[i]
                red_cnt += 1
            elif 420 <= w <= 480:
                blue_sum += intensities_norm[i]
                blue_cnt += 1

        red_avg = red_sum / red_cnt if red_cnt > 0 else 0
        blue_avg = blue_sum / blue_cnt if blue_cnt > 0 else 0
        ratio = blue_avg / (red_avg + 0.01)

        num_peaks = len(peaks)

        if num_peaks >= 3:
            light_type = "Fluorescent Lamp"
            color_temp = 4500
        elif ratio > 1.2:
            light_type = "LED Lamp"
            color_temp = 6500
        elif ratio < 0.8:
            light_type = "Incandescent Lamp"
            color_temp = 2700
        else:
            light_type = "Unknown"
            color_temp = 5000

        return light_type, color_temp, peak_wavelengths

    def run_camera(self):
        """摄像头模式"""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[Error] 无法打开摄像头")
            return

        print("\n" + "="*50)
        print("   Camera Mode")
        print("   B:bg | S:save | Q:quit")
        print("="*50 + "\n")

        cv2.namedWindow("Camera")
        cv2.setMouseCallback("Camera", self.mouse_callback)

        plt.ion()
        fig, ax = plt.subplots(figsize=(12, 5))

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            display = frame.copy()

            if self.roi:
                x1, y1, x2, y2 = self.roi
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(display, "ROI", (x1, y1-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

            cv2.putText(display, "Select ROI | B:bg | S:save | Q:quit",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

            cv2.imshow("Camera", display)

            if self.roi:
                wav, intens = self.get_spectrum(frame)
                if wav is not None and len(wav) > 10:
                    self.current_wav = wav
                    self.current_int = intens
                    light_type, ct, peaks = self.judge_light_type(wav, intens)

                    ax.clear()
                    ax.plot(wav, intens, 'b-', linewidth=1.5)
                    ax.fill_between(wav, intens, alpha=0.3)

                    for p in peaks:
                        idx = np.argmin(np.abs(wav - p))
                        ax.plot(p, intens[idx], 'ro', markersize=8)
                        ax.annotate(f'{p:.0f}nm', (p, intens[idx]),
                                   xytext=(5, 5), textcoords='offset points')

                    ax.set_xlabel('Wavelength (nm)')
                    ax.set_ylabel('Intensity')
                    ax.set_title(f'{light_type}  |  Color Temp: {ct} K')
                    ax.set_xlim(380, 780)
                    ax.grid(True, alpha=0.3)
                    plt.draw()
                    plt.pause(0.01)

            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                if self.current_wav is not None:
                    name = f"spectrum_{time.strftime('%Y%m%d_%H%M%S')}.png"
                    fig.savefig(name, dpi=150, bbox_inches='tight')
                    print(f"[Saved] {name}")
            elif key == ord('b'):
                self.capture_background(frame)

        cap.release()
        cv2.destroyAllWindows()
        plt.close()
        print("\n[Exit] Camera mode closed")

    def run_image(self, image_path):
        """图片模式"""
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"[Error] 无法读取图片: {image_path}")
            return

        print(f"\n[Info] 分析图片: {image_path}")
        print(f"[Info] 图片尺寸: {frame.shape[1]} x {frame.shape[0]}")

        cv2.namedWindow("Image")
        cv2.setMouseCallback("Image", self.mouse_callback)

        while True:
            display = frame.copy()

            if self.roi:
                x1, y1, x2, y2 = self.roi
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(display, "ROI", (x1, y1-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

            cv2.putText(display, "Select ROI | ENTER:analyze | ESC:quit",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

            cv2.imshow("Image", display)

            key = cv2.waitKey(30) & 0xFF
            if key == 27:  # ESC
                break
            elif key == 13:  # ENTER
                if self.roi:
                    wav, intens = self.get_spectrum(frame)
                    if wav is not None and len(wav) > 10:
                        light_type, ct, peaks = self.judge_light_type(wav, intens)

                        fig, ax = plt.subplots(figsize=(12, 5))
                        ax.plot(wav, intens, 'b-', linewidth=1.5)
                        ax.fill_between(wav, intens, alpha=0.3)

                        for p in peaks:
                            idx = np.argmin(np.abs(wav - p))
                            ax.plot(p, intens[idx], 'ro', markersize=8)
                            ax.annotate(f'{p:.0f}nm', (p, intens[idx]),
                                       xytext=(5, 5), textcoords='offset points')

                        ax.set_xlabel('Wavelength (nm)')
                        ax.set_ylabel('Intensity')
                        ax.set_title(f'{light_type}  |  Color Temp: {ct} K')
                        ax.set_xlim(380, 780)
                        ax.grid(True, alpha=0.3)

                        # 保存图片
                        name = f"spectrum_{time.strftime('%Y%m%d_%H%M%S')}.png"
                        fig.savefig(name, dpi=150, bbox_inches='tight')
                        print(f"[Saved] {name}")

                        plt.show()
                        print(f"\n[Result] Light: {light_type}")
                        print(f"[Result] Color Temp: {ct} K")
                    else:
                        print("[Error] 无法提取光谱")
                else:
                    print("[Hint] 请先框选彩虹区域")

        cv2.destroyAllWindows()
        print("\n[Exit] Image mode closed")

def main():
    print("\n" + "="*50)
    print("   Spectrum Analyzer")
    print("   Physics: d*sin(theta) = m*lambda")
    print("="*50)
    print("\n选择模式:")
    print("  1. 摄像头模式")
    print("  2. 图片模式")

    choice = input("\n请输入 (1 或 2): ").strip()

    app = SpectrumAnalyzer()

    if choice == '1':
        app.run_camera()
    elif choice == '2':
        path = input("请输入图片路径: ").strip().strip('"')
        app.run_image(path)
    else:
        print("[Error] 无效选择")

if __name__ == "__main__":
    main()