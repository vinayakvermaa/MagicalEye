from ultralytics import YOLO
import cv2

model = YOLO("runs/detect/train/weights/best.pt")

#results = model("Dataset/test/images",save = True)
results = model("alumina.jpeg")

img = results[0].plot()
if len(results[0].boxes) > 0:
    print(" Sheet NOT OK")
else:
    print(" Sheet OK")
cv2.imshow("Detection", img)
cv2.waitKey(0)   # waits until you press a key
cv2.destroyAllWindows()