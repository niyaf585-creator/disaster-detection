from tensorflow.keras.models import load_model
from pyimagesearch import config
import numpy as np
import cv2

# load model
print("[INFO] loading model...")
model = load_model(config.MODEL_PATH)

# load image
image_path = "test/9.jpg"   # change your image path
image = cv2.imread(image_path)

# preprocess
output = image.copy()
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = cv2.resize(image, (224, 224))
image = image.astype("float32")

# prediction
preds = model.predict(np.expand_dims(image, axis=0))[0]
i = np.argmax(preds)
label = config.CLASSES[i]

# show result
print("Prediction:", label)

cv2.putText(output, label, (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

cv2.imshow("Result", output)
cv2.waitKey(0)
cv2.destroyAllWindows()