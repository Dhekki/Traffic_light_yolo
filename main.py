import cv2
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from ultralytics import YOLO

class TrafficLightState(Enum):
    RED = "RED"
    YELLOW = "YELLOW"
    GREEN = "GREEN"
    UNKNOWN = "UNKNOWN"

@dataclass
class BoundingBox:
    x1: int
    y1: int
    x2: int
    y2: int

class ObjectDetector(ABC):
    @abstractmethod
    def detect(self, image: np.ndarray) -> list[BoundingBox]:
        pass

class StateClassifier(ABC):
    @abstractmethod
    def classify(self, cropped_image: np.ndarray) -> TrafficLightState:
        pass

class YoloTrafficLightDetector(ObjectDetector):
    def __init__(self, model_path: str):
        self.model = YOLO(model_path)
        self.traffic_light_class_id = 9

    def detect(self, image: np.ndarray) -> list[BoundingBox]:
        results = self.model(image, verbose=False)[0]
        boxes = []
        for box in results.boxes:
            if int(box.cls[0]) == self.traffic_light_class_id:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                boxes.append(BoundingBox(x1, y1, x2, y2))
        return boxes

class SpatialStateClassifier(StateClassifier):
    def __init__(self, brightness_threshold=150):
        self.brightness_threshold = brightness_threshold

    def fallback_hsv(self, cropped_image: np.ndarray) -> TrafficLightState:
        hsv = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2HSV)
        
        mask_red = cv2.inRange(hsv, np.array([0, 50, 50]), np.array([10, 255, 255])) + \
                   cv2.inRange(hsv, np.array([160, 50, 50]), np.array([180, 255, 255]))
        mask_yellow = cv2.inRange(hsv, np.array([15, 50, 50]), np.array([35, 255, 255]))
        mask_green = cv2.inRange(hsv, np.array([35, 50, 50]), np.array([90, 255, 255]))
        
        counts = {
            TrafficLightState.RED: np.sum(mask_red > 0),
            TrafficLightState.YELLOW: np.sum(mask_yellow > 0),
            TrafficLightState.GREEN: np.sum(mask_green > 0)
        }
        
        if all(v == 0 for v in counts.values()):
            return TrafficLightState.UNKNOWN
            
        return max(counts, key=counts.get)

    def classify(self, cropped_image: np.ndarray) -> TrafficLightState:
        if cropped_image.size == 0:
            return TrafficLightState.UNKNOWN

        height, width = cropped_image.shape[:2]
        
        if width > height:
            return self.fallback_hsv(cropped_image)

        hsv = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:, :, 2]

        margin_x = width // 4
        core_v = v_channel[:, margin_x:width - margin_x] if margin_x > 0 else v_channel

        if np.max(core_v) < self.brightness_threshold:
            return TrafficLightState.UNKNOWN

        blurred_v = cv2.GaussianBlur(core_v, (5, 5), 0)
        _, mask_light = cv2.threshold(blurred_v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        slice_height = height // 3
        if slice_height == 0:
             return self.fallback_hsv(cropped_image)

        top_slice = mask_light[0:slice_height, :]
        middle_slice = mask_light[slice_height:2*slice_height, :]
        bottom_slice = mask_light[2*slice_height:height, :]

        counts = {
            TrafficLightState.RED: np.sum(top_slice == 255),
            TrafficLightState.YELLOW: np.sum(middle_slice == 255),
            TrafficLightState.GREEN: np.sum(bottom_slice == 255)
        }
        
        if all(v == 0 for v in counts.values()):
            return self.fallback_hsv(cropped_image)

        return max(counts, key=counts.get)

class TrafficLightAnalyzerService:
    def __init__(self, detector: ObjectDetector, classifier: StateClassifier):
        self.detector = detector
        self.classifier = classifier

    def analyze(self, image_path: str) -> list[dict]:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Não foi possível carregar a imagem em: {image_path}")

        detected_boxes = self.detector.detect(image)
        results = []

        for box in detected_boxes:
            crop = image[box.y1:box.y2, box.x1:box.x2]
            state = self.classifier.classify(crop)
            results.append({
                "bounding_box": box,
                "state": state
            })

        return results
