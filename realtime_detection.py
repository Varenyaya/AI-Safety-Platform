#!/usr/bin/env python3
import argparse
import time
import math
import threading
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict

import cv2
import numpy as np

# Lazily import heavy modules inside functions to allow syntax check without deps


@dataclass
class Detection:
	class_id: int
	score: float
	xyxy: Tuple[int, int, int, int]
	label: str


@dataclass
class PersonSafety:
	person_box: Tuple[int, int, int, int]
	is_safe: bool
	matched_gas_monitors: List[Detection]


class AlarmPlayer:
	"""Plays an audible alarm with cooldown, using simpleaudio if available."""

	def __init__(self, cooldown_seconds: float = 5.0):
		self.cooldown_seconds = cooldown_seconds
		self._last_play_time = 0.0
		self._lock = threading.Lock()

	def _sine_wave(self, frequency: float = 880.0, duration_s: float = 0.5, volume: float = 0.5):
		try:
			import simpleaudio as sa  # type: ignore
		except Exception:
			return None, None
		sample_rate = 44100
		t = np.linspace(0, duration_s, int(sample_rate * duration_s), False)
		wave = np.sin(frequency * t * 2 * math.pi)
		# Normalize to 16-bit range
		audio = (wave * (32767 * volume)).astype(np.int16)
		return sa, audio

	def try_play(self):
		with self._lock:
			now = time.time()
			if now - self._last_play_time < self.cooldown_seconds:
				return
			self._last_play_time = now
		try:
			sa, audio = self._sine_wave()
			if sa is None or audio is None:
				return
			play_obj = sa.play_buffer(audio, 1, 2, 44100)
			# Fire-and-forget; don't block the main thread
		except Exception:
			pass


class OllamaClient:
	def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.1"):
		self.base_url = base_url.rstrip("/")
		self.model = model

	def generate_notice(self, prompt: str, timeout: float = 10.0) -> Optional[str]:
		try:
			import requests  # type: ignore
		except Exception:
			return None
		try:
			resp = requests.post(
				f"{self.base_url}/api/generate",
				json={"model": self.model, "prompt": prompt, "stream": False},
				timeout=timeout,
			)
			if resp.status_code == 200:
				data = resp.json()
				return data.get("response")
			return None
		except Exception:
			return None


def load_yolo_model(model_path: str):
	from ultralytics import YOLO  # type: ignore
	return YOLO(model_path)


def run_yolo(model, image_bgr: np.ndarray, conf: float, classes: Optional[List[int]] = None, device: Optional[str] = None) -> List[Detection]:
	# Ultralytics expects images in BGR or RGB; it handles internally
	predict_kwargs: Dict[str, object] = {"conf": conf}
	if classes is not None:
		predict_kwargs["classes"] = classes
	if device is not None:
		predict_kwargs["device"] = device
	results = model.predict(image_bgr, verbose=False, **predict_kwargs)
	# Handle single-image case: results[0]
	parsed: List[Detection] = []
	if not results:
		return parsed
	res0 = results[0]
	names = res0.names if hasattr(res0, "names") else None
	# Boxes are xyxy
	if not hasattr(res0, "boxes") or res0.boxes is None:
		return parsed
	boxes = res0.boxes
	try:
		xyxys = boxes.xyxy.cpu().numpy()
		scores = boxes.conf.cpu().numpy()
		cls_ids = boxes.cls.cpu().numpy().astype(int)
	except Exception:
		# Fallback if tensors already numpy
		xyxys = np.array(boxes.xyxy)
		scores = np.array(boxes.conf)
		cls_ids = np.array(boxes.cls).astype(int)
	for i in range(len(xyxys)):
		x1, y1, x2, y2 = [int(v) for v in xyxys[i]]
		score = float(scores[i])
		cid = int(cls_ids[i])
		label = names[cid] if names and cid in names else str(cid)
		parsed.append(Detection(class_id=cid, score=score, xyxy=(x1, y1, x2, y2), label=label))
	return parsed


def compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
	x1 = max(box_a[0], box_b[0])
	y1 = max(box_a[1], box_b[1])
	x2 = min(box_a[2], box_b[2])
	y2 = min(box_a[3], box_b[3])
	inter_w = max(0, x2 - x1)
	inter_h = max(0, y2 - y1)
	inter = inter_w * inter_h
	area_a = max(0, (box_a[2] - box_a[0])) * max(0, (box_a[3] - box_a[1]))
	area_b = max(0, (box_b[2] - box_b[0])) * max(0, (box_b[3] - box_b[1]))
	union = area_a + area_b - inter
	if union == 0:
		return 0.0
	return inter / union


def is_monitor_within_person(person_box: Tuple[int, int, int, int], monitor_box: Tuple[int, int, int, int]) -> bool:
	# Use center-point-in-box and relaxed IoU
	px1, py1, px2, py2 = person_box
	mx1, my1, mx2, my2 = monitor_box
	mcx = (mx1 + mx2) / 2.0
	mcy = (my1 + my2) / 2.0
	if (px1 <= mcx <= px2) and (py1 <= mcy <= py2):
		return True
	# Also accept IoU > 0.05 as within proximity
	return compute_iou(person_box, monitor_box) > 0.05


def assign_safety(persons: List[Detection], monitors: List[Detection]) -> List[PersonSafety]:
	assignments: List[PersonSafety] = []
	for p in persons:
		matched = [m for m in monitors if is_monitor_within_person(p.xyxy, m.xyxy)]
		assignments.append(PersonSafety(person_box=p.xyxy, is_safe=len(matched) > 0, matched_gas_monitors=matched))
	return assignments


class EnvironmentClassifier:
	"""Classify scene using Places365. Falls back to 'unknown' if unavailable."""

	def __init__(self, enable: bool = True, device: Optional[str] = None):
		self.enable = enable
		self.device = device
		self._model = None
		self._classes = None
		self._transform = None
		self._last_label = "unknown"
		self._last_time = 0.0

	def _lazy_init(self):
		if not self.enable or self._model is not None:
			return
		try:
			import torch  # type: ignore
			from torchvision import transforms as T  # type: ignore
			self._model = torch.hub.load('CSAILVision/places365', 'resnet18')
			self._model.eval()
			if self.device:
				self._model.to(self.device)
			self._classes = torch.hub.load('CSAILVision/places365', 'classes')
			self._transform = T.Compose([
				T.ToPILImage(),
				T.Resize((256, 256)),
				T.CenterCrop(224),
				T.ToTensor(),
				T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
			])
		except Exception:
			self.enable = False

	def classify(self, frame_bgr: np.ndarray, every_seconds: float = 2.0) -> str:
		if not self.enable:
			return self._last_label
		self._lazy_init()
		now = time.time()
		if now - self._last_time < every_seconds:
			return self._last_label
		self._last_time = now
		try:
			import torch  # type: ignore
			img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
			inp = self._transform(img_rgb).unsqueeze(0)
			if self.device:
				inp = inp.to(self.device)
			with torch.no_grad():
				logits = self._model(inp)
			probs = torch.nn.functional.softmax(logits, dim=1)[0]
			prob_values, preds = torch.topk(probs, 1)
			label = self._classes[preds.item()].split(',')[0]
			self._last_label = label
			return label
		except Exception:
			return self._last_label

	@staticmethod
	def coerce_environment(label: str) -> str:
		l = label.lower()
		industrial_keywords = [
			"factory", "refinery", "oil", "industrial", "gasworks", "construction", "power plant", "workshop", "warehouse"
		]
		if any(k in l for k in industrial_keywords):
			return "industrial"
		# coarse indoor/outdoor heuristic
		outdoor_keywords = ["field", "forest", "mountain", "coast", "beach", "street", "outdoor", "stadium", "park", "desert"]
		if any(k in l for k in outdoor_keywords):
			return "outdoor"
		if l != "unknown":
			return "indoor"
		return "unknown"


def draw_detections(frame: np.ndarray, persons: List[PersonSafety], monitors: List[Detection], env_label: str):
	for m in monitors:
		x1, y1, x2, y2 = m.xyxy
		cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
		cv2.putText(frame, f"monitor {m.score:.2f}", (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1, cv2.LINE_AA)
	for ps in persons:
		x1, y1, x2, y2 = ps.person_box
		color = (0, 200, 0) if ps.is_safe else (0, 0, 255)
		cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
		cv2.putText(frame, "SAFE" if ps.is_safe else "UNSAFE", (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
	# Environment label
	cv2.putText(frame, f"env: {env_label}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 220, 220), 2, cv2.LINE_AA)


def build_ollama_prompt(env_kind: str, num_people: int, num_unsafe: int) -> str:
	return (
		"You are a site safety assistant. Summarize the current situation in one short paragraph, "
		"including environment, personnel count, and gas monitor compliance. Provide a clear actionable recommendation.\n" \
		f"Environment: {env_kind}. People detected: {num_people}. Unsafe (no gas monitor): {num_unsafe}."
	)


def main():
	parser = argparse.ArgumentParser(description="Real-time person + gas monitor safety detection with environment and Ollama notices")
	parser.add_argument("--source", type=str, default="0", help="Video source: camera index or path to video file")
	parser.add_argument("--gas-model", type=str, required=True, help="Path to custom YOLOv8 gas monitor model .pt")
	parser.add_argument("--person-model", type=str, default="yolov8n.pt", help="Pretrained YOLOv8 model for person detection")
	parser.add_argument("--conf-person", type=float, default=0.5)
	parser.add_argument("--conf-gas", type=float, default=0.35)
	parser.add_argument("--device", type=str, default=None, help="Torch device, e.g., 'cpu' or 'cuda:0'")
	parser.add_argument("--show", action="store_true", help="Show visualization window")
	parser.add_argument("--env", action="store_true", help="Enable environment classification (Places365)")
	parser.add_argument("--alarm", action="store_true", help="Enable audible alarm on unsafe detection")
	parser.add_argument("--alarm-cooldown", type=float, default=5.0)
	parser.add_argument("--ollama", action="store_true", help="Send notices to local Ollama on unsafe detection")
	parser.add_argument("--ollama-model", type=str, default="llama3.1")
	parser.add_argument("--notice-cooldown", type=float, default=20.0, help="Cooldown between notices in seconds")
	args = parser.parse_args()

	# Resolve source
	source = 0 if (args.source.isdigit() and len(args.source) < 4) else args.source

	# Load models
	try:
		person_model = load_yolo_model(args.person_model)
	except Exception as e:
		print(f"Failed to load person model '{args.person_model}': {e}")
		return
	try:
		gas_model = load_yolo_model(args.gas_model)
	except Exception as e:
		print(f"Failed to load gas monitor model '{args.gas_model}': {e}")
		return

	env_classifier = EnvironmentClassifier(enable=args.env, device=args.device)
	alarm_player = AlarmPlayer(cooldown_seconds=args.alarm_cooldown)
	ollama_client = OllamaClient(model=args.ollama_model) if args.ollama else None
	last_notice_time = 0.0

	cap = cv2.VideoCapture(source)
	if not cap.isOpened():
		print(f"Cannot open video source: {args.source}")
		return

	window_name = "Worker Safety Detection"
	if args.show:
		cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

	try:
		while True:
			ret, frame = cap.read()
			if not ret:
				break

			persons_det = run_yolo(person_model, frame, conf=args.conf_person, classes=[0], device=args.device)
			monitors_det = run_yolo(gas_model, frame, conf=args.conf_gas, classes=None, device=args.device)

			# Filter monitors by class name if the custom model has multiple classes (optional)
			monitors_det = [d for d in monitors_det]

			env_label_long = env_classifier.classify(frame) if args.env else "unknown"
			env_kind = EnvironmentClassifier.coerce_environment(env_label_long)

			# Build safety assignments
			persons_safe = assign_safety(persons_det, monitors_det)
			num_unsafe = sum(1 for p in persons_safe if not p.is_safe)

			# Draw
			if args.show:
				draw_detections(frame, persons_safe, monitors_det, env_kind)
				cv2.imshow(window_name, frame)

			# Alarm
			if args.alarm and num_unsafe > 0:
				alarm_player.try_play()

			# Ollama notice
			now = time.time()
			if args.ollama and num_unsafe > 0 and (now - last_notice_time) >= args.notice_cooldown:
				prompt = build_ollama_prompt(env_kind, len(persons_safe), num_unsafe)
				_ = ollama_client.generate_notice(prompt) if ollama_client else None
				last_notice_time = now

			# UI events
			if args.show:
				key = cv2.waitKey(1) & 0xFF
				if key == 27 or key == ord('q'):
					break
			else:
				# If not showing, just throttle slightly to avoid 100% CPU
				time.sleep(0.005)
	finally:
		cap.release()
		if args.show:
			cv2.destroyAllWindows()


if __name__ == "__main__":
	main()