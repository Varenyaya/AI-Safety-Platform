#!/usr/bin/env python3
import os
import io
import time
import math
import base64
import threading
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any, Generator

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Query
from fastapi.responses import JSONResponse, StreamingResponse, Response
from fastapi.middleware.cors import CORSMiddleware

# --------------
# Shared datatypes
# --------------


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


# --------------
# Utilities
# --------------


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
	px1, py1, px2, py2 = person_box
	mx1, my1, mx2, my2 = monitor_box
	mcx = (mx1 + mx2) / 2.0
	mcy = (my1 + my2) / 2.0
	if (px1 <= mcx <= px2) and (py1 <= mcy <= py2):
		return True
	return compute_iou(person_box, monitor_box) > 0.05


# --------------
# Audio Alarm
# --------------


class AlarmPlayer:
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
			sa.play_buffer(audio, 1, 2, 44100)
		except Exception:
			pass


# --------------
# Ollama Client
# --------------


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
				return resp.json().get("response")
			return None
		except Exception:
			return None


# --------------
# Environment Classifier
# --------------


class EnvironmentClassifier:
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
			_, preds = torch.topk(probs, 1)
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
		outdoor_keywords = ["field", "forest", "mountain", "coast", "beach", "street", "outdoor", "stadium", "park", "desert"]
		if any(k in l for k in outdoor_keywords):
			return "outdoor"
		if l != "unknown":
			return "indoor"
		return "unknown"


# --------------
# YOLO Inference wrapper
# --------------


def load_yolo_model(model_path: str):
	from ultralytics import YOLO  # type: ignore
	return YOLO(model_path)


def run_yolo(model, image_bgr: np.ndarray, conf: float, classes: Optional[List[int]] = None, device: Optional[str] = None) -> List[Detection]:
	predict_kwargs: Dict[str, object] = {"conf": conf}
	if classes is not None:
		predict_kwargs["classes"] = classes
	if device is not None:
		predict_kwargs["device"] = device
	results = model.predict(image_bgr, verbose=False, **predict_kwargs)
	parsed: List[Detection] = []
	if not results:
		return parsed
	res0 = results[0]
	names = res0.names if hasattr(res0, "names") else None
	if not hasattr(res0, "boxes") or res0.boxes is None:
		return parsed
	boxes = res0.boxes
	try:
		xyxys = boxes.xyxy.cpu().numpy()
		scores = boxes.conf.cpu().numpy()
		cls_ids = boxes.cls.cpu().numpy().astype(int)
	except Exception:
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


def assign_safety(persons: List[Detection], monitors: List[Detection]) -> List[PersonSafety]:
	assignments: List[PersonSafety] = []
	for p in persons:
		matched = [m for m in monitors if is_monitor_within_person(p.xyxy, m.xyxy)]
		assignments.append(PersonSafety(person_box=p.xyxy, is_safe=len(matched) > 0, matched_gas_monitors=matched))
	return assignments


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
	cv2.putText(frame, f"env: {env_label}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 220, 220), 2, cv2.LINE_AA)


# --------------
# Detection Service
# --------------


class DetectionService:
	def __init__(self):
		self.device = os.getenv("DEVICE", None)
		self.person_model_path = os.getenv("PERSON_MODEL", "yolov8n.pt")
		self.gas_model_path = os.getenv("GAS_MODEL", None)
		self.conf_person = float(os.getenv("CONF_PERSON", "0.5"))
		self.conf_gas = float(os.getenv("CONF_GAS", "0.35"))
		self.enable_env = os.getenv("ENABLE_ENV", "1") != "0"
		self.ollama_enabled = os.getenv("OLLAMA", "0") == "1"
		self.ollama_model = os.getenv("OLLAMA_MODEL", "llama3.1")
		self.notice_cooldown = float(os.getenv("NOTICE_COOLDOWN", "20"))
		self.mqtt_broker = os.getenv("MQTT_BROKER", "")
		self.mqtt_port = int(os.getenv("MQTT_PORT", "1883"))
		self.mqtt_topic = os.getenv("MQTT_TOPIC", "safety/alerts")
		self.alarm_enabled = os.getenv("ALARM", "0") == "1"
		self.alarm_cooldown = float(os.getenv("ALARM_COOLDOWN", "5"))

		self._person_model = None
		self._gas_model = None
		self._env = EnvironmentClassifier(enable=self.enable_env, device=self.device)
		self._alarm = AlarmPlayer(cooldown_seconds=self.alarm_cooldown)
		self._ollama = OllamaClient(model=self.ollama_model) if self.ollama_enabled else None
		self._last_notice_time = 0.0
		self._mqtt_client = self._init_mqtt()
		self._lock = threading.Lock()

	def _init_mqtt(self):
		if not self.mqtt_broker:
			return None
		try:
			import paho.mqtt.client as mqtt  # type: ignore
			client = mqtt.Client()
			client.connect(self.mqtt_broker, self.mqtt_port, keepalive=60)
			client.loop_start()
			return client
		except Exception:
			return None

	def _lazy_models(self, person_model_path: Optional[str] = None, gas_model_path: Optional[str] = None):
		if self._person_model is None:
			self._person_model = load_yolo_model(person_model_path or self.person_model_path)
		if self._gas_model is None:
			self._gas_model = load_yolo_model(gas_model_path or self.gas_model_path)

	def _build_ollama_prompt(self, env_kind: str, num_people: int, num_unsafe: int) -> str:
		return (
			"You are a site safety assistant. Summarize the current situation in one short paragraph, "
			"including environment, personnel count, and gas monitor compliance. Provide a clear actionable recommendation.\n" \
			f"Environment: {env_kind}. People detected: {num_people}. Unsafe (no gas monitor): {num_unsafe}."
		)

	def _maybe_notice_and_alarm(self, num_unsafe: int, env_kind: str, num_people: int):
		if num_unsafe <= 0:
			return
		if self.alarm_enabled:
			self._alarm.try_play()
		now = time.time()
		if self._ollama and (now - self._last_notice_time) >= self.notice_cooldown:
			prompt = self._build_ollama_prompt(env_kind, num_people, num_unsafe)
			_ = self._ollama.generate_notice(prompt)
			self._last_notice_time = now

	def _maybe_publish_mqtt(self, payload: Dict[str, Any]):
		if not self._mqtt_client:
			return
		try:
			import json
			self._mqtt_client.publish(self.mqtt_topic, json.dumps(payload), qos=0, retain=False)
		except Exception:
			pass

	def detect(self, frame_bgr: np.ndarray, *, person_conf: Optional[float] = None, gas_conf: Optional[float] = None, person_model_path: Optional[str] = None, gas_model_path: Optional[str] = None, annotate: bool = True) -> Dict[str, Any]:
		with self._lock:
			self._lazy_models(person_model_path, gas_model_path)
			persons_det = run_yolo(self._person_model, frame_bgr, conf=person_conf or self.conf_person, classes=[0], device=self.device)
			monitors_det = run_yolo(self._gas_model, frame_bgr, conf=gas_conf or self.conf_gas, classes=None, device=self.device)
			env_label_long = self._env.classify(frame_bgr) if self.enable_env else "unknown"
			env_kind = EnvironmentClassifier.coerce_environment(env_label_long)
			persons_safe = assign_safety(persons_det, monitors_det)
			num_unsafe = sum(1 for p in persons_safe if not p.is_safe)
			if annotate:
				vis = frame_bgr.copy()
				draw_detections(vis, persons_safe, monitors_det, env_kind)
				_, jpeg = cv2.imencode('.jpg', vis)
				image_b64 = base64.b64encode(jpeg.tobytes()).decode('ascii')
			else:
				image_b64 = None
			# Prepare response
			resp = {
				"environment": env_kind,
				"persons": [
					{"box": p.person_box, "safe": p.is_safe, "monitors": [m.xyxy for m in p.matched_gas_monitors]}
					for p in persons_safe
				],
				"monitors": [
					{"box": m.xyxy, "score": m.score, "label": m.label}
					for m in monitors_det
				],
				"num_people": len(persons_safe),
				"num_unsafe": num_unsafe,
			}
			if image_b64 is not None:
				resp["image_base64_jpeg"] = image_b64
			# Side-effects
			if num_unsafe > 0:
				self._maybe_notice_and_alarm(num_unsafe, env_kind, len(persons_safe))
				self._maybe_publish_mqtt({"event": "unsafe", **resp})
			return resp

	def mjpeg_stream(self, source: str, person_conf: Optional[float], gas_conf: Optional[float]) -> Generator[bytes, None, None]:
		# Resolve source
		src: Any
		if source.isdigit() and len(source) < 4:
			src = int(source)
		else:
			src = source
		cap = cv2.VideoCapture(src)
		if not cap.isOpened():
			yield b""
			return
		try:
			while True:
				ret, frame = cap.read()
				if not ret:
					break
				res = self.detect(frame, person_conf=person_conf, gas_conf=gas_conf, annotate=True)
				# Extract base64, decode
				img_b64 = res.get("image_base64_jpeg")
				if not img_b64:
					continue
				img_bytes = base64.b64decode(img_b64)
				yield (b"--frame\r\n"
					b"Content-Type: image/jpeg\r\n\r\n" + img_bytes + b"\r\n")
		finally:
			cap.release()


detector = DetectionService()

app = FastAPI(title="AI Safety Backend")
app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)


@app.get("/health")
async def health():
	return {"status": "ok"}


@app.post("/api/detect/frame")
async def detect_frame(
	file: UploadFile = File(...),
	annotate: bool = Query(True),
	person_conf: Optional[float] = Query(None),
	gas_conf: Optional[float] = Query(None),
	person_model: Optional[str] = Query(None),
	gas_model: Optional[str] = Query(None),
):
	data = await file.read()
	arr = np.frombuffer(data, np.uint8)
	img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
	if img is None:
		return JSONResponse({"error": "Invalid image"}, status_code=400)
	res = detector.detect(img, person_conf=person_conf, gas_conf=gas_conf, person_model_path=person_model, gas_model_path=gas_model, annotate=annotate)
	if annotate and "image_base64_jpeg" in res:
		img_b64 = res.pop("image_base64_jpeg")
		img_bytes = base64.b64decode(img_b64)
		return Response(content=img_bytes, media_type="image/jpeg", headers={"X-Detection": base64.b64encode(str(res).encode()).decode()})
	return res


@app.websocket("/ws/detect")
async def ws_detect(websocket: WebSocket, annotate: bool = True, person_conf: Optional[float] = None, gas_conf: Optional[float] = None):
	await websocket.accept()
	try:
		while True:
			message = await websocket.receive()
			if "bytes" in message and message["bytes"] is not None:
				arr = np.frombuffer(message["bytes"], np.uint8)
				img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
				if img is None:
					await websocket.send_json({"error": "Invalid image"})
					continue
				res = detector.detect(img, person_conf=person_conf, gas_conf=gas_conf, annotate=annotate)
				await websocket.send_json(res)
			else:
				# ignore non-binary frames
				pass
	except WebSocketDisconnect:
		return


@app.get("/api/stream")
async def stream(source: str = Query("0"), person_conf: Optional[float] = None, gas_conf: Optional[float] = None):
	return StreamingResponse(detector.mjpeg_stream(source, person_conf, gas_conf), media_type="multipart/x-mixed-replace; boundary=frame")